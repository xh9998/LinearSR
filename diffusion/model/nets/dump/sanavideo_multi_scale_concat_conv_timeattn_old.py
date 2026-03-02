# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

# This file is modified from https://github.com/PixArt-alpha/PixArt-sigma
import torch
import torch.nn as nn
import torch.cuda.amp as amp
from timm.models.layers import DropPath
from termcolor import colored

from diffusion.model.utils import get_same_padding, to_2tuple
from diffusion.model.builder import MODELS
from diffusion.model.nets.basic_modules import DWMlp, MBConvPreGLU, Mlp
from diffusion.model.nets.basic_modules_video import GLUMBConv
from diffusion.model.nets.sana import Sana, get_2d_sincos_pos_embed
from diffusion.model.nets.sana_blocks import (
    Attention,
    CaptionEmbedder,
    FlashAttention,
    # LiteLA,
    # MultiHeadCrossAttention,
    # PatchEmbedMS,
    T2IFinalLayer,
    t2i_modulate,
)
from diffusion.model.nets.sanavideo_blocks import (
    LiteLA,
    MultiHeadCrossAttention,
    TemporalAttention,
)

from diffusion.model.utils import auto_grad_checkpoint
from diffusion.utils.import_utils import is_triton_module_available, is_xformers_available

_triton_modules_available = False
if is_triton_module_available():
    from diffusion.model.nets.fastlinear.modules import TritonLiteMLA, TritonMBConvPreGLU

    _triton_modules_available = True

_xformers_available = False
if is_xformers_available():
    _xformers_available = True


class SanaMSBlock(nn.Module):
    """
    A Sana block with global shared adaptive layer norm zero (adaLN-Zero) conditioning.
    """

    def __init__(
        self,
        hidden_size,
        num_heads,
        mlp_ratio=4.0,
        drop_path=0.0,
        input_size=None,
        qk_norm=False,
        attn_type="flash",
        ffn_type="mlp",
        mlp_acts=("silu", "silu", None),
        linear_head_dim=32,
        cross_norm=False,
        **block_kwargs,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        if attn_type == "flash":
            # flash self attention
            self.attn = FlashAttention(
                hidden_size,
                num_heads=num_heads,
                qkv_bias=True,
                qk_norm=qk_norm,
                **block_kwargs,
            )
        elif attn_type == "linear":
            # linear self attention
            # TODO: Here the num_heads set to 36 for tmp used
            self_num_heads = hidden_size // linear_head_dim
            self.attn = LiteLA(hidden_size, hidden_size, heads=self_num_heads, eps=1e-8, qk_norm=qk_norm)
            # 时间自注意力
            self.temporal_attn = TemporalAttention(
                hidden_size, 
                num_heads=self_num_heads, 
                qkv_bias=True,
                eps=1e-8,
                qk_norm=qk_norm
            )
            
            # 初始化时间注意力模块的投影层为零，使其初始输出接近零
            with torch.no_grad():
                nn.init.zeros_(self.temporal_attn.proj.weight)
                if self.temporal_attn.proj.bias is not None:
                    nn.init.zeros_(self.temporal_attn.proj.bias)
        elif attn_type == "triton_linear":
            if not _triton_modules_available:
                raise ValueError(
                    f"{attn_type} type is not available due to _triton_modules_available={_triton_modules_available}."
                )
            # linear self attention with triton kernel fusion
            self_num_heads = hidden_size // linear_head_dim
            self.attn = TritonLiteMLA(hidden_size, num_heads=self_num_heads, eps=1e-8)
        elif attn_type == "vanilla":
            # vanilla self attention
            self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True)
        else:
            raise ValueError(f"{attn_type} type is not defined.")

        self.cross_attn = MultiHeadCrossAttention(hidden_size, num_heads, qk_norm=cross_norm, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm_temporal = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        
        if ffn_type == "dwmlp":
            approx_gelu = lambda: nn.GELU(approximate="tanh")
            self.mlp = DWMlp(
                in_features=hidden_size, hidden_features=int(hidden_size * mlp_ratio), act_layer=approx_gelu, drop=0
            )
        elif ffn_type == "glumbconv":
            self.mlp = GLUMBConv(
                in_features=hidden_size,
                hidden_features=int(hidden_size * mlp_ratio),
                use_bias=(True, True, False),
                norm=(None, None, None),
                act=mlp_acts,
            )
        elif ffn_type == "glumbconv_dilate":
            self.mlp = GLUMBConv(
                in_features=hidden_size,
                hidden_features=int(hidden_size * mlp_ratio),
                use_bias=(True, True, False),
                norm=(None, None, None),
                act=mlp_acts,
                dilation=2,
            )
        elif ffn_type == "triton_mbconvpreglu":
            if not _triton_modules_available:
                raise ValueError(
                    f"{ffn_type} type is not available due to _triton_modules_available={_triton_modules_available}."
                )
            self.mlp = TritonMBConvPreGLU(
                in_dim=hidden_size,
                out_dim=hidden_size,
                mid_dim=int(hidden_size * mlp_ratio),
                use_bias=(True, True, False),
                norm=None,
                act=("silu", "silu", None),
            )
        elif ffn_type == "mlp":
            approx_gelu = lambda: nn.GELU(approximate="tanh")
            self.mlp = Mlp(
                in_features=hidden_size, hidden_features=int(hidden_size * mlp_ratio), act_layer=approx_gelu, drop=0
            )
        elif ffn_type == "mbconvpreglu":
            self.mlp = MBConvPreGLU(
                in_dim=hidden_size,
                out_dim=hidden_size,
                mid_dim=int(hidden_size * mlp_ratio),
                use_bias=(True, True, False),
                norm=None,
                act=mlp_acts,
            )
        else:
            raise ValueError(f"{ffn_type} type is not defined.")
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        
        # 原始的调制参数表（用于空间注意力和MLP）
        self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size**0.5)
        
        # 为时间注意力添加单独的调制参数表
        self.temporal_scale_shift_table = nn.Parameter(torch.zeros(3, hidden_size) / hidden_size**0.5)
        
        self.attn_type = attn_type

    def forward(self, x, y, t, mask=None, HW=None, frames=None, **kwargs):
        
        B, N, C = x.shape
        
        # 从原始调制参数表中获取空间注意力和MLP的参数
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.scale_shift_table[None] + t.reshape(B, 6, -1)
        ).chunk(6, dim=1)
        
        # 获取时间步长投影
        t_projected = t.reshape(B, 6, -1)

        # 从时间注意力调制参数表中获取时间注意力的参数
        shift_temporal, scale_temporal, gate_temporal = (
            self.temporal_scale_shift_table[None] + t_projected[:, :3]
        ).chunk(3, dim=1)
        
        # 空间自注意力
        x_spatial = self.drop_path(gate_msa * self.attn(
            t2i_modulate(self.norm1(x), shift_msa, scale_msa), 
            HW=HW, frames=frames
        ))
        
        # 时间自注意力（如果使用线性注意力且有多帧）
        if frames is not None and frames > 1:
            x_temporal = self.drop_path(gate_temporal * self.temporal_attn(
                t2i_modulate(self.norm_temporal(x), shift_temporal, scale_temporal),
                frames=frames
            ))
            x = x + x_spatial + x_temporal
            print('************x_temporal: ', x_temporal.mean(), x_temporal.max(), x_temporal.min())
        else:
            print('frames is None')
            x = x + x_spatial
        
        # 交叉注意力
        x = x + self.cross_attn(x, y, mask,frames=frames,HW=HW)
        x = x + self.drop_path(gate_mlp * self.mlp(t2i_modulate(self.norm2(x), shift_mlp, scale_mlp), 
                                            HW = HW,
                                            FHW=(frames, HW[0], HW[1])))

        return x


#############################################################################
#                                 Core Sana Model                                #
#################################################################################
@MODELS.register_module()
class SanaMS_video_concat_conv(Sana):
    """
    Diffusion model with a Transformer backbone.
    """

    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        learn_sigma=True,
        pred_sigma=True,
        drop_path: float = 0.0,
        caption_channels=2304,
        pe_interpolation=1.0,
        config=None,
        model_max_length=300,
        qk_norm=False,
        y_norm=False,
        norm_eps=1e-5,
        attn_type="flash",
        ffn_type="mlp",
        use_pe=True,
        y_norm_scale_factor=1.0,
        patch_embed_kernel=None,
        mlp_acts=("silu", "silu", None),
        linear_head_dim=32,
        cross_norm=False,
        num_class_embeds=1000,
        low_res_channels=32,
        **kwargs,
    ):
        super().__init__(
            input_size=input_size,
            patch_size=patch_size,
            in_channels=in_channels,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            class_dropout_prob=class_dropout_prob,
            learn_sigma=learn_sigma,
            pred_sigma=pred_sigma,
            drop_path=drop_path,
            caption_channels=caption_channels,
            pe_interpolation=pe_interpolation,
            config=config,
            model_max_length=model_max_length,
            qk_norm=qk_norm,
            y_norm=y_norm,
            norm_eps=norm_eps,
            attn_type=attn_type,
            ffn_type=ffn_type,
            use_pe=use_pe,
            y_norm_scale_factor=y_norm_scale_factor,
            patch_embed_kernel=patch_embed_kernel,
            mlp_acts=mlp_acts,
            linear_head_dim=linear_head_dim,
            **kwargs,
        )
        self.h = self.w = 0
        self.frames = 0  # 添加帧数跟踪
        
        # self.rope_freqs = nn.Parameter(
        #     1.0 / (10000 ** (torch.arange(0, linear_head_dim, 2).float() / linear_head_dim)),
        #     requires_grad=False
        # )
        
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.t_block = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))
        self.pos_embed_ms = None
        
        self.class_embedder = nn.Embedding(num_class_embeds, hidden_size)

        kernel_size = patch_embed_kernel or patch_size
        # 修改为3D卷积，但在时间维度上kernel_size=1，stride=1
        self.low_res_conv = nn.Sequential(
            nn.Conv3d(3, low_res_channels // 2, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.SiLU(),
            nn.Conv3d(low_res_channels // 2, low_res_channels * 3 // 4, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.SiLU(),
            nn.Conv3d(low_res_channels * 3 // 4, low_res_channels, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )
        self.x_embedder = PatchEmbedMS3D(
            patch_size, 
            in_channels, 
            hidden_size, 
            kernel_size=kernel_size, 
            bias=True,
            low_res_channels=low_res_channels
        )
        self.y_embedder = CaptionEmbedder(
            in_channels=caption_channels,
            hidden_size=hidden_size,
            uncond_prob=class_dropout_prob,
            act_layer=approx_gelu,
            token_num=model_max_length,
        )
        drop_path = [x.item() for x in torch.linspace(0, drop_path, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList(
            [
                SanaMSBlock(
                    hidden_size,
                    num_heads,
                    mlp_ratio=mlp_ratio,
                    drop_path=drop_path[i],
                    input_size=(input_size // patch_size, input_size // patch_size),
                    qk_norm=qk_norm,
                    attn_type=attn_type,
                    ffn_type=ffn_type,
                    mlp_acts=mlp_acts,
                    linear_head_dim=linear_head_dim,
                    cross_norm=cross_norm,
                )
                for i in range(depth)
            ]
        )
        self.final_layer = T2IFinalLayer(hidden_size, patch_size, self.out_channels)

        self.initialize()

    def forward(self, x, timestep, y, low_res=None, low_res_clean=None, class_labels=None, mask=None, data_info=None, **kwargs):
        """
        Forward pass of Sana.
        x: (N, C, F, H, W) tensor of spatial inputs (videos)
        low_res: (N, 3, F, H', W') tensor of low resolution videos
        t: (N,) tensor of diffusion timesteps
        y: (N, 1, 120, C) tensor of class labels
        """
        bs = x.shape[0]
        x = x.to(self.dtype)
        low_res = low_res.to(self.dtype)
        timestep = timestep.to(self.dtype)
        y = y.to(self.dtype)
        
        # 处理mask的维度
        if mask is not None:         
            if mask.shape[0] != y.shape[0]:
                repeat_dims = [y.shape[0] // mask.shape[0]] + [1] * (mask.dim() - 1)
                # print(f"repeat_dims: {repeat_dims}")
                mask = mask.repeat(*repeat_dims)
            # print(f"处理后的mask.shape: {mask.shape}, mask.dim(): {mask.dim()}")
        
        # 获取视频帧数
        if len(x.shape) == 5:  # (B,C,F,H,W)
            self.frames = x.shape[2]
            self.h, self.w = x.shape[-2] // self.patch_size, x.shape[-1] // self.patch_size
            
            B, C, F, H, W = x.shape
            # print(f'刚进入模型x.shape: {x.shape}')
            
            # 处理低分辨率视频
            low_res_features = self.low_res_conv(low_res)  # (B, low_res_channels, F, H/8, W/8)
            
            x = torch.cat([x, low_res_features], dim=1)  # (B, C+low_res_channels, F, H, W)
            
            # 3D嵌入
            x = self.x_embedder(x)  # (B,F*H*W/patch_size^2, hidden_size)
            
            # 添加位置编码
            if self.use_pe:
                self.pos_embed_ms = (
                    torch.from_numpy(
                        get_2d_sincos_pos_embed(
                            self.pos_embed.shape[-1],
                            (self.h, self.w),
                            pe_interpolation=self.pe_interpolation,
                            base_size=self.base_size,
                        )
                    )
                    .unsqueeze(0)
                    .to(x.device)
                    .to(self.dtype)
                )
                x = x + self.pos_embed_ms
            
        else:
            print('no frames x.shape: ', x.shape)

        t = self.t_embedder(timestep)  # (B, hidden_size)
        
        if class_labels is not None:
            class_embed = self.class_embedder(class_labels).to(self.dtype)
            t = t + class_embed

        t0 = self.t_block(t)
        y = self.y_embedder(y, self.training, mask=mask)  # (N, D)
        if self.y_norm:
            y = self.attention_y_norm(y)

        if mask is not None:
            mask = mask.repeat(y.shape[0] // mask.shape[0], 1) if mask.shape[0] != y.shape[0] else mask
            mask = mask.squeeze(1).squeeze(1)
            if _xformers_available:
                y = y.squeeze(1).masked_select(mask.unsqueeze(-1) != 0).view(1, -1, x.shape[-1])
                y_lens = mask.sum(dim=1).tolist()
            else:
                y_lens = mask
        elif _xformers_available:
            y_lens = [y.shape[2]] * y.shape[0]
            y = y.squeeze(1).view(1, -1, x.shape[-1])
        else:
            raise ValueError(f"Attention type is not available due to _xformers_available={_xformers_available}.")


        # print(f'进入attention之前x.shape: {x.shape}')

        for block in self.blocks:
            x = auto_grad_checkpoint(
                block, x, y, t0, y_lens, (self.h, self.w), self.frames, **kwargs
            )  # (N, T, D) #support grad checkpoint

        x = self.final_layer(x, t)  # (N, T, patch_size ** 2 * out_channels)
        if F > 1:
            # 解包为视频
            x = self.unpatchify3d(x)  

        else:
            x = self.unpatchify(x)  # (B, out_channels, H, W)
            x = x.unsqueeze(2)  # 添加单帧维度: (B, out_channels, 1, H, W)

        return x

    def __call__(self, *args, **kwargs):
        """
        This method allows the object to be called like a function.
        It simply calls the forward method.
        """
        return self.forward(*args, **kwargs)

    def forward_with_dpmsolver(self, x, timestep, y, low_res=None, low_res_clean=None, class_labels=None, mask=None, data_info=None, **kwargs):
        """
        dpm solver donnot need variance prediction
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        model_out = self.forward(x, timestep, y, low_res=low_res, low_res_clean=low_res_clean, class_labels=class_labels, mask=mask, data_info=data_info, **kwargs)
        return model_out.chunk(2, dim=1)[0] if self.pred_sigma else model_out

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        assert self.h * self.w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], self.h, self.w, p, p, c))
        x = torch.einsum("nhwpqc->nchpwq", x)
        imgs = x.reshape(shape=(x.shape[0], c, self.h * p, self.w * p))
        return imgs

    def unpatchify3d(self, x):
        """
        x: (B, F*H*W, patch_size^2 * C)
        return: (B, C, F, H, W)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[1]  # 空间patch大小
        F = self.frames
        
        # 确保序列长度匹配
        assert F * self.h * self.w == x.shape[1], f"序列长度不匹配: {F * self.h * self.w} != {x.shape[1]}"
        
        # 重塑为3D体积 - 先分离帧维度
        x = x.reshape(shape=(x.shape[0], F, self.h, self.w, p, p, c))
        
        # 使用更明确的维度重排
        # 从 [B, F, H, W, p, p, C] 到 [B, C, F, H*p, W*p]
        x = x.permute(0, 6, 1, 2, 4, 3, 5)  # [B, C, F, H, p, W, p]
        videos = x.reshape(shape=(x.shape[0], c, F, self.h * p, self.w * p))
        
        return videos

    def initialize(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.t_block[1].weight, std=0.02)

        # Initialize caption embedding MLP:
        nn.init.normal_(self.y_embedder.y_proj.fc1.weight, std=0.02)
        nn.init.normal_(self.y_embedder.y_proj.fc2.weight, std=0.02)
        
        # Initialize class embedder to zero
        nn.init.zeros_(self.class_embedder.weight)

    def load_state_dict(self, state_dict, strict=False):
        """
        从SanaMS_concat_conv的预训练权重加载参数到SanaMS_concat_conv视频版本
        处理2D到3D模块的转换
        """
        # 创建新的state_dict，用于存储转换后的权重
        new_state_dict = {}
        model_state_dict = self.state_dict()
        
        # 处理所有权重
        for key in state_dict:
            if key not in model_state_dict:
                print(colored(f"跳过不匹配的键: {key}", "yellow"))
                continue
            
            # 获取预训练权重和当前模型权重
            pretrained_param = state_dict[key]
            model_param = model_state_dict[key]
            
            # 如果形状完全匹配，直接复制
            if pretrained_param.shape == model_param.shape:
                new_state_dict[key] = pretrained_param
                continue
            
            # 处理特殊情况：x_embedder.proj.weight (2D -> 3D)
            if key == 'x_embedder.proj.weight' and len(model_param.shape) == 5:  # 3D卷积
                # 获取当前3D卷积的权重形状
                old_weight = pretrained_param  # [out_c, in_c, k, k]
                new_weight = model_param.clone()  # [out_c, in_c, 1, k, k]
                
                # 确定要复制的通道数
                copy_in_channels = min(old_weight.shape[1], new_weight.shape[1])
                
                # 将2D权重扩展为3D权重 (添加时间维度)
                new_weight[:, :copy_in_channels, 0, :, :] = old_weight[:, :copy_in_channels, :, :]
                
                # 更新权重字典
                new_state_dict[key] = new_weight
                print(colored(f"转换{key}: 2D{old_weight.shape} -> 3D{new_weight.shape}", "green"))
                continue
            
            # 处理特殊情况：low_res_conv中的卷积层 (2D -> 3D)
            if 'low_res_conv' in key and '.weight' in key and len(model_param.shape) == 5:  # 3D卷积
                # 获取当前3D卷积的权重形状
                old_weight = pretrained_param  # [out_c, in_c, k, k]
                new_weight = model_param.clone()  # [out_c, in_c, 1, k, k]
                
                # 将2D权重扩展为3D权重 (添加时间维度)
                new_weight[:, :, 0, :, :] = old_weight
                
                # 更新权重字典
                new_state_dict[key] = new_weight
                print(colored(f"转换{key}: 2D{old_weight.shape} -> 3D{new_weight.shape}", "green"))
                continue
            
            # # 处理GLUMBConv中的卷积层 (2D -> 3D)
            # if 'blocks' in key and 'mlp' in key:
            #     # 检查是否为卷积权重
            #     if any(conv_name in key for conv_name in ['inverted_conv.conv.weight', 'depth_conv.conv.weight', 'point_conv.conv.weight']):
            #         old_weight = pretrained_param
            #         new_weight = model_param.clone()
                    
            #         # 根据不同类型的卷积层进行不同处理
            #         if 'inverted_conv.conv.weight' in key or 'point_conv.conv.weight' in key:
            #             # 1x1卷积 -> 1x1x1卷积
            #             # [out_c, in_c, 1, 1] -> [out_c, in_c, 1, 1, 1]
            #             new_weight[:, :, 0, :, :] = old_weight
            #         elif 'depth_conv.conv.weight' in key:
            #             # 深度卷积 -> 3D深度卷积
            #             # [out_c, 1, k, k] -> [out_c, 1, t_k, k, k]
            #             t_kernel_size = new_weight.shape[2]
            #             # 将权重复制到时间维度的中心位置
            #             mid_idx = t_kernel_size // 2
            #             new_weight[:, :, mid_idx, :, :] = old_weight
                    
            #         new_state_dict[key] = new_weight
            #         print(colored(f"转换{key}: 2D{old_weight.shape} -> 3D{new_weight.shape}", "green"))
            #         continue
                    
            #     # 处理卷积层的偏置项
            #     elif any(conv_name in key for conv_name in ['inverted_conv.conv.bias', 'depth_conv.conv.bias', 'point_conv.conv.bias']):
            #         # 偏置项形状通常不变，直接复制
            #         new_state_dict[key] = pretrained_param
            #         print(colored(f"复制卷积偏置项: {key}", "green"))
            #         continue
                    
            #     # 处理norm层参数
            #     elif any(norm_name in key for norm_name in ['.norm.weight', '.norm.bias', '.norm.running_mean', '.norm.running_var']):
            #         # norm层参数形状通常不变，直接复制
            #         new_state_dict[key] = pretrained_param
            #         print(colored(f"复制norm参数: {key}", "green"))
            #         continue
            
            # 其他情况：形状不匹配，跳过
            print(colored(f"跳过形状不匹配的参数: {key}, 预训练: {pretrained_param.shape}, 当前: {model_param.shape}", "yellow"))
        
        # 加载处理后的权重
        print(colored(f"成功转换 {len(new_state_dict)}/{len(state_dict)} 个参数", "green"))
        return nn.Module.load_state_dict(self, new_state_dict, strict=False)


#################################################################################
#                                   Sana Multi-scale Configs                              #
#################################################################################


@MODELS.register_module()
def SanaMS_video_600M_P1_D28_concat_conv(**kwargs):
    return SanaMS_video_concat_conv(depth=28, hidden_size=1152, patch_size=1, num_heads=16, **kwargs)


@MODELS.register_module()
def SanaMS_video_600M_P2_D28_concat_conv(**kwargs):
    return SanaMS_video_concat_conv(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)


@MODELS.register_module()
def SanaMS_video_600M_P4_D28_concat_conv(**kwargs):
    return SanaMS_video_concat_conv(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)


@MODELS.register_module()
def SanaMS_video_1600M_P1_D20_concat_conv(**kwargs):
    # 20 layers, 1648.48M
    return SanaMS_video_concat_conv(depth=20, hidden_size=2240, patch_size=1, num_heads=20, **kwargs)


@MODELS.register_module()
def SanaMS_video_1600M_P2_D20_concat_conv(**kwargs):
    # 28 layers, 1648.48M
    return SanaMS_video_concat_conv(depth=20, hidden_size=2240, patch_size=2, num_heads=20, **kwargs)


class PatchEmbedMS3D(nn.Module):
    """3D Video to Patch Embedding with support for LR video concat"""
    def __init__(
        self,
        patch_size=16,
        in_chans=4,
        embed_dim=768,
        kernel_size=None,
        padding=0,
        norm_layer=None,
        flatten=True,
        bias=True,
        low_res_channels=60,
    ):
        super().__init__()
        self.in_chans = in_chans
        kernel_size = kernel_size or patch_size
        
        # 支持3D patch_size
        if isinstance(patch_size, int):
            self.patch_size = (1, patch_size, patch_size)  # 默认时间维度不下采样
        else:
            self.patch_size = patch_size
            
        self.flatten = flatten

        if not padding and kernel_size % 2 > 0:
            padding = get_same_padding(kernel_size)

        # 3D卷积
        self.proj = nn.Conv3d(
            in_chans + low_res_channels,
            embed_dim,
            kernel_size=(1, kernel_size, kernel_size),  # 时间维度kernel=1
            stride=self.patch_size,
            padding=(0, padding, padding),
            bias=bias
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        """
        x: (B, C, F, H, W)
        """
        x = self.proj(x)  # (B, embed_dim, F, H/patch_size, W/patch_size)
        
        if self.flatten:
            B, C, F, H, W = x.shape
            # 保留批次和帧维度分开
            x = x.permute(0, 2, 3, 4, 1)  # (B, F, H, W, C)

            x = x.reshape(B*F,H*W, C)    # (B, F*H*W, C)
            x = self.norm(x)              # 归一化处理
            x = x.reshape(B, F*H*W, C)  # (B, F*H*W, C)
        else:
            x = self.norm(x)
        
        return x

