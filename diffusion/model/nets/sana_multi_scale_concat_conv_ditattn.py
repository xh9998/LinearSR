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
from timm.models.layers import DropPath
from termcolor import colored

from diffusion.model.utils import get_same_padding, to_2tuple
from diffusion.model.builder import MODELS
from diffusion.model.nets.basic_modules import DWMlp, GLUMBConv, MBConvPreGLU, Mlp
from diffusion.model.nets.sana import Sana, get_2d_sincos_pos_embed
from diffusion.model.nets.sana_blocks import (
    Attention,
    CaptionEmbedder,
    FlashAttention,
    LiteLA,
    MultiHeadCrossAttention,
    # PatchEmbedMS,
    T2IFinalLayer,
    t2i_modulate,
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
        use_extra_flash_attn=False,
        **block_kwargs,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.use_extra_flash_attn = use_extra_flash_attn
        
        if use_extra_flash_attn:
            self.extra_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
            self.extra_attn = FlashAttention(
                hidden_size,
                num_heads=num_heads,
                qkv_bias=True,
                qk_norm=qk_norm,
                **block_kwargs,
            )
        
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
        if use_extra_flash_attn:
            self.scale_shift_table = nn.Parameter(torch.randn(9, hidden_size) / hidden_size**0.5)
            with torch.no_grad():
                self.scale_shift_table[2].fill_(0)
        else:
            self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size**0.5)

    def forward(self, x, y, t, mask=None, HW=None, **kwargs):
        B, N, C = x.shape

        if self.use_extra_flash_attn:
            shift_extra, scale_extra, gate_extra, shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self.scale_shift_table[None] + t.reshape(B, 9, -1)
            ).chunk(9, dim=1)
            
            x = x + self.drop_path(gate_extra * self.extra_attn(t2i_modulate(self.extra_norm(x), shift_extra, scale_extra), HW=HW))
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                self.scale_shift_table[None] + t.reshape(B, 6, -1)
            ).chunk(6, dim=1)
        
        x = x + self.drop_path(gate_msa * self.attn(t2i_modulate(self.norm1(x), shift_msa, scale_msa), HW=HW))
        x = x + self.cross_attn(x, y, mask)
        x = x + self.drop_path(gate_mlp * self.mlp(t2i_modulate(self.norm2(x), shift_mlp, scale_mlp), HW=HW))

        return x


#############################################################################
#                                 Core Sana Model                                #
#################################################################################
@MODELS.register_module()
class SanaMS_concat_conv_ditattn(Sana):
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
        use_extra_flash_attn=False,
        extra_flash_attn_layers=3,  # 新增参数，控制前几层使用额外的Flash注意力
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
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        
        # 使用标准的6参数t_block
        self.t_block = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))
        
        # 为前extra_flash_attn_layers层创建额外的参数生成器
        if use_extra_flash_attn and extra_flash_attn_layers > 0:
            self.extra_t_blocks = nn.ModuleList([
                nn.Linear(hidden_size, 3 * hidden_size, bias=True)
                for _ in range(extra_flash_attn_layers)
            ])
            # 初始化额外参数生成器，使gate_extra初始为0
            for block in self.extra_t_blocks:
                with torch.no_grad():
                    # 确保gate_extra初始为0
                    if block.bias is not None:
                        block.bias[2*hidden_size:3*hidden_size].fill_(0)
        
        self.pos_embed_ms = None
        
        self.class_embedder = nn.Embedding(num_class_embeds, hidden_size)

        kernel_size = patch_embed_kernel or patch_size
        self.low_res_conv = nn.Sequential(
            nn.Conv2d(3, low_res_channels // 2, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(low_res_channels // 2, low_res_channels * 3 // 4, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(low_res_channels * 3 // 4, low_res_channels, kernel_size=3, stride=2, padding=1),
        )
        self.x_embedder = PatchEmbedMS(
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

        self.extra_flash_attn_layers = extra_flash_attn_layers if use_extra_flash_attn else 0
        # print(f"use_extra_flash_attn: {use_extra_flash_attn}, extra_flash_attn_layers: {self.extra_flash_attn_layers}")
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
                    use_extra_flash_attn=use_extra_flash_attn and i < self.extra_flash_attn_layers,  # 使用参数控制
                )
                for i in range(depth)
            ]
        )
        self.final_layer = T2IFinalLayer(hidden_size, patch_size, self.out_channels)

        self.initialize()

    def forward(self, x, timestep, y, low_res=None, low_res_clean=None, class_labels=None, mask=None, data_info=None, **kwargs):
        """
        Forward pass of Sana.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        lr_image: (N, 3, H', W') tensor of low resolution images
        t: (N,) tensor of diffusion timesteps
        y: (N, 1, 120, C) tensor of class labels
        """
        bs = x.shape[0]
        x = x.to(self.dtype)
        low_res = low_res.to(self.dtype)
        timestep = timestep.to(self.dtype)
        y = y.to(self.dtype)
        
        print(f'模型内部y.shape: {y.shape} mask.shape: {mask.shape}')
        
        # 使用卷积层处理低分辨率图像
        low_res_features = self.low_res_conv(low_res)  # 输出shape: [B, 60, H/8, W/8]
        
        # 拼接原始输入和低分辨率特征
        x = torch.cat([x, low_res_features], dim=1)  # 现在是4+60通道
        
        self.h, self.w = x.shape[-2] // self.patch_size, x.shape[-1] // self.patch_size
        if self.use_pe:
            x = self.x_embedder(x)
            if self.pos_embed_ms is None or self.pos_embed_ms.shape[1:] != x.shape[1:]:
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
            x += self.pos_embed_ms  # (N, T, D), where T = H * W / patch_size ** 2
        else:
            x = self.x_embedder(x)

        t = self.t_embedder(timestep)  # (N, D)
        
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

        for i, block in enumerate(self.blocks):
            # 如果是前extra_flash_attn_layers层且使用额外的Flash注意力
            if hasattr(self, 'extra_t_blocks') and i < len(self.extra_t_blocks) and block.use_extra_flash_attn:
                # 生成额外的3个参数
                extra_t = self.extra_t_blocks[i](t)
                # 将额外的3个参数与标准的6个参数拼接
                t_full = torch.cat([extra_t, t0], dim=1)
                x = auto_grad_checkpoint(
                    block, x, y, t_full, y_lens, (self.h, self.w), **kwargs
                )
            else:
                x = auto_grad_checkpoint(
                    block, x, y, t0, y_lens, (self.h, self.w), **kwargs
                )

        x = self.final_layer(x, t)  # (N, T, patch_size ** 2 * out_channels)
        x = self.unpatchify(x)  # (N, out_channels, H, W)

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
        """处理预训练权重加载，特别是对于新增的额外Flash注意力层和PatchEmbedMS的权重"""
        import math
        from termcolor import colored
        
        # 创建新的state_dict副本，避免修改原始字典
        new_state_dict = {}
        modified_count = 0
        
        # 处理x_embedder.proj.weight
        if 'x_embedder.proj.weight' in state_dict:
            old_weight = state_dict['x_embedder.proj.weight']
            new_weight = self.x_embedder.proj.weight.data
            
            # 检查通道数是否不同
            if old_weight.shape[1] != new_weight.shape[1]:
                # 将预训练权重复制到原始通道
                in_chans = min(old_weight.shape[1], self.x_embedder.in_chans)
                new_weight[:, :in_chans, :, :] = old_weight[:, :in_chans, :, :]
                
                # 将新增通道的权重初始化为小随机值
                if new_weight.shape[1] > old_weight.shape[1]:
                    new_weight[:, old_weight.shape[1]:, :, :].normal_(0, 0.02)
                
                # 更新权重字典
                new_state_dict['x_embedder.proj.weight'] = new_weight
                print(colored(f"已处理x_embedder.proj.weight: 从{old_weight.shape}调整到{new_weight.shape}", "green"))
            else:
                new_state_dict['x_embedder.proj.weight'] = old_weight
        
        # 检查模型是否使用了额外的Flash注意力层
        use_extra_flash_attn = self.extra_flash_attn_layers > 0
        
        # 处理其他权重
        for key, value in state_dict.items():
            if key == 'x_embedder.proj.weight':
                # 已在上面处理过
                continue
                
            # 处理每个block的scale_shift_table
            if use_extra_flash_attn and 'blocks.' in key and '.scale_shift_table' in key and value.shape[0] == 6:
                block_idx = int(key.split('.')[1])  # 获取block索引
                
                # 只处理前extra_flash_attn_layers层
                if block_idx < self.extra_flash_attn_layers:
                    hidden_size = self.blocks[block_idx].hidden_size
                    
                    # 创建新的9×hidden_size的表
                    new_table = torch.zeros((9, value.shape[1]), device=value.device, dtype=value.dtype)
                    # 将原来的6个参数放在新表的后6个位置
                    new_table[3:9] = value
                    # 初始化新的3个参数
                    new_table[:3].normal_(0, 1 / math.sqrt(hidden_size))
                    # 确保gate_extra初始化为0
                    new_table[2].fill_(0)
                    
                    new_state_dict[key] = new_table
                    modified_count += 1
                else:
                    new_state_dict[key] = value
            else:
                new_state_dict[key] = value
        
        # 使用修改后的state_dict
        result = super().load_state_dict(new_state_dict, strict=strict)
        
        # 打印加载信息
        if use_extra_flash_attn and modified_count > 0:
            print(f"成功加载预训练权重！已处理前 {self.extra_flash_attn_layers} 层中的 {modified_count} 个额外Flash注意力层参数表。")
        else:
            print("成功加载预训练权重！模型使用标准配置。")
            
        return result


#################################################################################
#                                   Sana Multi-scale Configs                              #
#################################################################################


@MODELS.register_module()
def SanaMS_600M_P1_D28_concat_conv_ditattn(**kwargs):
    return SanaMS_concat_conv_ditattn(depth=28, hidden_size=1152, patch_size=1, num_heads=16, **kwargs)


@MODELS.register_module()
def SanaMS_600M_P2_D28_concat_conv_ditattn(**kwargs):
    return SanaMS_concat_conv_ditattn(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)


@MODELS.register_module()
def SanaMS_600M_P4_D28_concat_conv_ditattn(**kwargs):
    return SanaMS_concat_conv_ditattn(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)


@MODELS.register_module()
def SanaMS_1600M_P1_D20_concat_conv_ditattn(**kwargs):
    # 20 layers, 1648.48M
    return SanaMS_concat_conv_ditattn(depth=20, hidden_size=2240, patch_size=1, num_heads=20, **kwargs)


@MODELS.register_module()
def SanaMS_1600M_P2_D20_concat_conv_ditattn(**kwargs):
    # 28 layers, 1648.48M
    return SanaMS_concat_conv_ditattn(depth=20, hidden_size=2240, patch_size=2, num_heads=20, **kwargs)


class PatchEmbedMS(nn.Module):
    """2D Image to Patch Embedding with support for LR image concat"""
    def __init__(
        self,
        patch_size=16,
        in_chans=4,  # 原始输入通道数
        embed_dim=768,
        kernel_size=None,
        padding=0,
        norm_layer=None,
        flatten=True,
        bias=True,
        low_res_channels=60,  # 新增参数
    ):
        super().__init__()
        self.in_chans = in_chans
        kernel_size = kernel_size or patch_size
        patch_size = to_2tuple(patch_size)
        self.patch_size = patch_size
        self.flatten = flatten

        if not padding and kernel_size % 2 > 0:
            padding = get_same_padding(kernel_size)

        # 使用传入的low_res_channels参数
        self.proj = nn.Conv2d(
            in_chans + low_res_channels,  # 动态计算输入通道数
            embed_dim,
            kernel_size=kernel_size,
            stride=patch_size,
            padding=padding,
            bias=bias
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.proj(x)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # BCHW -> BNC
        x = self.norm(x)
        return x
