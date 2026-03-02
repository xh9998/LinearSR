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
        self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size**0.5)

    def forward(self, x, y, t, mask=None, HW=None, **kwargs):
        B, N, C = x.shape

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
class SanaMS_concat_conv_dino_vae(Sana):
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
        low_res_channels=16,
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
        self.t_block = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))
        self.pos_embed_ms = None
        
        self.class_embedder = nn.Embedding(num_class_embeds, hidden_size)

        kernel_size = patch_embed_kernel or patch_size
        self.low_res_conv = nn.Sequential(
            nn.Conv2d(3, low_res_channels // 2, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(low_res_channels // 2, low_res_channels, kernel_size=3, stride=1, padding=1),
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

        for block in self.blocks:
            x = auto_grad_checkpoint(
                block, x, y, t0, y_lens, (self.h, self.w), **kwargs
            )  # (N, T, D) #support grad checkpoint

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

    def load_state_dict(self, state_dict, strict=True):
        """处理预训练权重加载，特别是PatchEmbedMS的权重和low_res_conv的权重"""
        # 记录被跳过的权重
        skipped_weights = []
        
        # 预处理权重字典，检查所有权重并决定哪些需要跳过
        keys_to_remove = []
        for key in state_dict.keys():
            if key not in self.state_dict():
                print(colored(f"跳过未知权重: {key}", "yellow"))
                keys_to_remove.append(key)
                continue
                
            old_shape = state_dict[key].shape
            new_shape = self.state_dict()[key].shape
            
            # 检查权重形状是否匹配
            if old_shape != new_shape:
                # 检查是否差异太大（超过30%的参数差异）
                old_size = torch.tensor(old_shape).prod().item()
                new_size = torch.tensor(new_shape).prod().item()
                
                # 计算更保守的阈值：维度数量变化或者显著的大小变化
                dim_changed = len(old_shape) != len(new_shape)
                size_changed = abs(old_size - new_size) / max(old_size, new_size) > 0.3
                
                # 特殊处理某些关键权重
                if any(name in key for name in ['x_embedder.proj', 'low_res_conv', 'final_layer.linear']):
                    print(colored(f"检查关键权重: {key}, 旧形状: {old_shape}, 新形状: {new_shape}", "yellow"))
                    
                    # 特别处理final_layer
                    if 'final_layer.linear' in key:
                        # 输出维度变化，这个变化较大，可能需要随机初始化
                        if key.endswith('.weight') and old_shape[0] != new_shape[0]:
                            print(colored(f"final_layer输出维度变化太大，选择随机初始化: {old_shape} -> {new_shape}", "red"))
                            keys_to_remove.append(key)
                            skipped_weights.append(key)
                        elif key.endswith('.bias') and old_shape[0] != new_shape[0]:
                            print(colored(f"final_layer偏置维度变化太大，选择随机初始化: {old_shape} -> {new_shape}", "red"))
                            keys_to_remove.append(key)
                            skipped_weights.append(key)
                    
                    # 特别处理low_res_conv第一层
                    elif 'low_res_conv.0' in key:
                        # 第一层卷积
                        if key.endswith('.weight'):
                            # 检查输出通道数是否不匹配
                            if old_shape[0] != new_shape[0]:
                                print(colored(f"low_res_conv第一层输出通道数不匹配，选择随机初始化: {old_shape} -> {new_shape}", "red"))
                                keys_to_remove.append(key)
                                skipped_weights.append(key)
                        elif key.endswith('.bias') and old_shape[0] != new_shape[0]:
                            print(colored(f"low_res_conv第一层偏置维度不匹配，选择随机初始化: {old_shape} -> {new_shape}", "red"))
                            keys_to_remove.append(key)
                            skipped_weights.append(key)
                    
                    # 特别处理low_res_conv第二层
                    elif 'low_res_conv.2' in key:
                        # 这是低分辨率卷积的第二层
                        if key.endswith('.weight'):
                            in_out_changed = (old_shape[0] != new_shape[0]) or (old_shape[1] != new_shape[1])
                            if in_out_changed:
                                print(colored(f"low_res_conv通道数变化太大，选择随机初始化: {old_shape} -> {new_shape}", "red"))
                                keys_to_remove.append(key)
                                skipped_weights.append(key)
                        elif key.endswith('.bias') and old_shape[0] != new_shape[0]:
                            print(colored(f"low_res_conv偏置维度变化太大，选择随机初始化: {old_shape} -> {new_shape}", "red"))
                            keys_to_remove.append(key)
                            skipped_weights.append(key)
                
                # 如果维度数量变化或者大小变化超过阈值，则跳过
                elif dim_changed or size_changed:
                    print(colored(f"权重差异太大，选择随机初始化: {key}, {old_shape} -> {new_shape}", "red"))
                    keys_to_remove.append(key)
                    skipped_weights.append(key)
        
        # 移除不兼容的权重
        for key in keys_to_remove:
            if key in state_dict:
                del state_dict[key]
        
        # 获取x_embedder的proj权重 - 使用简化处理
        if 'x_embedder.proj.weight' in state_dict:
            old_weight = state_dict['x_embedder.proj.weight']
            new_weight = self.state_dict()['x_embedder.proj.weight']
            
            if old_weight.shape != new_weight.shape:
                print(colored(f"x_embedder.proj.weight形状不匹配且差异较大: {old_weight.shape} -> {new_weight.shape}", "red"))
                print(colored("选择随机初始化x_embedder.proj权重", "red"))
                # 如果形状差异较大，删除该权重，让模型随机初始化
                del state_dict['x_embedder.proj.weight']
                if 'x_embedder.proj.bias' in state_dict:
                    del state_dict['x_embedder.proj.bias']
                skipped_weights.append('x_embedder.proj.weight')
        
        # 特别处理y_embedder.y_embedding参数的维度问题 - 只处理简单情况
        if 'y_embedder.y_embedding' in state_dict:
            old_embed = state_dict['y_embedder.y_embedding']
            new_embed = self.state_dict()['y_embedder.y_embedding']
            
            if old_embed.shape != new_embed.shape:
                # 只处理简单的维度挤压情况
                if len(old_embed.shape) > len(new_embed.shape) and old_embed.shape[0] == 1:
                    try:
                        state_dict['y_embedder.y_embedding'] = old_embed.squeeze(0)
                        print(colored(f"简单处理y_embedder.y_embedding: {old_embed.shape} -> {state_dict['y_embedder.y_embedding'].shape}", "green"))
                    except:
                        print(colored(f"无法简单处理y_embedder.y_embedding，选择随机初始化", "red"))
                        del state_dict['y_embedder.y_embedding']
                        skipped_weights.append('y_embedder.y_embedding')
                else:
                    print(colored(f"y_embedder.y_embedding形状差异太大: {old_embed.shape} -> {new_embed.shape}", "red"))
                    del state_dict['y_embedder.y_embedding']
                    skipped_weights.append('y_embedder.y_embedding')
        
        # 调用父类的load_state_dict，使用非严格模式
        print(colored(f"跳过了{len(skipped_weights)}个权重参数，其余参数尝试加载", "green"))
        if skipped_weights:
            print(colored(f"被跳过的权重: {', '.join(skipped_weights)}", "yellow"))
        return super().load_state_dict(state_dict, strict=False)  # 使用非严格模式加载，忽略缺失参数


#################################################################################
#                                   Sana Multi-scale Configs                              #
#################################################################################


@MODELS.register_module()
def SanaMS_600M_P1_D28_concat_conv_dino_vae(**kwargs):
    return SanaMS_concat_conv_dino_vae(depth=28, hidden_size=1152, patch_size=1, num_heads=16, **kwargs)


@MODELS.register_module()
def SanaMS_600M_P2_D28_concat_conv_dino_vae(**kwargs):
    return SanaMS_concat_conv_dino_vae(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)


@MODELS.register_module()
def SanaMS_600M_P4_D28_concat_conv_dino_vae(**kwargs):
    return SanaMS_concat_conv_dino_vae(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)


@MODELS.register_module()
def SanaMS_1600M_P1_D20_concat_conv_dino_vae(**kwargs):
    # 20 layers, 1648.48M
    return SanaMS_concat_conv_dino_vae(depth=20, hidden_size=2240, patch_size=1, num_heads=20, **kwargs)


@MODELS.register_module()
def SanaMS_1600M_P2_D20_concat_conv_dino_vae(**kwargs):
    # 28 layers, 1648.48M
    return SanaMS_concat_conv_dino_vae(depth=20, hidden_size=2240, patch_size=2, num_heads=20, **kwargs)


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
        low_res_channels=16,  # 从32改为16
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
