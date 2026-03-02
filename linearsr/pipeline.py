"""
LinearSR inference pipeline (4-way MoE).

"""
from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from diffusion import DPMS_MOE4, FlowEuler
from diffusion.model.builder import (
    build_model,
    get_tokenizer_and_text_encoder,
    get_vae,
    vae_decode,
)
from diffusion.model.utils import get_weight_dtype, prepare_prompt_ar
from diffusion.utils.config_lxh import LinearSRConfig_v1, model_init_config_linearsr_v1


def guidance_type_select(default_guidance_type: str, pag_scale: float, attn_type: str) -> str:
    """Choose guidance type based on pag_scale and attention type."""
    guidance_type = default_guidance_type
    if not (pag_scale > 1.0 and attn_type == "linear"):
        guidance_type = "classifier-free"
    elif pag_scale > 1.0 and attn_type == "linear":
        guidance_type = "classifier-free_PAG"
    return guidance_type


def only_resize_tensor(samples: torch.Tensor, new_width: int, new_height: int) -> torch.Tensor:
    """Resize tensor to target size without cropping."""
    if samples.shape[2:] != (new_height, new_width):
        samples = F.interpolate(samples, size=(new_height, new_width), mode="bilinear", align_corners=False)
    return samples


def _default_logger() -> logging.Logger:
    logger = logging.getLogger("LinearSR")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


@dataclass
class LinearSRInferenceConfig(LinearSRConfig_v1):
    """Configuration wrapper used by pyrallis."""

    config: Optional[str] = "configs/linearsr_moe4.yaml"
    model_path_1: str = field(default="path/to/model1.pth")
    model_path_2: str = field(default="path/to/model2.pth")
    model_path_3: str = field(default="path/to/model3.pth")
    model_path_4: str = field(default="path/to/model4.pth")
    output: str = "./output"
    bs: int = 1
    image_size: int = 1024
    cfg_scale: float = 5.0
    pag_scale: float = 2.0
    seed: int = 42
    step: int = -1
    custom_image_size: Optional[int] = None
    noise_level: int = 50


class LinearSRPipeline(nn.Module):
    """
    Four-expert (MoE) super-resolution pipeline.
    Accepts a low-resolution image and returns a 4x upscaled result.
    """

    def __init__(
        self,
        config_path: str | Path = "configs/linearsr_moe4.yaml",
        device: Optional[str] = None,
        text_encoder_name: Optional[str] = None,
        text_encoder_path: Optional[str] = None,
        vae_pretrained: Optional[str] = None,
        local_files_only: bool = False,
    ):
        super().__init__()
        config_path = Path(config_path)
        assert config_path.exists(), f"Config not found: {config_path}"

        # Pyrallis parses YAML into the inference config dataclass
        import pyrallis  # local import to avoid hard dependency when unused

        self.args: LinearSRInferenceConfig = pyrallis.load(LinearSRInferenceConfig, open(config_path))
        self.config = self.args
        self.local_files_only = local_files_only
        self.text_encoder_path = text_encoder_path

        if text_encoder_name:
            self.config.text_encoder.text_encoder_name = text_encoder_name
        if vae_pretrained:
            self.config.vae.vae_pretrained = vae_pretrained

        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.logger = _default_logger()
        self.progress_fn = lambda progress, desc: None
        self._boundary_info_key = None

        self.image_size = self.config.model.image_size
        self.latent_size = self.image_size // self.config.vae.vae_downsample_rate
        self.max_sequence_length = self.config.text_encoder.model_max_length
        self.flow_shift = self.config.scheduler.flow_shift
        guidance_type = "classifier-free_PAG"

        self.weight_dtype = get_weight_dtype(self.config.model.mixed_precision)
        self.vae_dtype = get_weight_dtype(self.config.vae.weight_dtype)

        # single aspect ratio for SR
        self.base_ratios = {"1.0": [float(self.image_size), float(self.image_size)]}
        self.vis_sampler = self.config.scheduler.vis_sampler
        self.guidance_type = guidance_type_select(
            guidance_type, self.args.pag_scale, self.config.model.attn_type
        )

        # build VAE and text encoder
        self.vae = self.build_vae(self.config.vae)
        self.tokenizer, self.text_encoder = self.build_text_encoder(self.config.text_encoder)

        # build four expert models
        self.model1 = self.build_expert_model(self.config)
        self.model2 = self.build_expert_model(self.config)
        self.model3 = self.build_expert_model(self.config)
        self.model4 = self.build_expert_model(self.config)
        self.models = [self.model1, self.model2, self.model3, self.model4]
        # fallback single model reference for FlowEuler mode
        self.model = self.model1

        # pre-compute null embedding
        with torch.no_grad():
            null_caption_token = self.tokenizer(
                "", max_length=self.max_sequence_length, padding="max_length", truncation=True, return_tensors="pt"
            ).to(self.device)
            self.null_caption_embs = self.text_encoder(
                null_caption_token.input_ids, null_caption_token.attention_mask
            )[0]

        # noise model (matches training)
        from diffusion.model.nets.upscaling import AddNoise

        self.noise_model = AddNoise({"timesteps": 1000, "linear_start": 0.0001, "linear_end": 0.02})
        self.noise_model = self.noise_model.to(self.device)
        self.noise_model.eval()

    def build_vae(self, config):
        return get_vae(
            config.vae_type,
            config.vae_pretrained,
            self.device,
            local_files_only=self.local_files_only,
        ).to(self.vae_dtype)

    def build_text_encoder(self, config):
        tokenizer, text_encoder = get_tokenizer_and_text_encoder(
            name=config.text_encoder_name,
            device=self.device,
            local_files_only=self.local_files_only,
            text_encoder_path=self.text_encoder_path,
        )
        return tokenizer, text_encoder

    def build_expert_model(self, config):
        model_kwargs = model_init_config_linearsr_v1(config, latent_size=self.latent_size)
        model = build_model(
            config.model.model,
            use_fp32_attention=config.model.get("fp32_attention", False)
            and config.model.mixed_precision != "bf16",
            **model_kwargs,
        )
        return model

    def _load_state_dict(self, model_path: str) -> dict:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=FutureWarning,
                message=r"You are using `torch.load` with `weights_only=False`.*",
            )
            try:
                state = torch.load(model_path, map_location="cpu", weights_only=False)
            except TypeError:
                # Backward compatibility for torch versions without weights_only arg.
                state = torch.load(model_path, map_location="cpu")
        return state.get("state_dict", state)

    def from_pretrained(
        self,
        model_path_1: str,
        model_path_2: str,
        model_path_3: str,
        model_path_4: str,
        offload_models: bool = False,
    ) -> "LinearSRPipeline":
        state_dict_cache = {}
        model_paths = [model_path_1, model_path_2, model_path_3, model_path_4]
        for i, model_path in enumerate(model_paths):
            if model_path in state_dict_cache:
                state_dict = state_dict_cache[model_path]
            else:
                state_dict = self._load_state_dict(model_path)
                state_dict_cache[model_path] = state_dict

            # remove position embedding if present (incompatible shapes)
            if "pos_embed" in state_dict:
                state_dict = state_dict.copy()
                state_dict.pop("pos_embed")

            missing, unexpected = self.models[i].load_state_dict(state_dict, strict=False)
            self.models[i].eval().to(self.weight_dtype)

            if offload_models:
                self.models[i].to("cpu")
            else:
                self.models[i].to(self.device)
        return self

    def register_progress_bar(self, progress_fn=None):
        self.progress_fn = progress_fn if progress_fn is not None else self.progress_fn

    @torch.inference_mode()
    def forward(
        self,
        prompt: Optional[str] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        negative_prompt: str = "",
        num_inference_steps: int = 20,
        guidance_scale: float = 5.0,
        pag_guidance_scale: float = 2.5,
        num_images_per_prompt: int = 1,
        generator: torch.Generator | None = None,
        latents: Optional[torch.Tensor] = None,
        low_res_image: Optional[Image.Image | torch.Tensor] = None,
        noise_level: int = 50,
        boundaries: List[float] = (0.25, 0.5, 0.75),
        offload_models: bool = False,
        return_timing: bool = False,
    ):
        if low_res_image is None:
            raise ValueError("low_res_image is required for super-resolution.")

        if not isinstance(low_res_image, torch.Tensor):
            transform = transforms.Compose(
                [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
            )
            low_res_image = transform(low_res_image).unsqueeze(0).to(self.device)
        elif low_res_image.dim() == 3:
            low_res_image = low_res_image.unsqueeze(0)

        low_res_image = low_res_image.to(self.weight_dtype)
        lr_height, lr_width = low_res_image.shape[-2], low_res_image.shape[-1]
        target_height, target_width = lr_height * 4, lr_width * 4
        self.ori_height, self.ori_width = target_height, target_width

        vae_downsample_rate = self.config.vae.vae_downsample_rate
        self.height = max((target_height // vae_downsample_rate) * vae_downsample_rate, vae_downsample_rate)
        self.width = max((target_width // vae_downsample_rate) * vae_downsample_rate, vae_downsample_rate)
        self.latent_size_h, self.latent_size_w = (
            self.height // vae_downsample_rate,
            self.width // vae_downsample_rate,
        )

        model_lr_height, model_lr_width = self.height // 4, self.width // 4
        if low_res_image.shape[-2:] != (model_lr_height, model_lr_width):
            resize_transform = transforms.Resize(
                (model_lr_height, model_lr_width), interpolation=transforms.InterpolationMode.BICUBIC
            )
            low_res_image = resize_transform(low_res_image)

        # add noise
        low_res_clean = low_res_image.to(self.device)
        low_res_noised = self.noise_model(low_res_clean, noise_level)

        self.guidance_type = guidance_type_select(self.guidance_type, pag_guidance_scale, self.config.model.attn_type)
        if self.guidance_type == "classifier-free_PAG":
            low_res_val = torch.cat([low_res_noised, low_res_noised, low_res_noised], dim=0)
            low_res_clean = torch.cat([low_res_clean, low_res_clean, low_res_clean], dim=0)
        else:
            low_res_val = torch.cat([low_res_noised, low_res_noised], dim=0)
            low_res_clean = torch.cat([low_res_clean, low_res_clean], dim=0)

        integer_boundaries = [int(b * self.config.scheduler.train_sampling_steps) for b in boundaries]
        boundary_key = (tuple(float(b) for b in boundaries), int(self.config.scheduler.train_sampling_steps))
        if self._boundary_info_key != boundary_key:
            self.logger.info(
                f"Boundary ratios: {boundaries}, total steps: {self.config.scheduler.train_sampling_steps}, "
                f"integer boundaries: {integer_boundaries}"
            )
            self._boundary_info_key = boundary_key

        if negative_prompt:
            null_caption_token = self.tokenizer(
                negative_prompt,
                max_length=self.max_sequence_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            self.null_caption_embs = self.text_encoder(
                null_caption_token.input_ids, null_caption_token.attention_mask
            )[0]

        prompt = prompt or ""
        prompts = prompt if isinstance(prompt, list) else [prompt]
        samples = []
        diffusion_time = 0.0
        single_step_time = 0.0

        for prompt in prompts:
            prompts_text, hw, ar = (
                [],
                torch.tensor([[self.image_size, self.image_size]], dtype=torch.float, device=self.device).repeat(
                    num_images_per_prompt, 1
                ),
                torch.tensor([[1.0]], device=self.device).repeat(num_images_per_prompt, 1),
            )

            for _ in range(num_images_per_prompt):
                prompts_text.append(prepare_prompt_ar(prompt, self.base_ratios, device=self.device, show=False)[0].strip())

            with torch.no_grad():
                if not self.config.text_encoder.chi_prompt:
                    max_length_all = self.config.text_encoder.model_max_length
                    prompts_all = prompts_text
                else:
                    chi_prompt = "\n".join(self.config.text_encoder.chi_prompt)
                    prompts_all = [chi_prompt + prompt for prompt in prompts_text]
                    num_chi_prompt_tokens = len(self.tokenizer.encode(chi_prompt))
                    max_length_all = num_chi_prompt_tokens + self.config.text_encoder.model_max_length - 2

                caption_token = self.tokenizer(
                    prompts_all,
                    max_length=max_length_all,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                ).to(device=self.device)
                select_index = [0] + list(range(-self.config.text_encoder.model_max_length + 1, 0))
                caption_embs = self.text_encoder(caption_token.input_ids, caption_token.attention_mask)[0][:, None][
                    :, :, select_index
                ].to(self.weight_dtype)
                emb_masks = caption_token.attention_mask[:, select_index]
                null_y = self.null_caption_embs.repeat(len(prompts_text), 1, 1)[:, None].to(self.weight_dtype)

                n = len(prompts_text)
                if latents is None:
                    z = torch.randn(
                        n,
                        self.config.vae.vae_latent_dim,
                        self.latent_size_h,
                        self.latent_size_w,
                        generator=generator,
                        device=self.device,
                    )
                else:
                    z = latents.to(self.device)

                class_labels = torch.tensor([noise_level], dtype=torch.long, device=self.device)
                if self.guidance_type == "classifier-free_PAG":
                    class_labels = torch.cat([class_labels] * n * 3)
                else:
                    class_labels = torch.cat([class_labels] * n * 2)

                model_kwargs = dict(
                    data_info={"img_hw": hw, "aspect_ratio": ar},
                    mask=emb_masks,
                    low_res=low_res_val,
                    low_res_clean=low_res_clean,
                    class_labels=class_labels,
                )

                diffusion_start = time.time()
                if self.vis_sampler == "flow_euler":
                    flow_solver = FlowEuler(
                        self.model,
                        condition=caption_embs,
                        uncondition=null_y,
                        cfg_scale=guidance_scale,
                        model_kwargs=model_kwargs,
                    )
                    sample = flow_solver.sample(z, steps=num_inference_steps)
                elif self.vis_sampler == "flow_dpm-solver":
                    scheduler = DPMS_MOE4(
                        models=self.models,
                        boundaries=integer_boundaries,
                        condition=caption_embs,
                        uncondition=null_y,
                        guidance_type=self.guidance_type,
                        cfg_scale=guidance_scale,
                        pag_scale=pag_guidance_scale,
                        pag_applied_layers=self.config.model.pag_applied_layers,
                        model_type="flow",
                        model_kwargs=model_kwargs,
                        schedule="FLOW",
                        offload_models=offload_models,
                    )
                    scheduler.register_progress_bar(self.progress_fn)
                    sample = scheduler.sample(
                        z,
                        steps=num_inference_steps,
                        order=2,
                        skip_type="time_uniform_flow",
                        method="multistep",
                        flow_shift=self.flow_shift,
                    )
                else:
                    raise ValueError(f"Unsupported sampler: {self.vis_sampler}")
                diffusion_time = time.time() - diffusion_start
                single_step_time = diffusion_time / max(num_inference_steps, 1)

            sample = sample.to(self.vae_dtype)
            with torch.no_grad():
                sample = vae_decode(self.config.vae.vae_type, self.vae, sample)

            sample = only_resize_tensor(sample, self.ori_width, self.ori_height)
            samples.append(sample)

            if return_timing:
                return sample, {
                    "diffusion_time": diffusion_time,
                    "single_step_time": single_step_time,
                    "num_inference_steps": num_inference_steps,
                }
            else:
                return sample

        if return_timing:
            return samples, {
                "diffusion_time": 0.0,
                "single_step_time": 0.0,
                "num_inference_steps": num_inference_steps,
            }
        return samples
