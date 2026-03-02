import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class BaseConfig_v3:
    def get(self, attribute_name, default=None):
        return getattr(self, attribute_name, default)

    def pop(self, attribute_name, default=None):
        if hasattr(self, attribute_name):
            value = getattr(self, attribute_name)
            delattr(self, attribute_name)
            return value
        else:
            return default

    def __str__(self):
        return json.dumps(asdict(self), indent=4)


@dataclass
class DataConfig_v3(BaseConfig_v3):
    data_dir: List[Optional[str]] = field(default_factory=list)
    degradation_params: Dict[str, Any] = field(default_factory=dict)
    load_text_feat: bool = False
    load_vae_feat: bool = False
    load_dino_feat: bool = False  # 添加DINO特征加载选项
    load_clip_feat: bool = False  # 添加CLIP特征加载选项
    type: str = "EfficientTarDataset"
    hq_only: bool = False
    valid_num: int = 0
    data: Any = None
    extra: Any = None


@dataclass
class ModelConfig_v3(BaseConfig_v3):
    model: str = "SanaMS_600M_P1_D28"
    use_extra_flash_attn: bool = False
    extra_flash_attn_layers: int = 0
    image_size: int = 512
    mixed_precision: str = "fp16"  # ['fp16', 'fp32', 'bf16']
    fp32_attention: bool = True
    load_from: Optional[str] = None
    resume_from: Optional[Dict[str, Any]] = field(
        default_factory=lambda: {
            "checkpoint": None,
            "load_ema": False,
            "resume_lr_scheduler": True,
            "resume_optimizer": True,
        }
    )
    aspect_ratio_type: str = "ASPECT_RATIO_1024"
    multi_scale: bool = True
    pe_interpolation: float = 1.0
    micro_condition: bool = False
    attn_type: str = "linear"
    autocast_linear_attn: bool = False
    ffn_type: str = "glumbconv"
    mlp_acts: List[Optional[str]] = field(default_factory=lambda: ["silu", "silu", None])
    mlp_ratio: float = 2.5
    use_pe: bool = False
    qk_norm: bool = False
    class_dropout_prob: float = 0.0
    linear_head_dim: int = 32
    cross_norm: bool = False
    cfg_scale: int = 4
    guidance_type: str = "classifier-free"
    pag_applied_layers: List[int] = field(default_factory=lambda: [14])
    trainable_patterns: List[str] = field(default_factory=lambda: [])
    frozen_patterns: List[str] = field(default_factory=lambda: [])
    extra: Any = None
    low_res_channels: int = 16


@dataclass
class AEConfig_v3(BaseConfig_v3):
    vae_type: str = "dc-ae"
    vae_pretrained: str = "mit-han-lab/dc-ae-f32c32-sana-1.0"
    weight_dtype: str = "bfloat16"
    scaling_factor: float = 0.3611  # Diffusers VAE的缩放因子
    shift_factor: float = 0.1159  # 偏移因子，如果有的话
    vae_latent_dim: int = 16
    vae_downsample_rate: int = 8
    sample_posterior: bool = True
    use_diffusers_vae: bool = True  # 标志，表示使用Diffusers VAE
    extra: Any = None


@dataclass
class TextEncoderConfig_v3(BaseConfig_v3):
    text_encoder_name: str = "gemma-2-2b-it"
    caption_channels: int = 2304
    y_norm: bool = True
    y_norm_scale_factor: float = 1.0
    model_max_length: int = 300
    chi_prompt: List[Optional[str]] = field(default_factory=lambda: [])
    extra: Any = None


@dataclass
class DinoConfig_v3(BaseConfig_v3):
    model_name: str = "facebook/dinov2-base"
    model_max_length: int = 257
    feature_dim: int = 768  # base: 768, large: 1024, giant: 1536
    y_norm: bool = True
    y_norm_scale_factor: float = 0.1
    extra: Any = None
    
@dataclass
class ClipConfig_v3(BaseConfig_v3):
    model_name: str = "openai/clip-vit-large-patch14"
    model_max_length: int = 257
    feature_dim: int = 768  # base: 768, large: 1024, giant: 1536
    y_norm: bool = True
    y_norm_scale_factor: float = 1.0
    extra: Any = None


@dataclass
class SchedulerConfig_v3(BaseConfig_v3):
    train_sampling_steps: int = 1000
    predict_v: bool = True
    noise_schedule: str = "linear_flow"
    pred_sigma: bool = False
    learn_sigma: bool = True
    vis_sampler: str = "flow_dpm-solver"
    flow_shift: float = 1.0
    # logit-normal timestep
    weighting_scheme: Optional[str] = "logit_normal"
    logit_mean: float = 0.0
    logit_std: float = 1.0
    extra: Any = None


@dataclass
class TrainingConfig_v3(BaseConfig_v3):
    num_workers: int = 4
    seed: int = 43
    train_batch_size: int = 32
    num_epochs: int = 100
    gradient_accumulation_steps: int = 1
    grad_checkpointing: bool = False
    gradient_clip: float = 1.0
    gc_step: int = 1
    optimizer: Dict[str, Any] = field(
        default_factory=lambda: {"eps": 1.0e-10, "lr": 0.0001, "type": "AdamW", "weight_decay": 0.03}
    )
    lr_schedule: str = "constant"
    lr_schedule_args: Dict[str, int] = field(default_factory=lambda: {"num_warmup_steps": 500})
    auto_lr: Dict[str, str] = field(default_factory=lambda: {"rule": "sqrt"})
    ema_rate: float = 0.9999
    eval_batch_size: int = 16
    use_fsdp: bool = False
    use_flash_attn: bool = False
    eval_sampling_steps: int = 250
    lora_rank: int = 4
    log_interval: int = 50
    mask_type: str = "null"
    mask_loss_coef: float = 0.0
    load_mask_index: bool = False
    snr_loss: bool = False
    real_prompt_ratio: float = 1.0
    training_hours: float = 10000.0
    save_image_epochs: int = 1
    save_model_epochs: int = 1
    save_model_steps: int = 1000000
    visualize: bool = False
    null_embed_root: str = "output/pretrained_models/"
    # valid_prompt_embed_root: str = "output/tmp_embed/"
    # validation_prompts: List[str] = field(
    #     default_factory=lambda: [
    #         "dog",
    #         "portrait photo of a girl, photograph, highly detailed face, depth of field",
    #         "Self-portrait oil painting, a beautiful cyborg with golden hair, 8k",
    #         "Astronaut in a jungle, cold color palette, muted colors, detailed, 8k",
    #         "A photo of beautiful mountain with realistic sunset and blue lake, highly detailed, masterpiece",
    #     ]
    # )
    local_save_vis: bool = False
    deterministic_validation: bool = True
    online_metric: bool = False
    eval_metric_step: int = 5000
    online_metric_dir: str = "metric_helper"
    work_dir: str = "/cache/exps/"
    skip_step: int = 0
    loss_type: str = "huber"
    huber_c: float = 0.001
    num_ddim_timesteps: int = 50
    w_max: float = 15.0
    w_min: float = 3.0
    ema_decay: float = 0.95
    debug_nan: bool = False
    extra: Any = None


@dataclass
class ControlNetConfig_v3(BaseConfig_v3):
    control_signal_type: str = "scribble"
    validation_scribble_maps: List[str] = field(
        default_factory=lambda: [
            "output/tmp_embed/controlnet/dog_scribble_thickness_3.jpg",
            "output/tmp_embed/controlnet/girl_scribble_thickness_3.jpg",
            "output/tmp_embed/controlnet/cyborg_scribble_thickness_3.jpg",
            "output/tmp_embed/controlnet/Astronaut_scribble_thickness_3.jpg",
            "output/tmp_embed/controlnet/mountain_scribble_thickness_3.jpg",
        ]
    )


@dataclass
class SanaConfig_v3(BaseConfig_v3):
    data: DataConfig_v3
    model: ModelConfig_v3
    vae: AEConfig_v3
    # text_encoder: TextEncoderConfig_v3
    dino: DinoConfig_v3  # 添加DINO配置
    # clip: ClipConfig_v3  # 添加CLIP配置
    scheduler: SchedulerConfig_v3
    train: TrainingConfig_v3
    controlnet: Optional[ControlNetConfig_v3] = None
    work_dir: str = "output/"
    resume_from: Optional[str] = None
    load_from: Optional[str] = None
    debug: bool = False
    caching: bool = False
    report_to: str = "wandb"
    tracker_project_name: str = "t2i-evit-baseline"
    name: str = "baseline"
    loss_report_name: str = "loss"


def model_init_config_v3(config: SanaConfig_v3, latent_size: int = 32):

    pred_sigma = getattr(config.scheduler, "pred_sigma", True)
    learn_sigma = getattr(config.scheduler, "learn_sigma", True) and pred_sigma
    
    # 根据配置选择使用text_encoder还是dino的参数
    if hasattr(config, 'dino') and config.dino is not None:
        caption_channels = config.dino.feature_dim
        y_norm = config.dino.y_norm
        model_max_length = config.dino.model_max_length
        y_norm_scale_factor = config.dino.y_norm_scale_factor
    elif hasattr(config, 'clip') and config.clip is not None:
        caption_channels = config.clip.feature_dim
        y_norm = config.clip.y_norm
        model_max_length = config.clip.model_max_length
        y_norm_scale_factor = config.clip.y_norm_scale_factor
    else:
        caption_channels = config.text_encoder.caption_channels
        y_norm = config.text_encoder.y_norm
        model_max_length = config.text_encoder.model_max_length
        y_norm_scale_factor = config.text_encoder.y_norm_scale_factor
    
    return {
        "input_size": latent_size,
        "pe_interpolation": config.model.pe_interpolation,
        "config": config,
        "model_max_length": model_max_length,
        "qk_norm": config.model.qk_norm,
        "micro_condition": config.model.micro_condition,
        "caption_channels": caption_channels,
        "y_norm": y_norm,
        "attn_type": config.model.attn_type,
        "ffn_type": config.model.ffn_type,
        "mlp_ratio": config.model.mlp_ratio,
        "mlp_acts": list(config.model.mlp_acts),
        "in_channels": config.vae.vae_latent_dim,
        "y_norm_scale_factor": y_norm_scale_factor,
        "use_pe": config.model.use_pe,
        "linear_head_dim": config.model.linear_head_dim,
        "pred_sigma": pred_sigma,
        "learn_sigma": learn_sigma,
        "cross_norm": config.model.cross_norm,
        "low_res_channels": config.vae.vae_latent_dim,
        "use_extra_flash_attn": config.model.use_extra_flash_attn,
        "extra_flash_attn_layers": config.model.extra_flash_attn_layers,
    }
