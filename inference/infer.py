#!/usr/bin/env python3
"""
Single-node inference entrypoint for LinearSR (4-expert MoE super-resolution).
"""
from __future__ import annotations

import argparse
import glob
import io
import os
import time
import warnings
from contextlib import redirect_stderr, redirect_stdout
from datetime import timedelta
from pathlib import Path
from typing import List, Sequence

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Silence known third-party warnings before importing pipeline dependencies.
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r"`torch\.library\.impl_abstract` was renamed to `torch\.library\.register_fake`.*",
)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r"On January 1, 2023, MMCV will release v2\.0\.0.*",
)


ram_transforms = transforms.Compose(
    [
        transforms.Resize((384, 384)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


class TagModelManager:
    def __init__(self, ram_weights: str, ram_condition: str, device: torch.device, tags_lang: str = "en"):
        self.ram_weights = ram_weights
        self.ram_condition = ram_condition
        self.device = device
        self.tags_lang = tags_lang
        self.model = None
        self.infer_func = None
        self.is_ready = False

    def load(self):
        try:
            from ram.models.ram_lora import ram
            from ram import inference_ram as inference
        except ImportError as e:
            print(f"[TAG] 未找到 RAM 依赖: {e}. 将使用默认 prompt。")
            return

        if not Path(self.ram_weights).exists():
            print(f"[TAG] 权重不存在: {self.ram_weights}，跳过自动打标。")
            return
        if self.ram_condition and not Path(self.ram_condition).exists():
            print(f"[TAG] 条件权重不存在: {self.ram_condition}，继续尝试仅主权重。")
            self.ram_condition = None

        print(f"[TAG] 加载 RAM 模型: {self.ram_weights}")
        tag_verbose = os.environ.get("LINEARSR_TAG_VERBOSE", "0") == "1"
        if tag_verbose:
            model = ram(
                pretrained=self.ram_weights,
                pretrained_condition=self.ram_condition,
                image_size=384,
                vit="swin_l",
            )
        else:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                model = ram(
                    pretrained=self.ram_weights,
                    pretrained_condition=self.ram_condition,
                    image_size=384,
                    vit="swin_l",
                )
        model.eval().to(self.device)
        for p in model.parameters():
            p.requires_grad = False
        self.model = model
        self.infer_func = inference
        self.is_ready = True
        print("[TAG] RAM 模型加载完成。")

    @torch.inference_mode()
    def tag(self, image: Image.Image) -> str:
        if not self.is_ready:
            return "a high resolution image"
        img_tensor = transforms.ToTensor()(image)
        img_transformed = ram_transforms(img_tensor)
        img_batch = img_transformed.unsqueeze(0).to(self.device)
        result = self.infer_func(img_batch, self.model)
        if self.tags_lang == "en":
            tag_text = result[0]
        else:
            tag_text = str(result)
        del img_batch, img_transformed, img_tensor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return tag_text


def parse_args():
    parser = argparse.ArgumentParser(description="LinearSR MoE4 inference")
    parser.add_argument("--input-dir", "--input_dir", dest="input_dir", required=True, help="输入低分辨率图像目录")
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", required=True, help="输出目录")
    parser.add_argument("--config", "--config_path", dest="config", default="configs/linearsr_moe4.yaml", help="配置文件路径")
    parser.add_argument(
        "--ckpt-dir",
        "--checkpoint_dir",
        dest="ckpt_dir",
        help="包含4个专家权重的目录。若提供则自动按文件名排序取前4个。",
    )
    parser.add_argument("--model-1", "--model_path_1", dest="model1", help="专家1权重路径（最低噪声）")
    parser.add_argument("--model-2", "--model_path_2", dest="model2", help="专家2权重路径")
    parser.add_argument("--model-3", "--model_path_3", dest="model3", help="专家3权重路径")
    parser.add_argument("--model-4", "--model_path_4", dest="model4", help="专家4权重路径（最高噪声）")
    parser.add_argument("--prompt", "--default_prompt", dest="prompt", default="a high resolution image", help="默认提示词")
    parser.add_argument("--noise-level", "--noise_level", dest="noise_level", type=int, default=50, help="噪声级别 (0-350)")
    parser.add_argument("--guidance-scale", "--guidance_scale", dest="guidance_scale", type=float, default=4.5, help="CFG 引导系数")
    parser.add_argument("--pag-guidance-scale", "--pag_guidance_scale", dest="pag_guidance_scale", type=float, default=0.0, help="PAG 引导系数")
    parser.add_argument("--num-steps", "--num_inference_steps", dest="num_steps", type=int, default=20, help="扩散步数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--boundaries", default="0.25,0.5,0.75", help="逗号分隔的 MoE 边界比例")
    parser.add_argument("--time-txt", "--time_txt", dest="time_txt", help="保存推理时间统计到 txt")
    parser.add_argument("--save-prompts", "--save_prompts", dest="save_prompts", help="保存每张图生成的 prompt")
    parser.add_argument("--offload-models", action="store_true", help="将专家驻留 CPU，推理时卸载/加载")
    parser.add_argument("--device", default=None, help="设备，如 cuda:0 或 cpu")
    parser.add_argument("--text-encoder-name", "--text_encoder_name", dest="text_encoder_name", default=None, help="覆盖配置中的 text_encoder_name")
    parser.add_argument("--text-encoder-path", "--text_encoder_path", dest="text_encoder_path", default=None, help="文本编码器本地路径（离线环境推荐）")
    parser.add_argument("--vae-pretrained", "--vae_pretrained", dest="vae_pretrained", default=None, help="VAE 本地路径或模型路径（覆盖配置）")
    parser.add_argument("--local-files-only", "--local_files_only", dest="local_files_only", action="store_true", help="仅从本地加载 HF 模型，不访问网络")
    parser.add_argument("--skip-existing", dest="skip_existing", action="store_true", help="跳过已存在输出文件（默认启用）")
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false", help="即使输出已存在也重新生成")
    parser.set_defaults(skip_existing=True)
    tag_group = parser.add_mutually_exclusive_group()
    tag_group.add_argument("--enable-tag", dest="enable_tag", action="store_true", help="启用 RAM 自动打标")
    tag_group.add_argument("--disable-tag", dest="enable_tag", action="store_false", help="禁用 RAM 自动打标")
    parser.set_defaults(enable_tag=True)
    parser.add_argument("--ram-weights", default="checkpoints/ram_swin_large_14m.pth", help="RAM 主权重路径")
    parser.add_argument("--ram-condition", default="checkpoints/DAPE.pth", help="RAM 条件权重路径")
    parser.add_argument("--tags-lang", "--tags_lang", dest="tags_lang", choices=["en", "en_zh"], default="en", help="Tag 输出语言")
    return parser.parse_args()


def discover_checkpoints(ckpt_dir: Path) -> List[str]:
    patterns = ("*.pth", "*.pt", "*.ckpt")
    files: List[str] = []
    for pat in patterns:
        files.extend(glob.glob(str(ckpt_dir / pat)))
    files = sorted(files)
    if len(files) < 4:
        raise ValueError(f"Expected at least 4 checkpoint files in {ckpt_dir}, found {len(files)}.")
    return files[:4]


def resolve_model_paths(args) -> Sequence[str]:
    explicit = [args.model1, args.model2, args.model3, args.model4]
    if all(explicit):
        return explicit
    if args.ckpt_dir:
        return discover_checkpoints(Path(args.ckpt_dir))
    raise ValueError("Provide either --ckpt-dir with four checkpoints or all of --model-1..--model-4.")


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    total_start_time = time.time()

    model_paths = resolve_model_paths(args)
    boundaries = [float(b.strip()) for b in args.boundaries.split(",") if b.strip()]

    from linearsr import LinearSRPipeline

    pipeline = LinearSRPipeline(
        config_path=args.config,
        device=args.device,
        text_encoder_name=args.text_encoder_name,
        text_encoder_path=args.text_encoder_path,
        vae_pretrained=args.vae_pretrained,
        local_files_only=args.local_files_only,
    )
    model_load_start = time.time()
    pipeline.from_pretrained(*model_paths, offload_models=args.offload_models)
    model_load_time = time.time() - model_load_start

    device = torch.device(args.device) if args.device else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator(device=device).manual_seed(args.seed)

    tag_model_load_start = time.time()
    tagger = None
    if args.enable_tag:
        tagger = TagModelManager(args.ram_weights, args.ram_condition, device=device, tags_lang=args.tags_lang)
        tagger.load()
    tag_model_load_time = time.time() - tag_model_load_start

    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    images = []
    for ext in exts:
        images.extend(input_dir.glob(ext))
        images.extend(input_dir.glob(ext.upper()))
    images = sorted(set(images))
    if not images:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(images)} images. Writing to {output_dir}")

    total_process_time = 0.0
    total_diffusion_time = 0.0
    total_single_step_time = 0.0
    processed_images = 0
    skipped_images = 0
    generated_prompts = []

    for idx, img_path in enumerate(images, 1):
        lr = Image.open(img_path).convert("RGB")
        suffix = img_path.suffix if img_path.suffix else ".png"
        out_path = output_dir / f"{img_path.stem}_4x{suffix}"

        if args.skip_existing and out_path.exists():
            print(f"[{idx}/{len(images)}] skip existing: {out_path.name}")
            skipped_images += 1
            continue

        prompt = args.prompt
        if tagger and tagger.is_ready:
            prompt = tagger.tag(lr)

        start = time.time()
        result, timing = pipeline(
            prompt=prompt,
            num_inference_steps=args.num_steps,
            guidance_scale=args.guidance_scale,
            pag_guidance_scale=args.pag_guidance_scale,
            generator=generator,
            low_res_image=lr,
            noise_level=args.noise_level,
            boundaries=boundaries,
            offload_models=args.offload_models,
            return_timing=True,
        )
        process_time = time.time() - start
        diffusion_time = float(timing.get("diffusion_time", 0.0))
        single_step_time = float(timing.get("single_step_time", 0.0))

        save_image(result, out_path, nrow=1, normalize=True, value_range=(-1, 1))

        total_process_time += process_time
        total_diffusion_time += diffusion_time
        total_single_step_time += single_step_time
        processed_images += 1
        generated_prompts.append(f"{img_path.name}: {prompt}")

        print(
            f"[{idx}/{len(images)}] {img_path.name} -> {out_path.name} "
            f"(total={process_time:.2f}s, diffusion={diffusion_time:.2f}s, steps={timing.get('num_inference_steps', args.num_steps)})"
        )

    total_time = time.time() - total_start_time
    print("\n" + "=" * 50)
    print(f"Done. Output dir: {output_dir}")
    print(f"Total wall time: {total_time:.2f}s ({timedelta(seconds=total_time)})")
    print(f"Tag model load time: {tag_model_load_time:.2f}s ({timedelta(seconds=tag_model_load_time)})")
    print(f"LinearSR model load time: {model_load_time:.2f}s ({timedelta(seconds=model_load_time)})")
    print(f"Processed images: {processed_images}")
    print(f"Skipped images: {skipped_images}")
    print(f"Noise level: {args.noise_level}")
    print(f"Guidance scale: {args.guidance_scale}")
    print(f"PAG guidance scale: {args.pag_guidance_scale}")
    print(f"Num steps: {args.num_steps}")
    print(f"Boundaries: {args.boundaries}")
    if processed_images > 0:
        print(f"Pure inference time: {total_process_time:.2f}s ({timedelta(seconds=total_process_time)})")
        print(
            f"Average total time per image: {total_process_time / processed_images:.4f}s "
            f"({timedelta(seconds=total_process_time / processed_images)})"
        )
        print(
            f"Average diffusion time per image: {total_diffusion_time / processed_images:.4f}s "
            f"({timedelta(seconds=total_diffusion_time / processed_images)})"
        )
        print(f"Average single step time: {total_single_step_time / processed_images:.6f}s")
    print("=" * 50)

    if args.time_txt and processed_images > 0:
        time_txt = Path(args.time_txt)
        time_txt.parent.mkdir(parents=True, exist_ok=True)
        with time_txt.open("w", encoding="utf-8") as f:
            f.write(f"method: linearsr_with_tag, dataset: {input_dir.resolve()}\n")
            f.write(f"Total time: {total_process_time:.4f} seconds\n")
            f.write(f"Diffusion time: {total_diffusion_time:.4f} seconds\n")
            f.write(f"Number of images: {processed_images}\n")
            f.write(f"Number of inference steps: {args.num_steps}\n")
            f.write(f"Guidance scale: {args.guidance_scale}\n")
            f.write(f"PAG guidance scale: {args.pag_guidance_scale}\n")
            f.write(f"Noise level: {args.noise_level}\n")
            f.write(f"Boundaries: {args.boundaries}\n")
            f.write(f"Average time per image: {total_process_time / processed_images:.4f} seconds\n")
            f.write(f"Average diffusion time per image: {total_diffusion_time / processed_images:.4f} seconds\n")
            f.write(f"Average single step time (no VAE): {total_single_step_time / processed_images:.4f} seconds\n")
            f.write(f"Tag model load time: {tag_model_load_time:.4f} seconds\n")
            f.write(f"LinearSR model load time: {model_load_time:.4f} seconds\n")
        print(f"Saved timing summary to: {time_txt}")

    if args.save_prompts:
        save_prompts_path = Path(args.save_prompts)
        save_prompts_path.parent.mkdir(parents=True, exist_ok=True)
        with save_prompts_path.open("w", encoding="utf-8") as f:
            f.write("# 自动生成的图像标签\n")
            f.write(f"# 处理时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# 处理图像数量: {processed_images}\n\n")
            for prompt_info in generated_prompts:
                f.write(prompt_info + "\n")
        print(f"Saved prompts to: {save_prompts_path}")


if __name__ == "__main__":
    main()
