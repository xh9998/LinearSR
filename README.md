<div align="center">

<h1>🚀 LinearSR: Unlocking Linear Attention for Stable and Efficient Image Super-Resolution</h1>
<h3>ICLR 2026</h3>

[![arXiv](https://img.shields.io/badge/arXiv-2510.08771-b31b1b.svg)](https://arxiv.org/abs/2510.08771)
[![Github](https://img.shields.io/badge/Github-LinearSR-blue)](https://github.com/xh9998/LinearSR.git)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/huihui9998/LinearSR/tree/main)

<strong>This repository provides official inference code and the official LinearSR model.</strong>

<p align="center">
  <img src="./assets/linearsr_figure1_teaser.png" width="92%">
  <br>
  <em>LinearSR restores fine details while keeping linear-time and linear-FLOPs scaling, unlike quadratic vanilla attention.</em>
</p>

</div>



---

## 📰 News
- **[2026.03]** Official inference code and official model release.

## 🎬 Overview


<p align="center">
  <img src="./assets/linearsr_figure2_framework.png" width="92%">
  <br>
  <em>Integrated LinearSR framework: TAG-guided SNR-MoE on a linear-attention backbone, stabilized by ESGF at the knee point.</em>
</p>

## 🛠️ Environment Setup
Use the provided environment file:

```bash
conda env create -f environment.yml
conda activate linearsr
```

## 📦 Downloads
| Component | Required for | Link |
|---|---|---|
| LinearSR official model checkpoints | `CKPT1..CKPT4` or `--model-1..--model-4` | [Download](https://huggingface.co/huihui9998/LinearSR/tree/main) |
| Text Encoder (`google/gemma-2-2b-it`) | `TEXT_ENCODER_NAME=gemma-2-2b-it`, `TEXT_ENCODER_PATH` | [Download](https://huggingface.co/google/gemma-2-2b-it) |
| VAE (`mit-han-lab/dc-ae-f32c32-sana-1.0`) | `VAE_PRETRAINED` | [Download](https://huggingface.co/mit-han-lab/dc-ae-f32c32-sana-1.0) |
| RAM weights (`ram_swin_large_14m.pth`) | `RAM_WEIGHTS` (only when TAG enabled) | [Download](https://huggingface.co/xinyu1205/recognize_anything_model) |
| DAPE weights (`DAPE.pth`) | `RAM_COND` (only when TAG enabled) | [Download](https://huggingface.co/CSWRY/SeeSR) |

<!-- DAPE reference:
- [SeeSR GitHub](https://github.com/cswry/SeeSR)
- [SeeSR Weights (Google Drive)](https://drive.google.com/drive/folders/1H9x7M72-d-Vdvu9EPs6kWx4s6r5K8fQ4) -->

## ☕ Quick Inference
Use the path-clean template script:

```bash
CKPT1=/path/to/expert_1.pth \
CKPT2=/path/to/expert_2.pth \
CKPT3=/path/to/expert_3.pth \
CKPT4=/path/to/expert_4.pth \
TEXT_ENCODER_NAME=gemma-2-2b-it \
TEXT_ENCODER_PATH=/path/to/google--gemma-2-2b-it \
VAE_PRETRAINED=/path/to/dc-ae-f32c32-sana-1.0 \
RAM_WEIGHTS=/path/to/ram_swin_large_14m.pth \
RAM_COND=/path/to/DAPE.pth \
INPUT_DIR=/path/to/lr_images \
OUTPUT_DIR=/path/to/output \
LOCAL_FILES_ONLY=true \
bash run_inference_local_test_template.sh
```


## ❤️ Acknowledgement
Our work builds upon strong open-source foundations in generative modeling and super-resolution.  
We especially thank the authors of [Sana](https://github.com/NVlabs/Sana), a foundational open-source text-to-image model, and [SeeSR](https://github.com/cswry/SeeSR), an influential open-source work for image super-resolution.

## 📑 Citation
```bibtex
@article{li2025linearsr,
  title={LinearSR: Unlocking Linear Attention for Stable and Efficient Image Super-Resolution},
  author={Li, Xiaohui and Zhuang, Shaobin and Cao, Shuo and Yang, Yang and Pu, Yuandong and Qin, Qi and Luo, Siqi and Fu, Bin and Liu, Yihao},
  journal={arXiv preprint arXiv:2510.08771},
  year={2025}
}
```
