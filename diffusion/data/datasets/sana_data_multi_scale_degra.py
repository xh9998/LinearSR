# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

# This file is modified from https://github.com/PixArt-alpha/PixArt-sigma
import os
import random
import sys

import torch
from torchvision import transforms as T
import webdataset as wds
from torchvision.transforms.functional import InterpolationMode
from torch.utils.data import Dataset

from diffusion.data.builder import DATASETS
from diffusion.data.datasets.utils import *



from diffusion.data.datasets.real_esrgan_degradation import RealESRGANDegradation


def get_closest_ratio(height: float, width: float, ratios: dict):
    aspect_ratio = height / width
    closest_ratio = min(ratios.keys(), key=lambda ratio: abs(float(ratio) - aspect_ratio))
    return ratios[closest_ratio], float(closest_ratio)


@DATASETS.register_module()
class EfficientTarDataset(Dataset):
    def __init__(self, data_dir, aspect_ratio_type="ASPECT_RATIO_1024", degradation_params=None, **kwargs):
        self.data_dir = data_dir if isinstance(data_dir, str) else data_dir[0]
        self.aspect_ratio = eval(aspect_ratio_type)
        self.max_length = 300
        
        # 扫描目录获取所有tar文件
        tar_files = []
        for root, _, files in os.walk(self.data_dir):
            for file in files:
                if file.endswith('.tar'):
                    tar_files.append(os.path.join(root, file))
        
        if not tar_files:
            raise ValueError(f"在目录 {self.data_dir} 中没有找到tar文件")
            
        print(f"找到 {len(tar_files)} 个tar文件")
        
        # 创建WebDataset pipeline
        self.pipeline = wds.DataPipeline(
            wds.SimpleShardList(tar_files),         # 使用实际的tar文件列表
            wds.split_by_node,                      # 按节点分片
            wds.split_by_worker,                    # 按worker分片
            wds.tarfile_to_samples(),               # 解析tar文件
            wds.shuffle(1000),                      # 随机打乱
            wds.decode("pil"),                      # 解码图像
            wds.to_tuple("jpg", "txt"),             # 转换为(image, text)元组
            wds.map(self._process_sample)           # 处理样本
        )
        
        # 初始化迭代器
        self.iterator = iter(self.pipeline)
        
        # 初始化退化函数
        if degradation_params is None:
            self.degradation_fn = None 
        else:
            self.degradation_fn = RealESRGANDegradation(degradation_params)
            
        # 图像变换
        self.transform = T.Compose([
            T.Lambda(lambda img: img.convert("RGB")),
            T.ToTensor(),
            T.Normalize([0.5], [0.5]),
        ])

    def _process_sample(self, sample):
        """处理单个样本"""
        img, text = sample
        
        # 获取原始尺寸
        ori_w, ori_h = img.size
        closest_size, closest_ratio = get_closest_ratio(ori_h, ori_w, self.aspect_ratio)
        
        # 调整图像尺寸
        img = T.Resize(closest_size, interpolation=InterpolationMode.BICUBIC)(img)
        
        # 转换为tensor并确保不需要梯度
        with torch.no_grad():
            img_tensor = self.transform(img)
            
            # 应用退化（如果有）
            lr_image = self.degradation_fn(img_tensor) if self.degradation_fn is not None else img_tensor
            
            # 确保所有tensor都不需要梯度
            attention_mask = torch.ones(1, 1, self.max_length, dtype=torch.int16)
            img_hw = torch.tensor([ori_h, ori_w], dtype=torch.float32)
            
            return (
                img_tensor.detach(),
                text,
                attention_mask,
                {
                    "img_hw": img_hw,
                    "aspect_ratio": closest_ratio,
                },
                lr_image.detach()
            )

    def __getitem__(self, idx):
        try:
            return next(self.iterator)
        except StopIteration:
            # 重新初始化迭代器
            self.iterator = iter(self.pipeline)
            return next(self.iterator)

    def __len__(self):
        return 1000000  # 虚拟长度


if __name__ == "__main__":
    import argparse
    import time
    from torchvision.utils import save_image
    from torch.utils.data import DataLoader

    # 测试参数
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default='datasets/unsplash_ISO300')
    parser.add_argument("--num_samples", type=int, default=100, help="测试样本数量")
    parser.add_argument("--dump_dir", type=str, default="results/input/unsplash-val", help="调试输出目录")
    parser.add_argument("--batch_size", type=int, default=10, help="批次大小")
    parser.add_argument("--num_workers", type=int, default=10, help="数据加载线程数")
    args = parser.parse_args()

    # 创建带退化参数的数据集
    degradation_params = {
        # 第一次退化参数
        "resize_prob": [0.2, 0.7, 0.1],
        "resize_range": [0.15, 1.5],
        "gaussian_noise_prob": 0.5,
        "noise_range": [1, 30],
        "poisson_scale_range": [0.05, 3],
        "gray_noise_prob": 0.4,
        "jpeg_range": [30, 95],
        
        # 第二次退化参数
        "second_blur_prob": 0.8,
        "resize_prob2": [0.3, 0.4, 0.3],
        "resize_range2": [0.3, 1.2],
        "gaussian_noise_prob2": 0.5,
        "noise_range2": [1, 25],
        "poisson_scale_range2": [0.05, 2.5],
        "gray_noise_prob2": 0.4,
        "jpeg_range2": [30, 95],
        
        # 核生成参数
        "kernel_list": ['iso', 'aniso', 'generalized_iso', 'generalized_aniso', 'plateau_iso', 'plateau_aniso'],
        "kernel_prob": [0.45, 0.25, 0.12, 0.03, 0.12, 0.03],
        "blur_sigma": [0.2, 3],
        "betag_range": [0.5, 4],
        "betap_range": [1, 2],
        "sinc_prob": 0.1,
        
        "kernel_list2": ['iso', 'aniso', 'generalized_iso', 'generalized_aniso', 'plateau_iso', 'plateau_aniso'],
        "kernel_prob2": [0.45, 0.25, 0.12, 0.03, 0.12, 0.03],
        "blur_sigma2": [0.2, 1.5],
        "betag_range2": [0.5, 4],
        "betap_range2": [1, 2],
        "sinc_prob2": 0.1,
        
        "final_sinc_prob": 0.8,
        "scale": 4
    }

    # 创建数据集和数据加载器
    dataset = EfficientTarDataset(
        data_dir=args.data_dir,
        aspect_ratio_type="ASPECT_RATIO_1024",
        degradation_params=degradation_params
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # 确保输出目录存在
    os.makedirs(args.dump_dir, exist_ok=True)
    os.makedirs(args.dump_dir + "/hrimages", exist_ok=True)
    os.makedirs(args.dump_dir + "/lrimages", exist_ok=True)
    os.makedirs(args.dump_dir + "/meta", exist_ok=True)
    # 测试数据加载
    start_time = time.time()
    processed_samples = 0
    unique_texts = set()  # 用于检查文本多样性
    
    print(f"\n开始测试数据加载...")
    print(f"数据目录: {args.data_dir}")
    print(f"批次大小: {args.batch_size}")
    print(f"工作线程: {args.num_workers}\n")

    try:
        cout = 0
        for batch_idx, batch in enumerate(dataloader):
            if processed_samples >= args.num_samples:
                break
                
            # 解包批次数据
            hr_images, texts, attention_masks, metadata, lr_images = batch
            
            

            for i in range(hr_images.size(0)):  
                save_image(
                    (hr_images[i] + 1) / 2,
                    f"{args.dump_dir}/hrimages/sample_{cout}.png"
                )
                save_image(
                    (lr_images[i] + 1) / 2,
                    f"{args.dump_dir}/lrimages/sample_{cout}.png"
                )
                
                # 保存元数据
                with open(f"{args.dump_dir}/meta/text.txt", "a") as f:
                    f.write(f"Text: {texts[i]}\n")
                cout += 1
            # 收集统计信息
            unique_texts.update(texts)
            processed_samples += len(hr_images)
            
            # 打印进度
            if batch_idx % 5 == 0:
                elapsed = time.time() - start_time
                samples_per_sec = processed_samples / elapsed
                print(f"批次 {batch_idx}: 已处理 {processed_samples} 样本 "
                      f"({samples_per_sec:.2f} 样本/秒)")
    
    except Exception as e:
        print(f"\n❌ 测试过程中出现错误: {str(e)}")
        raise e
    
    # 打印测试报告
    total_time = time.time() - start_time
    print("\n=== 测试报告 ===")
    print(f"总样本数: {processed_samples}")
    print(f"总耗时: {total_time:.2f} 秒")
    print(f"平均速度: {processed_samples/total_time:.2f} 样本/秒")
    print(f"不同文本数: {len(unique_texts)}")
    print(f"保存的样本在: {args.dump_dir}")
    print("\n✅ 测试完成")
