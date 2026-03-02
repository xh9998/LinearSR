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

import os
import random
import sys
import itertools
import bisect
from typing import List, Dict, Tuple, Union, Optional
import glob

import torch
from torchvision import transforms as T
from torch.utils.data import Dataset
from PIL import Image
from loguru import logger

# 动态添加项目根目录到sys.path, 解决模块找不到的问题
# Add project root to Python path to resolve module not found error
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)
    logger.info(f"Added project root to sys.path: {project_root}")

from diffusion.data.builder import DATASETS

# --- Helper Functions for File Pairing ---

def find_matching_lr_file(hr_path: str, lr_dir: str) -> Optional[str]:
    """
    根据HR图像路径，在LR目录中查找匹配的LR图像。
    支持以下匹配模式：
    1. 完全同名（优先级最高）。
    2. HR带_HR/_x4后缀，LR带_LR/_x1或类似的后缀(如_LR4)。
    """
    hr_filename = os.path.basename(hr_path)
    hr_name_part, hr_ext = os.path.splitext(hr_filename)

    # 模式1: 完全同名（优先级最高）
    potential_lr_path = os.path.join(lr_dir, hr_filename)
    if os.path.exists(potential_lr_path):
        logger.debug(f"找到完全同名的LR文件: {potential_lr_path}")
        return potential_lr_path

    # 模式2: 后缀匹配
    base_name = hr_name_part
    hr_suffix_found = False
    for hr_suffix in ['_HR', '_x4']:
        if hr_name_part.endswith(hr_suffix):
            base_name = hr_name_part[:-len(hr_suffix)]
            hr_suffix_found = True
            break
    
    # 如果HR文件名中没有特定后缀，我们仍然使用整个文件名（不含扩展名）作为base_name
    if not hr_suffix_found:
        base_name = hr_name_part

    # 构造一个灵活的搜索模式，例如 "Canon_001_LR*.png"
    # 这可以匹配 _LR.png, _LR4.png, _x1.png 等
    search_pattern = os.path.join(lr_dir, f"{base_name}_LR*{hr_ext}")
    matches = glob.glob(search_pattern)

    # 也查找 _x1 或类似格式
    if not matches:
        search_pattern_x = os.path.join(lr_dir, f"{base_name}_x*{hr_ext}")
        matches = glob.glob(search_pattern_x)
    
    if matches:
        # 如果有多个匹配项，我们默认返回第一个
        if len(matches) > 1:
            logger.warning(f"为HR图像 '{hr_filename}' 找到多个可能的LR匹配: {matches}。将使用第一个: '{matches[0]}'")
        return matches[0]

    return None

class PairedFolderDataset:
    """
    用于处理成对HR/LR图像文件夹的数据集包装器。
    """
    def __init__(self, hr_dir: str, lr_dir: str, name: str = "paired_folder_dataset"):
        self.hr_dir = hr_dir
        self.lr_dir = lr_dir
        self.name = name
        
        self.samples = []
        self._find_pairs()
        
        logger.info(f"[{self.name}] 在 '{hr_dir}' 和 '{lr_dir}' 中找到 {len(self.samples)} 个图像对")

    def _find_pairs(self):
        """
        扫描HR目录并与LR目录中的文件进行配对。
        """
        # 支持多种常见图像格式
        image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp"]
        hr_files = []
        for ext in image_extensions:
            hr_files.extend(glob.glob(os.path.join(self.hr_dir, ext)))

        if not hr_files:
            logger.warning(f"在目录 {self.hr_dir} 中没有找到支持的图像文件")
            return

        for hr_path in hr_files:
            lr_path = find_matching_lr_file(hr_path, self.lr_dir)
            if lr_path:
                self.samples.append({"hr": hr_path, "lr": lr_path})
            else:
                logger.warning(f"无法为HR图像找到匹配的LR图像: {hr_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Image.Image, Image.Image]:
        if not self.samples:
            raise IndexError(f"数据集 {self.name} 中没有有效样本")
        
        sample_info = self.samples[idx]
        
        try:
            hr_img = Image.open(sample_info['hr']).convert('RGB')
            lr_img = Image.open(sample_info['lr']).convert('RGB')
            return hr_img, lr_img
        except Exception as e:
            logger.error(f"加载图像对失败: HR='{sample_info['hr']}', LR='{sample_info['lr']}'. 错误: {e}")
            # 失败时，随机尝试另一个样本以避免训练中断
            return self[random.randint(0, len(self) - 1)]


@DATASETS.register_module()
class PairedHRLRDataset(Dataset):
    """
    混合多个成对HR/LR数据集的数据加载器。
    """
    def __init__(self,
                 datasets_config: List[Dict[str, str]],
                 sampling_weights: Optional[List[float]] = None,
                 max_total_len: Optional[int] = None,
                 hr_size: Tuple[int, int] = (1024, 1024),
                 lr_size: Tuple[int, int] = (256, 256),
                 **kwargs):
        
        self.hr_size = hr_size
        self.lr_size = lr_size
        self.max_length = 300 # for attention_mask, can be configured if needed

        self.datasets = []
        for i, config in enumerate(datasets_config):
            hr_dir = config.get("hr_dir")
            lr_dir = config.get("lr_dir")
            name = config.get("name", f"paired_dataset_{i+1}")
            
            if hr_dir and lr_dir:
                wrapper = PairedFolderDataset(hr_dir, lr_dir, name)
                if len(wrapper) > 0:
                    self.datasets.append(wrapper)
                else:
                    logger.warning(f"跳过空的数据集: {name}")

        if not self.datasets:
            raise ValueError("至少需要提供一个有效的数据集配置")

        self.dataset_lengths = [len(d) for d in self.datasets]
        self.cumulative_lengths = list(itertools.accumulate(self.dataset_lengths))
        
        self._generate_final_indices(sampling_weights)
        
        if max_total_len is not None and max_total_len > 0:
            if max_total_len < len(self.final_indices):
                logger.info(f"将数据集总大小从 {len(self.final_indices)} 限制为 {max_total_len}.")
                self.final_indices = self.final_indices[:max_total_len]
            else:
                logger.warning(f"max_total_len ({max_total_len}) 大于或等于样本总数 ({len(self.final_indices)}). 不进行限制。")

        logger.info(f"混合数据集初始化完成，包含 {len(self.datasets)} 个数据集。")
        logger.info(f"总样本数 (含加权采样): {len(self)}")
        
        self.hr_transform = T.Compose([
            T.Resize(self.hr_size, interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize([0.5], [0.5]),
        ])
        self.lr_transform = T.Compose([
            T.Resize(self.lr_size, interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize([0.5], [0.5]),
        ])

    def _generate_final_indices(self, sampling_weights: Optional[List[float]]):
        if sampling_weights is None or not self.datasets:
            self.final_indices = list(range(self.cumulative_lengths[-1] if self.cumulative_lengths else 0))
            random.shuffle(self.final_indices)
            logger.info(f"混合数据集初始化（简单拼接模式，已随机打乱），总计 {len(self.final_indices)} 个样本")
            return

        if len(self.datasets) != len(sampling_weights):
            raise ValueError(f"数据集数量({len(self.datasets)})和权重数量({len(sampling_weights)})必须一致")

        logger.info("--- PairedHRLRDataset 初始化 (加权采样模式) ---")
        
        base_indices = list(range(self.cumulative_lengths[-1]))
        logger.info(f"基础遍历: 包含 {len(base_indices)} 个独立样本。")

        total_weight = sum(sampling_weights)
        normalized_weights = [w / total_weight for w in sampling_weights]

        main_dataset_idx = normalized_weights.index(max(normalized_weights))
        main_dataset_len = self.dataset_lengths[main_dataset_idx]
        main_dataset_weight = normalized_weights[main_dataset_idx]
        epoch_len = int(main_dataset_len / main_dataset_weight) if main_dataset_weight > 0 else 0
        logger.info(f"目标 Epoch 长度 (基于 '{self.datasets[main_dataset_idx].name}'): {epoch_len}")

        target_samples = [int(epoch_len * w) for w in normalized_weights]
        
        extra_indices = []
        for i, d in enumerate(self.datasets):
            num_actual = self.dataset_lengths[i]
            num_target = target_samples[i]
            num_extra = max(0, num_target - num_actual)
            
            logger.info(f"  - 数据集 '{d.name}': 实际 {num_actual}, 目标 {num_target}. 需额外采样: {num_extra}")

            if num_extra > 0:
                global_offset = self.cumulative_lengths[i-1] if i > 0 else 0
                extra_local_indices = random.choices(range(num_actual), k=num_extra)
                extra_indices.extend([idx + global_offset for idx in extra_local_indices])
        
        self.final_indices = base_indices + extra_indices
        random.shuffle(self.final_indices)
        logger.info(f"加权过采样: 添加 {len(extra_indices)} 个额外样本。")
        logger.info(f"最终索引列表总长度: {len(self.final_indices)}")
        logger.info("----------------------------------------------------------")

    def __getitem__(self, idx):
        global_idx = self.final_indices[idx]
        dataset_idx = bisect.bisect_right(self.cumulative_lengths, global_idx)
        item_idx = global_idx - (self.cumulative_lengths[dataset_idx-1] if dataset_idx > 0 else 0)
        selected_dataset = self.datasets[dataset_idx]
        
        hr_img, lr_img = selected_dataset[item_idx]
        
        with torch.no_grad():
            hr_tensor = self.hr_transform(hr_img).detach()
            lr_tensor = self.lr_transform(lr_img).detach()

            attention_mask = torch.ones(1, 1, self.max_length, dtype=torch.int16)
            
            # 模拟原始数据集的返回格式
            return (
                hr_tensor,
                "",  # text is empty for this dataset
                attention_mask,
                {
                    "dataset_name": selected_dataset.name
                },
                lr_tensor
            )

    def __len__(self):
        return len(self.final_indices)


if __name__ == "__main__":
    import time
    from torchvision.utils import save_image
    from torch.utils.data import DataLoader

    # --- 在这里直接修改测试参数 ---
    
    # 最多可以配置三个数据集
    # 示例: DS1_HR_DIR = "/path/to/your/dataset1/hr"
    # 如果某个数据集不使用，请将其路径设置为 None
    DS1_HR_DIR = "datasets/DF2K-val/gt"  # 数据集1的HR图像目录
    DS1_LR_DIR = "datasets/DF2K-val/lr"  # 数据集1的LR图像目录
    
    DS2_HR_DIR = "datasets/DRealSR/test_HR_crop"  # 数据集2的HR图像目录
    DS2_LR_DIR = "datasets/DRealSR/test_LR_crop"  # 数据集2的LR图像目录

    DS3_HR_DIR = "datasets/RealSR/hr_crop"  # 数据集3的HR图像目录
    DS3_LR_DIR = "datasets/RealSR/lr_crop"  # 数据集3的LR图像目录

    # 其他参数
    # 采样权重, 列表长度需要与上面启用的数据集数量一致。
    # 例如，如果只用了DS1和DS2，可以是 [0.6, 0.4]。如果只用一个，可以是 [1.0] 或 None。
    SAMPLING_WEIGHTS = None
    NUM_SAMPLES = 100         # 要测试并保存的样本数量
    DUMP_DIR = "./results/paired_hr_lr_test" # 调试图像和元数据的输出目录
    BATCH_SIZE = 4            # 批次大小
    NUM_WORKERS = 4           # 数据加载线程数
    
    # --- 参数配置结束 ---

    # 构建数据集配置列表
    datasets_config = []
    if DS1_HR_DIR and DS1_LR_DIR:
        datasets_config.append({"hr_dir": DS1_HR_DIR, "lr_dir": DS1_LR_DIR, "name": "dataset1"})
    if DS2_HR_DIR and DS2_LR_DIR:
        datasets_config.append({"hr_dir": DS2_HR_DIR, "lr_dir": DS2_LR_DIR, "name": "dataset2"})
    if DS3_HR_DIR and DS3_LR_DIR:
        datasets_config.append({"hr_dir": DS3_HR_DIR, "lr_dir": DS3_LR_DIR, "name": "dataset3"})
    
    if not datasets_config:
        print("错误：请至少在上面的参数配置中提供一对有效的HR和LR目录。")
        sys.exit(1)

    # 自动调整权重列表，使其与实际使用的数据集数量匹配
    final_sampling_weights = SAMPLING_WEIGHTS
    if final_sampling_weights and len(final_sampling_weights) != len(datasets_config):
        print(f"警告：采样权重数量 ({len(final_sampling_weights)}) 与有效数据集数量 ({len(datasets_config)}) 不匹配。将忽略权重，采用平均采样。")
        final_sampling_weights = None

    dataset = PairedHRLRDataset(
        datasets_config=datasets_config,
        sampling_weights=final_sampling_weights,
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        shuffle=True,
        pin_memory=True
    )

    os.makedirs(os.path.join(DUMP_DIR, "hr_images"), exist_ok=True)
    os.makedirs(os.path.join(DUMP_DIR, "lr_images"), exist_ok=True)
    
    start_time = time.time()
    processed_samples = 0
    dataset_stats = {}

    logger.info(f"开始测试 PairedHRLRDataset...")
    logger.info(f"批次大小: {BATCH_SIZE}, 工作线程: {NUM_WORKERS}")

    try:
        count = 0
        for batch_idx, batch in enumerate(dataloader):
            if count >= NUM_SAMPLES:
                break
                
            hr_images, _, _, metadata, lr_images = batch
            
            for i in range(hr_images.size(0)):
                if count >= NUM_SAMPLES: 
                    break
                
                save_image((hr_images[i] + 1) / 2, os.path.join(DUMP_DIR, "hr_images", f"sample_{count}.png"))
                save_image((lr_images[i] + 1) / 2, os.path.join(DUMP_DIR, "lr_images", f"sample_{count}.png"))
                
                dataset_name = metadata['dataset_name'][i]
                dataset_stats[dataset_name] = dataset_stats.get(dataset_name, 0) + 1
                count += 1
            
            processed_samples = count
            
            if batch_idx % 5 == 0:
                elapsed = time.time() - start_time
                samples_per_sec = processed_samples / elapsed if elapsed > 0 else 0
                logger.info(f"批次 {batch_idx}: 已处理 {processed_samples} 样本 ({samples_per_sec:.2f} 样本/秒)")
    
    except Exception as e:
        logger.error(f"测试过程中出现错误: {e}", exc_info=True)
        raise

    total_time = time.time() - start_time
    logger.info("\n=== 测试报告 ===")
    logger.info(f"总样本数: {processed_samples}")
    logger.info(f"总耗时: {total_time:.2f} 秒")
    if total_time > 0:
        logger.info(f"平均速度: {processed_samples/total_time:.2f} 样本/秒")
    logger.info("数据集分布:")
    for name, num in dataset_stats.items():
        percentage = num / processed_samples * 100 if processed_samples > 0 else 0
        logger.info(f"  - {name}: {num} 样本 ({percentage:.1f}%)")
    logger.info(f"保存的样本在: {DUMP_DIR}")
    logger.info("✅ 测试完成")
