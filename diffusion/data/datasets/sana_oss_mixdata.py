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

import sys
import os
import io
import random
import json
import csv
import tarfile
import itertools
import bisect
from typing import List, Dict, Tuple, Union, Optional

import torch
from torchvision import transforms as T
import webdataset as wds
from torchvision.transforms.functional import InterpolationMode
from torch.utils.data import Dataset, Sampler
from PIL import Image
from petrel_client.client import Client

from diffusion.data.builder import DATASETS
from diffusion.data.datasets.utils import *
from diffusion.data.datasets.real_esrgan_degradation import RealESRGANDegradation



# 初始化S3客户端（不开启MC）
client = Client('~/petreloss.conf')


def get_closest_ratio(height: float, width: float, ratios: dict):
    aspect_ratio = height / width
    closest_ratio = min(ratios.keys(), key=lambda ratio: abs(float(ratio) - aspect_ratio))
    return ratios[closest_ratio], float(closest_ratio)


class TarDatasetWrapper:
    """Tar格式数据集包装器"""
    def __init__(self, data_dir: str, name: str = "tar_dataset"):
        self.data_dir = data_dir
        self.name = name
        
        # 扫描目录获取所有tar文件
        tar_files = []
        for root, _, files in os.walk(self.data_dir):
            for file in files:
                if file.endswith('.tar'):
                    tar_files.append(os.path.join(root, file))
        
        if not tar_files:
            raise ValueError(f"在目录 {self.data_dir} 中没有找到tar文件")
            
        print(f"[{self.name}] 找到 {len(tar_files)} 个tar文件")
        
        # 创建WebDataset pipeline
        self.pipeline = wds.DataPipeline(
            wds.SimpleShardList(tar_files),
            wds.split_by_node,
            wds.split_by_worker,
            wds.tarfile_to_samples(),
            wds.shuffle(1000),
            wds.decode("pil"),
            wds.to_tuple("jpg", "txt"),
        )
        
        self.iterator = iter(self.pipeline)
    
    def get_sample(self):
        """获取样本，自动处理迭代器重置"""
        try:
            img, text = next(self.iterator)
            return img, text, "tar"
        except StopIteration:
            # 当迭代器耗尽时，重新创建迭代器
            print(f"[{self.name}] 重新开始遍历tar数据集")
            self.iterator = iter(self.pipeline)
            img, text = next(self.iterator)
            return img, text, "tar"



class S3FolderDatasetWrapper:
    """S3桶上的文件夹格式数据集包装器"""
    def __init__(self, data_dir: str, meta_file: str, dataset_type: str, name: str = "s3_folder_dataset"):
        self.data_dir = data_dir
        self.meta_file = meta_file
        self.dataset_type = dataset_type  # "small" 或 "large"
        self.name = name
        
        # 读取元数据文件
        self.samples = []
        self._load_metadata()
        
        print(f"[{self.name}] 加载了 {len(self.samples)} 个样本，类型: {self.dataset_type}")
    
    def _load_metadata(self):
        """从S3或本地加载元数据文件，支持CSV和TXT格式"""
        try:
            meta_content = ""
            if self.meta_file.startswith('s3://'):
                # 从S3获取元数据文件
                meta_bytes = client.get(self.meta_file)
                meta_content = meta_bytes.decode('utf-8')
            else:
                # 假设为本地文件路径
                with open(self.meta_file, 'r', encoding='utf-8') as f:
                    meta_content = f.read()

            file_ext = os.path.splitext(self.meta_file)[1].lower()
            
            if file_ext == '.csv':
                self._load_csv_metadata_from_content(meta_content)
            else:
                self._load_txt_metadata_from_content(meta_content)
                
        except Exception as e:
            print(f"从 {self.meta_file} 加载元数据文件失败: {e}")
            raise e
    
    def _load_csv_metadata_from_content(self, content: str):
        """从CSV内容加载元数据"""
        lines = content.strip().split('\n')
        reader = csv.reader(lines)
        
        # 读取头部并确定列索引
        header = next(reader)
        header = [col.lower().strip() for col in header]
        
        # 查找必要的列
        filename_idx = None
        text_idx = None
        
        for i, col in enumerate(header):
            if col in ['filename', 'file', 'name', 'path', 'image_path']:
                filename_idx = i
            elif col in ['text', 'caption', 'description', 'desc', 'prompt']:
                text_idx = i
        
        if filename_idx is None:
            raise ValueError(f"CSV文件中没有找到文件名列。头部: {header}")
        
        # 读取数据行
        for line_num, row in enumerate(reader, start=2):
            try:
                if len(row) <= max(filter(None, [filename_idx, text_idx])):
                    continue
                
                filename = row[filename_idx].strip()
                
                # 获取文本描述
                if text_idx is not None and text_idx < len(row):
                    text = row[text_idx].strip()
                else:
                    text = ""  # 如果没有文本列或文本为空，置为空字符串
                
                # 构建S3路径
                img_path = f"{self.data_dir}/{filename}" if not self.data_dir.endswith('/') else f"{self.data_dir}{filename}"

                self.samples.append({
                    'path': img_path,
                    'text': text
                })
           
            except Exception as e:
                print(f"警告: 处理CSV第{line_num}行时出错: {e}")
                continue
    
    def _load_txt_metadata_from_content(self, content: str):
        """从TXT内容加载元数据，支持多种格式"""
        lines = content.strip().split('\n')
        
        for line_num, line in enumerate(lines, start=1):
            line = line.strip()
            if not line:
                continue
            
            try:
                if '(' in line and ')' in line:
                    # 新格式: 0000001.png (636,1236,3)
                    parts = line.split(' (')
                    if len(parts) == 2:
                        filename = parts[0].strip()
                        size_part = parts[1].rstrip(')')
                        size_values = size_part.split(',')
                        
                        if len(size_values) >= 2:
                            width = int(size_values[0])
                            height = int(size_values[1])
                            text = ""  # 新格式没有文本描述
                        else:
                            print(f"警告: 无法解析尺寸信息 (行{line_num}): {line}")
                            continue
                    else:
                        print(f"警告: 格式错误 (行{line_num}): {line}")
                        continue
                
                # 构建S3路径
                img_path = f"{self.data_dir}/{filename}" if not self.data_dir.endswith('/') else f"{self.data_dir}{filename}"

                self.samples.append({
                    'path': img_path,
                    'text': text
                })
           
            except Exception as e:
                print(f"警告: 处理txt第{line_num}行时出错: {e}")
                print(f"问题行内容: {line}")
                continue
    
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """通过索引获取样本，兼容DataLoader"""
        if not self.samples:
            raise ValueError(f"数据集 {self.name} 中没有有效样本")
        
        # DataLoader的sampler应保证idx在范围内，这里做个保护
        sample_info = self.samples[idx % len(self.samples)]
        
        try:
            # 从S3获取图片
            img_bytes = client.get(sample_info['path'])
            img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
            
            # 如果文本为空，使用空字符串
            text = sample_info.get('text', "")
            return img, text, self.dataset_type
        except Exception as e:
            print(f"警告: 从S3加载图片失败 {sample_info['path']}: {e}。将尝试获取一个随机样本。")
            # 失败时，随机尝试另一个样本以避免训练中断
            return self[random.randint(0, len(self) - 1)]


class WeightedConcatSampler(Sampler[int]):
    """
    一个自定义的Sampler，它实现了按权重混合多个数据集，并确保在一个epoch内
    所有数据集的样本都被至少访问一次（如果权重足够高）。
    """
    def __init__(self, dataset: 'S3MixedMultiScaleDataset', sampling_weights: List[float], verbose: bool = True):
        super().__init__(dataset)
        self.dataset = dataset
        self.sampling_weights = sampling_weights
        self.verbose = verbose

        if len(self.dataset.datasets) != len(self.sampling_weights):
            raise ValueError("数据集数量和权重数量必须一致")

        # 归一化权重
        total_weight = sum(self.sampling_weights)
        self.sampling_weights = [w / total_weight for w in self.sampling_weights]

        self.indices = self._generate_indices()
    
    def _generate_indices(self):
        """生成一个epoch的索引列表"""
        
        # 1. 确定epoch的基准长度。我们选择让权重最高的数据集完整遍历一次作为基准。
        # 这样可以确保最重要的那个数据集被充分利用。
        main_dataset_idx = self.sampling_weights.index(max(self.sampling_weights))
        main_dataset_len = self.dataset.dataset_lengths[main_dataset_idx]
        main_dataset_weight = self.sampling_weights[main_dataset_idx]
        
        # 基于基准，计算epoch的总长度
        epoch_len = int(main_dataset_len / main_dataset_weight)

        # 2. 计算每个数据集在本epoch中需要采样的数量
        target_samples = [int(epoch_len * w) for w in self.sampling_weights]

        if self.verbose:
            print("\n--- WeightedConcatSampler 初始化 ---")
            print(f"Epoch 总长度: {epoch_len}")
            for i, d in enumerate(self.dataset.datasets):
                print(f"  - 数据集 '{d.name}':")
                print(f"    - 原始长度: {self.dataset.dataset_lengths[i]}")
                print(f"    - 归一化权重: {self.sampling_weights[i]:.3f}")
                print(f"    - 目标采样数: {target_samples[i]}")
        
        # 3. 为每个数据集生成索引列表（处理过采样和欠采样）
        all_indices = []
        for i, d in enumerate(self.dataset.datasets):
            num_samples = target_samples[i]
            dataset_len = self.dataset.dataset_lengths[i]
            
            # 获取数据集的局部索引范围
            local_indices = list(range(dataset_len))
            
            # 生成满足数量要求的局部索引列表
            if num_samples >= dataset_len: # 过采样
                # 至少完整遍历一遍
                repeats = num_samples // dataset_len
                remainder = num_samples % dataset_len
                sampled_local_indices = (local_indices * repeats) + random.sample(local_indices, remainder)
            else: # 欠采样
                sampled_local_indices = random.sample(local_indices, num_samples)

            # 将局部索引转换为全局索引
            global_offset = self.dataset.cumulative_lengths[i-1] if i > 0 else 0
            global_indices = [idx + global_offset for idx in sampled_local_indices]
            all_indices.extend(global_indices)
            
        # 4. 彻底打乱最终的索引列表
        random.shuffle(all_indices)
        
        if self.verbose:
            print(f"生成总索引数: {len(all_indices)}")
            print("----------------------------------\n")

        return all_indices

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


@DATASETS.register_module()
class S3MixedMultiScaleDataset(Dataset):
    def __init__(self, 
                 tar_data_dir: Optional[str] = None,
                 small_data_dir: Optional[str] = None, 
                 small_meta_file: Optional[str] = None,
                 large_data_dir: Optional[str] = None,
                 large_meta_file: Optional[str] = None,
                 sysdata_dir: Optional[str] = None,
                 sysdata_meta_file: Optional[str] = None,
                 bigdata_dir: Optional[str] = None,
                 bigdata_meta_file: Optional[str] = None,
                 unsplash_data_dir: Optional[str] = None,
                 unsplash_meta_file: Optional[str] = None,
                 sampling_weights: Optional[List[float]] = None,
                 aspect_ratio_type: str = "ASPECT_RATIO_1024",
                 degradation_params: Optional[Dict] = None,
                 **kwargs):
        
        self.aspect_ratio = eval(aspect_ratio_type)
        self.max_length = 300
        
        # 初始化数据集包装器列表
        self.datasets = []
        
        # 添加tar数据集
        if tar_data_dir:
            tar_wrapper = TarDatasetWrapper(tar_data_dir, "s3_tar_dataset")
            self.datasets.append(tar_wrapper)
        
        # 添加小图数据集（需要resize到1024）
        if small_data_dir and small_meta_file:
            small_wrapper = S3FolderDatasetWrapper(small_data_dir, small_meta_file, "small", "s3_small_dataset")
            self.datasets.append(small_wrapper)
        
        # 添加大图数据集（2k随机crop）
        if large_data_dir and large_meta_file:
            large_wrapper = S3FolderDatasetWrapper(large_data_dir, large_meta_file, "large", "s3_large_dataset")
            self.datasets.append(large_wrapper)
        
        # 添加系统数据集（已经是1024x1024，不需要处理）
        if sysdata_dir and sysdata_meta_file:
            sys_wrapper = S3FolderDatasetWrapper(sysdata_dir, sysdata_meta_file, "sys", "s3_sys_dataset")
            self.datasets.append(sys_wrapper)
        
        # 添加大数据集（混合处理：大于1024则crop，小于1024则按短边处理）
        if bigdata_dir and bigdata_meta_file:
            big_wrapper = S3FolderDatasetWrapper(bigdata_dir, bigdata_meta_file, "big", "s3_big_dataset")
            self.datasets.append(big_wrapper)
        
        # 添加Unsplash数据集
        if unsplash_data_dir and unsplash_meta_file:
            unsplash_wrapper = S3FolderDatasetWrapper(unsplash_data_dir, unsplash_meta_file, "unsplash", "s3_unsplash_dataset")
            self.datasets.append(unsplash_wrapper)
        
        if not self.datasets:
            raise ValueError("至少需要提供一个数据集")

        # 将所有数据集"拼接"起来的基础信息
        # 注意：webdataset (tar) 是流式的，没有固定长度，我们给它一个虚拟长度
        # 这里假设每个tar包的平均长度约为10000，这是一个需要根据实际情况调整的估计值
        self.dataset_lengths = [len(d) if not isinstance(d, TarDatasetWrapper) else 10000 for d in self.datasets]
        self.cumulative_lengths = list(itertools.accumulate(self.dataset_lengths))

        # --- 按权重生成最终的索引列表 ---
        self.sampling_weights = sampling_weights  # 保存权重以供reshuffle使用
        self._generate_final_indices(sampling_weights)
        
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

    def regenerate_final_indices(self):
        """
        重新生成和打乱索引列表，应在每个epoch开始时调用。
        """
        # 确保sampling_weights存在
        if not hasattr(self, 'sampling_weights'):
             # 如果没有权重，则执行简单拼接模式下的随机打乱
            if hasattr(self, 'final_indices'):
                random.shuffle(self.final_indices)
            return

        self._generate_final_indices(self.sampling_weights)

    def _generate_final_indices(self, sampling_weights: Optional[List[float]]):
        """
        生成一个epoch的索引列表。
        该方法首先保证每个数据集的每个样本都被包含至少一次，
        然后根据权重进行过采样。
        """
        # 如果没有提供权重，则行为就是一个简单的拼接数据集
        if sampling_weights is None or not self.datasets:
            self.final_indices = list(range(self.cumulative_lengths[-1] if self.cumulative_lengths else 0))
            random.shuffle(self.final_indices) # 在内部直接打乱
            print(f"S3混合数据集初始化完成（简单拼接模式，已随机打乱），总计 {len(self.final_indices)} 个样本")
            # 注意：简单拼接模式下，外部 DataLoader 需要设置 shuffle=True
            return

        if len(self.datasets) != len(sampling_weights):
            raise ValueError("数据集数量和权重数量必须一致")

        print("\n--- S3MixedMultiScaleDataset 初始化 (遍历优先加权模式) ---")

        # 1. 保证基础遍历：包含每个数据集的每个样本一次
        base_indices = []
        for i in range(len(self.datasets)):
            global_offset = self.cumulative_lengths[i-1] if i > 0 else 0
            # 假设WebDataset的虚拟长度代表了其唯一样本数
            local_len = self.dataset_lengths[i]
            base_indices.extend(range(global_offset, global_offset + local_len))
        
        print(f"基础遍历: 包含 {len(base_indices)} 个独立样本。")

        # 2. 计算加权过采样所需的额外样本
        # 归一化权重
        total_weight = sum(sampling_weights)
        normalized_weights = [w / total_weight for w in sampling_weights]

        # 确定epoch的基准长度 (选择权重最高的数据集作为基准)
        main_dataset_idx = normalized_weights.index(max(normalized_weights))
        main_dataset_len = self.dataset_lengths[main_dataset_idx]
        main_dataset_weight = normalized_weights[main_dataset_idx]
        epoch_len = int(main_dataset_len / main_dataset_weight) if main_dataset_weight > 0 else 0
        print(f"目标 Epoch 长度 (基于最高权重库 '{self.datasets[main_dataset_idx].name}'): {epoch_len}")

        # 计算每个数据集的目标采样数
        target_samples = [int(epoch_len * w) for w in normalized_weights]

        extra_indices = []
        for i, d in enumerate(self.datasets):
            num_actual = self.dataset_lengths[i]
            num_target = target_samples[i]
            num_extra = max(0, num_target - num_actual)
            
            print(f"  - 数据集 '{d.name}': 实际 {num_actual}, 目标 {num_target}. "
                  f"需额外采样: {num_extra}")

            if num_extra > 0:
                global_offset = self.cumulative_lengths[i-1] if i > 0 else 0
                # 从数据集中随机抽取额外的局部索引
                extra_local_indices = random.choices(range(num_actual), k=num_extra)
                # 转换为全局索引并添加
                extra_indices.extend([idx + global_offset for idx in extra_local_indices])
        
        # 3. 合并与随机化
        self.final_indices = base_indices + extra_indices
        random.shuffle(self.final_indices)

        print(f"加权过采样: 添加 {len(extra_indices)} 个额外样本。")
        print(f"最终索引列表总长度: {len(self.final_indices)}")
        print("----------------------------------------------------------\n")

    
    def _process_image_by_type(self, img: Image.Image, dataset_type: str):
        """根据数据集类型处理图像"""
        if dataset_type == "tar":
            # tar数据集：使用原有逻辑
            ori_w, ori_h = img.size
            closest_size, closest_ratio = get_closest_ratio(ori_h, ori_w, self.aspect_ratio)
            img = T.Resize(closest_size, interpolation=InterpolationMode.BICUBIC)(img)
            return img, ori_h, ori_w, closest_ratio
            
        elif dataset_type == "small":
            # 小图数据集：按最小边crop成正方形，然后resize到1024
            ori_w, ori_h = img.size
            
            # 取最小边作为正方形边长
            max_side = min(ori_w, ori_h)
            
            # 中心crop成正方形
            left = (ori_w - max_side) // 2
            top = (ori_h - max_side) // 2
            right = left + max_side
            bottom = top + max_side
            
            # 如果超出边界，调整
            left = max(0, left)
            top = max(0, top)
            right = min(ori_w, right)
            bottom = min(ori_h, bottom)
            
            img = img.crop((left, top, right, bottom))
            
            # Resize到1024x1024
            img = T.Resize((1024, 1024), interpolation=InterpolationMode.BICUBIC)(img)
            
            return img, ori_h, ori_w, 1.0  # 正方形比例为1.0
            
        elif dataset_type == "large":
            # 大图数据集：随机crop 1024x1024
            ori_w, ori_h = img.size
            
            # 确保图像足够大
            if ori_w < 1024 or ori_h < 1024:
                # 如果不够大，先resize
                scale = max(1024 / ori_w, 1024 / ori_h)
                new_w = int(ori_w * scale)
                new_h = int(ori_h * scale)
                img = T.Resize((new_h, new_w), interpolation=InterpolationMode.BICUBIC)(img)
                ori_w, ori_h = new_w, new_h
            
            # 随机crop 1024x1024
            max_left = ori_w - 1024
            max_top = ori_h - 1024
            
            left = random.randint(0, max_left) if max_left > 0 else 0
            top = random.randint(0, max_top) if max_top > 0 else 0
            
            img = img.crop((left, top, left + 1024, top + 1024))
            
            return img, ori_h, ori_w, 1.0  # 正方形比例为1.0
        
        elif dataset_type in ["sys", "unsplash"]:
            # 系统数据集和Unsplash数据集：图片已经是1024x1024，不需要任何处理
            ori_w, ori_h = img.size
            return img, ori_h, ori_w, 1.0  # 正方形比例为1.0
        
        elif dataset_type == "big":
            # 大数据集：混合处理策略
            ori_w, ori_h = img.size
            
            if ori_w >= 1024 and ori_h >= 1024:
                # 长宽都大于等于1024：随机crop 1024x1024
                max_left = ori_w - 1024
                max_top = ori_h - 1024
                
                left = random.randint(0, max_left) if max_left > 0 else 0
                top = random.randint(0, max_top) if max_top > 0 else 0
                
                img = img.crop((left, top, left + 1024, top + 1024))
            else:
                # 短边小于1024：按短边切成正方形，然后resize到1024
                min_side = min(ori_w, ori_h)
                
                # 中心crop成正方形
                left = (ori_w - min_side) // 2
                top = (ori_h - min_side) // 2
                right = left + min_side
                bottom = top + min_side
                
                # 如果超出边界，调整
                left = max(0, left)
                top = max(0, top)
                right = min(ori_w, right)
                bottom = min(ori_h, bottom)
                
                img = img.crop((left, top, right, bottom))
                
                # Resize到1024x1024
                img = T.Resize((1024, 1024), interpolation=InterpolationMode.BICUBIC)(img)
            
            return img, ori_h, ori_w, 1.0  # 正方形比例为1.0
        
        else:
            raise ValueError(f"未知的数据集类型: {dataset_type}")
    
    def __getitem__(self, idx):
        # 从预先打乱的索引列表中获取真实的全局索引
        # DataLoader的sampler保证idx在 self.__len__() 范围内
        global_idx = self.final_indices[idx]

        # 根据全局索引找到对应的数据集和局部索引
        dataset_idx = bisect.bisect_right(self.cumulative_lengths, global_idx)
        item_idx = global_idx - self.cumulative_lengths[dataset_idx-1] if dataset_idx > 0 else global_idx
        selected_dataset = self.datasets[dataset_idx]
        
        # 从选中的数据集获取样本
        if isinstance(selected_dataset, TarDatasetWrapper):
            # TarDatasetWrapper仍然使用get_sample，因为它基于webdataset的流式接口
            # 注意：流式数据集的idx会被忽略
            img, text, dataset_type = selected_dataset.get_sample()
        else:
            # S3FolderDatasetWrapper现在使用__getitem__
            img, text, dataset_type = selected_dataset[item_idx]
        
        # 根据数据集类型处理图像
        processed_img, ori_h, ori_w, aspect_ratio = self._process_image_by_type(img, dataset_type)
        
        # 转换为tensor并确保不需要梯度
        with torch.no_grad():
            img_tensor = self.transform(processed_img)
            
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
                    "aspect_ratio": aspect_ratio,
                    "dataset_type": dataset_type,
                    "dataset_name": selected_dataset.name
                },
                lr_image.detach()
            )

    def __len__(self):
        return len(self.final_indices)


if __name__ == "__main__":
    import argparse
    import time
    from torchvision.utils import save_image
    from torch.utils.data import DataLoader

    # 测试参数
    parser = argparse.ArgumentParser()
    parser.add_argument("--tar_data_dir", type=str, default=None, help="Tar dataset directory")
    parser.add_argument("--small_data_dir", type=str, default='datasets/LSDIR/', help="Small image dataset directory")
    parser.add_argument("--small_meta_file", type=str, default='datasets/LSDIR/meta_info_LSDIR.txt', help="Small image dataset metadata (CSV/TXT)")
    parser.add_argument("--large_data_dir", type=str, default='datasets/DF2K/HR', help="Large image dataset directory")
    parser.add_argument("--large_meta_file", type=str, default='datasets/DF2K/DF2K.csv', help="Large image dataset metadata (CSV/TXT)")
    parser.add_argument("--sysdata_dir", type=str, default=None, help="System dataset directory (1024x1024 images)")
    parser.add_argument("--sysdata_meta_file", type=str, default=None, help="System dataset metadata (CSV/TXT)")
    parser.add_argument("--bigdata_dir", type=str, default='datasets/high_resolution_laion/images', help="Big dataset directory")
    parser.add_argument("--bigdata_meta_file", type=str, default='datasets/high_resolution_laion/valid_images.csv', help="Big dataset metadata (CSV/TXT)")
    parser.add_argument("--unsplash_data_dir", type=str, default='datasets/unsplash_images', help="Unsplash dataset directory")
    parser.add_argument("--unsplash_meta_file", type=str, default='scripts/image_dataset_fixed.csv', help="Unsplash dataset metadata file (CSV/TXT)")
    parser.add_argument("--sampling_weights", nargs='+', type=float, default=None, help="采样权重，顺序对应数据集 small, large, big, unsplash")
    parser.add_argument("--num_samples", type=int, default=100, help="测试样本数量")
    parser.add_argument("--dump_dir", type=str, default="results/input/s3-mixed-val-unsplash", help="调试输出目录")
    parser.add_argument("--batch_size", type=int, default=4, help="批次大小")
    parser.add_argument("--num_workers", type=int, default=4, help="数据加载线程数")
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
    

    # # 创建S3混合数据集
    # dataset = S3MixedMultiScaleDataset(
    #     tar_data_dir=None,
    #     small_data_dir=args.small_data_dir,
    #     small_meta_file=args.small_meta_file,
    #     large_data_dir=args.large_data_dir,
    #     large_meta_file=args.large_meta_file,
    #     sysdata_dir=args.sysdata_dir,
    #     sysdata_meta_file=args.sysdata_meta_file,
    #     bigdata_dir=args.bigdata_dir,
    #     bigdata_meta_file=args.bigdata_meta_file,
    #     unsplash_data_dir=args.unsplash_data_dir,
    #     unsplash_meta_file=args.unsplash_meta_file,
    #     sampling_weights=args.sampling_weights,
    #     aspect_ratio_type="ASPECT_RATIO_1024",
    #     degradation_params=degradation_params
    # )
    
    # 创建S3混合数据集
    dataset = S3MixedMultiScaleDataset(
        tar_data_dir=None,
        small_data_dir=None,
        small_meta_file=None,
        large_data_dir=None,
        large_meta_file=None,
        sysdata_dir=None,
        sysdata_meta_file=None,
        bigdata_dir=None,
        bigdata_meta_file=None,
        unsplash_data_dir=args.unsplash_data_dir,
        unsplash_meta_file=args.unsplash_meta_file,
        sampling_weights=None,
        aspect_ratio_type="ASPECT_RATIO_1024",
        degradation_params=degradation_params
    )
    

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True, # 数据集内部已shuffle，这里再次shuffle可以增加每个epoch的随机性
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
    dataset_stats = {}  # 统计各数据集的样本数
    
    print(f"\n开始测试S3混合数据集...")
    print(f"批次大小: {args.batch_size}")
    print(f"工作线程: {args.num_workers}\n")

    try:
        count = 0
        for batch_idx, batch in enumerate(dataloader):
            if processed_samples >= args.num_samples:
                break
                
            # 解包批次数据
            hr_images, texts, attention_masks, metadata, lr_images = batch
            
            for i in range(hr_images.size(0)):  
                save_image(
                    (hr_images[i] + 1) / 2,
                    f"{args.dump_dir}/hrimages/sample_{count}.png"
                )
                save_image(
                    (lr_images[i] + 1) / 2,
                    f"{args.dump_dir}/lrimages/sample_{count}.png"
                )
                
                # 记录数据集类型统计
                dataset_type = metadata['dataset_type'][i]
                dataset_name = metadata['dataset_name'][i]
                if dataset_name not in dataset_stats:
                    dataset_stats[dataset_name] = 0
                dataset_stats[dataset_name] += 1
                
                # 保存元数据
                with open(f"{args.dump_dir}/meta/metadata.txt", "a") as f:
                    f.write(f"样本 {count}: {dataset_name} ({dataset_type}) - {texts[i]}\n")
                count += 1
            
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
    print(f"数据集分布:")
    for dataset_name, count in dataset_stats.items():
        percentage = count / processed_samples * 100
        print(f"  {dataset_name}: {count} 样本 ({percentage:.1f}%)")
    print(f"保存的样本在: {args.dump_dir}")
    print("\n✅ 测试完成")
