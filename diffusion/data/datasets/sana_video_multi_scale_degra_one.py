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
import torch
import os
import random
import sys
import pandas as pd
import decord
import numpy as np
import subprocess
import tempfile

from torchvision import transforms as T
import webdataset as wds
from torchvision.transforms.functional import InterpolationMode, normalize
from torch.utils.data import Dataset
from torch.nn import functional as F

from diffusion.data.builder import DATASETS
from diffusion.data.datasets.utils import *
from diffusion.data.datasets.Vdegra_btchw import process_video_tensor


# def get_closest_ratio(height: float, width: float, ratios: dict):
#     aspect_ratio = height / width
#     closest_ratio = min(ratios.keys(), key=lambda ratio: abs(float(ratio) - aspect_ratio))
#     return ratios[closest_ratio], float(closest_ratio)


class DecordInit(object):
    """使用Decord(https://github.com/dmlc/decord)初始化视频读取器"""

    def __init__(self, num_threads=1):
        self.num_threads = num_threads
        self.ctx = decord.cpu(0)

    def __call__(self, filename):
        """执行Decord初始化"""
        reader = decord.VideoReader(filename, ctx=self.ctx, num_threads=self.num_threads)
        return reader

    def __repr__(self):
        repr_str = (f'{self.__class__.__name__}('
                    f'num_threads={self.num_threads})')
        return repr_str


def random_crop(video, crop_size):
    """随机裁剪视频帧"""
    crop_size_h, crop_size_w = crop_size
    h, w = video.shape[-2:]
    x_start = random.randint(0, w - crop_size_w)
    y_start = random.randint(0, h - crop_size_h)
    return video[:, :, y_start:y_start + crop_size_h, x_start:x_start + crop_size_w]


def to_tensor(video):
    """将视频转换为tensor并归一化到[0,1]"""
    return video.float() / 255.0


@DATASETS.register_module()
class SanaVideoDataset_one(Dataset):
    def __init__(self, data_dir, videoinfo, image_size=320,
                 num_frames=8, degradation_params=None, **kwargs):
        self.data_dir = data_dir if isinstance(data_dir, str) else data_dir[0]
        self.image_size = image_size
        self.max_length = 300
        self.num_frames = num_frames
        
        # 读取视频信息文件
        self.videoinfo = pd.read_csv(videoinfo)
        
        # 初始化视频解码器
        self.v_decoder = DecordInit()
        
        # 设置帧间隔列表
        self.interval_list = [1, 2, 3, 4, 5, 6]
        
        self.degradation_params = degradation_params
            
        # 图像变换
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize([0.5], [0.5]),
        ])
        self.return_one = self._getone()

    def _sample_index(self, length, sample_length, interval, rm_first=0, rm_last=0):
        """采样视频帧索引"""
        complete_idx_set = list(range(rm_first, length - rm_last, interval))
        length_new = len(complete_idx_set)
        if length_new < sample_length:
            # 如果可用帧数不足，则重复最后一帧
            return complete_idx_set + [complete_idx_set[-1]] * (sample_length - length_new)
        pivot = random.randint(0, length_new - sample_length)
        select_idx = complete_idx_set[pivot:pivot + sample_length]
        return select_idx

    def __getitem__(self, index):
        return self.return_one
    
    def _getone(self):
        while True:
            index = 0
            try:
                # 获取视频路径和文本
                video_path = os.path.join(self.data_dir, self.videoinfo.iloc[index]['path'])
                if 'WebVid' in video_path:
                    text = self.videoinfo.iloc[index]['name']
                elif 'openvid' in video_path:
                    text = self.videoinfo.iloc[index]['text']
                else:
                    print(f'文本路径未设置{video_path}')
                
                # 解码视频
                v_reader = self.v_decoder(video_path)
                total_frames = len(v_reader)
                
                # 采样视频帧
                sample_interval = random.choice(self.interval_list)
                remove_side_len = 0
                
                # 确保有足够的帧可以采样
                if total_frames < self.num_frames * sample_interval + remove_side_len * 2:
                    # 如果当前间隔下帧数不足，尝试减小采样间隔
                    while sample_interval > 1 and total_frames < self.num_frames * sample_interval + remove_side_len * 2:
                        sample_interval -= 1
                    
                    # 如果即使最小间隔也不够
                    if total_frames < self.num_frames * sample_interval + remove_side_len * 2:
                        print(f'视频帧数不足 {total_frames} < {self.num_frames}，重新选择视频...')
                        index = random.randint(0, len(self.videoinfo) - 1)
                        continue
                
                actual_frames = self.num_frames  # 始终使用固定帧数
                
                # 获取帧索引
                frame_indices = self._sample_index(total_frames, actual_frames, 
                                                  sample_interval, remove_side_len, remove_side_len)
                
                # 读取视频帧
                video = v_reader.get_batch(frame_indices)  # T H W C (RGB), 0-255
                if isinstance(video, torch.Tensor):
                    video = video.numpy()
                else:
                    video = video.asnumpy()
                
                # 转换为tensor并调整维度
                video = torch.from_numpy(video).permute(0, 3, 1, 2).contiguous()  # T C H W
                video = to_tensor(video)  # 归一化到[0,1]
                
                # 处理特殊尺寸，参考webvideo代码
                if 'WebVid' in video_path:
                    h, w = video.shape[-2:]
                    if h > 310 and h < 320:  # 对于高度接近320的视频进行调整
                        new_h = 320
                        new_w = int(w * new_h / h)
                        video = F.interpolate(video, (new_h, new_w), mode='bilinear')

                h, w = video.shape[-2:]
                
                # 检查视频尺寸是否满足要求
                if not torch.isnan(video).any():
                    # 确保视频尺寸大于等于目标尺寸
                    if isinstance(self.image_size, int):
                        patch_size = (self.image_size, self.image_size)
                    else:
                        patch_size = tuple(self.image_size)
                    
                    if h >= patch_size[0] and w >= patch_size[1]:
                        break
                    else:
                        print(f'视频尺寸小于裁剪尺寸 | {h}x{w}...')
                        index = random.randint(0, len(self.videoinfo) - 1)
                else:
                    print('视频帧中存在NaN值，重新选择视频...')
                    index = random.randint(0, len(self.videoinfo) - 1)
                    
            except Exception as e:
                print(f"处理视频时出错: {e}")
                index = random.randint(0, len(self.videoinfo) - 1)
        
        # 随机裁剪到目标尺寸
        if isinstance(self.image_size, int):
            patch_size = (self.image_size, self.image_size)
        else:
            patch_size = tuple(self.image_size)
        
        video_gt = random_crop(video, patch_size)
        
        
        # 应用退化（如果有）- 这里使用外部的process_video_tensor函数
        if self.degradation_params is not None:
            # 确保退化参数中包含设备信息
            degradation_params = self.degradation_params.copy()  # 复制以避免修改原始字典
            degradation_params['device'] = video_gt.device  # 添加设备信息
            lr_video = process_video_tensor(video_gt.clone(), degradation_params)
        else:
            lr_video = video_gt
        
        # 归一化到[-1, 1]
        video_tensor = normalize(video_gt, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])    
        lr_video = normalize(lr_video, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        
        # 创建注意力掩码
        attention_mask = torch.ones(1, 1, self.max_length, dtype=torch.long)
        
        # 记录原始尺寸
        img_hw = torch.tensor([h, w], dtype=torch.float32)
        
        # # 在返回之前添加打印
        # print(f"\n[Dataset] Sample {index} shapes:")
        # print(f"video_tensor: {video_tensor.shape}")
        # print(f"lr_video: {lr_video.shape}")
        # print(f"attention_mask: {attention_mask.shape}")
        # print(f"img_hw: {img_hw.shape}")
        
        return (
            video_tensor.detach(),
            text,
            attention_mask,
            {"img_hw": img_hw},
            lr_video.detach()
        )

    def __len__(self):
        return len(self.videoinfo)


def save_video_with_ffmpeg(frames, output_path, fps=8):
    """
    使用ffmpeg保存视频帧为MP4文件
    
    Args:
        frames: 形状为 [T, H, W, C] 的numpy数组或torch张量
        output_path: 输出视频文件路径
        fps: 帧率
    """
    # 确保frames是numpy数组
    if torch.is_tensor(frames):
        frames = frames.numpy()
    
    # 创建临时目录保存帧
    with tempfile.TemporaryDirectory() as temp_dir:
        # 保存每一帧为PNG
        for i, frame in enumerate(frames):
            frame_path = os.path.join(temp_dir, f"frame_{i:03d}.png")
            # 保存为PNG
            from PIL import Image
            Image.fromarray(frame).save(frame_path)
        
        # 构建ffmpeg命令
        cmd = [
            'ffmpeg',
            '-y',  # 覆盖输出文件
            '-framerate', str(fps),
            '-i', os.path.join(temp_dir, 'frame_%03d.png'),
            '-c:v', 'libx264',
            '-profile:v', 'high',
            '-crf', '23',
            '-pix_fmt', 'yuv420p',
            output_path
        ]
        
        # 执行命令
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            print(f"视频已保存到: {output_path}")
        except subprocess.CalledProcessError as e:
            print(f"保存视频时出错: {e.stderr.decode()}")


if __name__ == "__main__":
    import argparse
    import time
    import yaml
    from torchvision.utils import save_image
    from torch.utils.data import DataLoader
    import torchvision

    # 测试参数
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default='/nas/shared/xpixel/video/WebVid2M')
    parser.add_argument("--videoinfo", type=str, default='data/WebVid2M_matched_videos.csv')
    parser.add_argument("--num_samples", type=int, default=10, help="测试样本数量")
    parser.add_argument("--dump_dir", type=str, default="./debug_samples", help="调试输出目录")
    parser.add_argument("--batch_size", type=int, default=2, help="批次大小")
    parser.add_argument("--num_workers", type=int, default=4, help="数据加载线程数")
    parser.add_argument("--num_frames", type=int, default=8, help="每个视频的帧数")
    parser.add_argument("--image_size", type=int, default=320, help="图像大小")
    parser.add_argument("--degradation_yaml", type=str, default="./diffusion/data/datasets/video_degra.yaml", 
                        help="退化参数配置文件")
    args = parser.parse_args()

    # 加载退化参数
    with open(args.degradation_yaml, 'r') as f:
        degradation_params = yaml.safe_load(f)

    # 创建数据集
    dataset = SanaVideoDataset(
        data_dir=args.data_dir,
        videoinfo=args.videoinfo,
        image_size=args.image_size,
        num_frames=args.num_frames,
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
    
    # 测试数据加载
    start_time = time.time()
    processed_samples = 0
    
    print(f"\n开始测试视频数据加载...")
    print(f"数据目录: {args.data_dir}")
    print(f"批次大小: {args.batch_size}")
    print(f"工作线程: {args.num_workers}")
    print(f"退化参数文件: {args.degradation_yaml}\n")
    print("退化参数概览:")
    print(f"- 缩放概率: {degradation_params['resize_prob']}")
    print(f"- 高斯噪声概率: {degradation_params['gaussian_noise_prob']}")
    print(f"- 模糊核大小: {degradation_params['blur_kernel_size']}")
    print(f"- 编解码器: {degradation_params['codec']}\n")

    try:
        for batch_idx, batch in enumerate(dataloader):
            if processed_samples >= args.num_samples:
                break
                
            # 解包批次数据
            hr_videos, texts, attention_masks, metadata, lr_videos = batch
            
            # 保存样本
            for i in range(hr_videos.size(0)):
                sample_dir = os.path.join(args.dump_dir, f"sample_{batch_idx}_{i}")
                os.makedirs(sample_dir, exist_ok=True)
                
                # 保存高分辨率视频
                video_frames = ((hr_videos[i] + 1) / 2 * 255).clamp(0, 255).to(dtype=torch.uint8).cpu()
                video_frames = video_frames.permute(0, 2, 3, 1).contiguous()
                save_video_with_ffmpeg(video_frames, f"{sample_dir}/hr.mp4")
                
                # 保存低分辨率视频
                lr_frames = ((lr_videos[i] + 1) / 2 * 255).clamp(0, 255).to(dtype=torch.uint8).cpu()
                lr_frames = lr_frames.permute(0, 2, 3, 1).contiguous()
                save_video_with_ffmpeg(lr_frames, f"{sample_dir}/lr.mp4")
                
                # 保存每一帧作为图像
                for frame_idx in range(hr_videos.size(1)):
                    # 保存HR帧
                    save_image(
                        (hr_videos[i, frame_idx] + 1) / 2,
                        f"{sample_dir}/hr_frame_{frame_idx:03d}.png"
                    )
                    # 保存LR帧
                    save_image(
                        (lr_videos[i, frame_idx] + 1) / 2,
                        f"{sample_dir}/lr_frame_{frame_idx:03d}.png"
                    )
                
                # 保存元数据和参数
                with open(f"{sample_dir}/metadata.txt", "w") as f:
                    f.write(f"Text: {texts[i]}\n")
                    f.write(f"Original Size: {metadata['img_hw'][i].tolist()}\n")
                    f.write("\nDegradation Parameters:\n")
                    f.write(yaml.dump(degradation_params, default_flow_style=False))
            
            processed_samples += hr_videos.size(0)
            
            # 打印进度
            elapsed = time.time() - start_time
            samples_per_sec = processed_samples / elapsed
            print(f"批次 {batch_idx}: 已处理 {processed_samples} 样本 "
                  f"({samples_per_sec:.2f} 样本/秒)")
            
            # 显示当前样本的一些统计信息
            print(f"当前批次统计:")
            print(f"- HR视频形状: {hr_videos.shape}")
            print(f"- LR视频形状: {lr_videos.shape}")
            print(f"- 值范围: HR [{hr_videos.min():.2f}, {hr_videos.max():.2f}], "
                  f"LR [{lr_videos.min():.2f}, {lr_videos.max():.2f}]")
    
    except Exception as e:
        print(f"\n❌ 测试过程中出现错误: {str(e)}")
        raise e
    
    # 打印测试报告
    total_time = time.time() - start_time
    print("\n=== 测试报告 ===")
    print(f"总样本数: {processed_samples}")
    print(f"总耗时: {total_time:.2f} 秒")
    print(f"平均速度: {processed_samples/total_time:.2f} 样本/秒")
    print(f"保存的样本在: {args.dump_dir}")
    print("\n✅ 测试完成")
