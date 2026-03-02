#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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

# 从sana_video_multi_scale_degra_maketest.py修改而来
import torch
import os
import random
import sys
import pandas as pd
import decord
import numpy as np
import subprocess
import tempfile
import yaml
import time
import tqdm
from pathlib import Path

from torchvision import transforms as T
import webdataset as wds
from torchvision.transforms.functional import InterpolationMode, normalize
from torch.utils.data import Dataset
from torch.nn import functional as F
from torchvision.utils import save_image

from diffusion.data.builder import DATASETS
from diffusion.data.datasets.utils import *
from diffusion.data.datasets.Vdegra_btchw_half import process_video_tensor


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


def to_tensor(video):
    """将视频转换为tensor并归一化到[0,1]"""
    return video.float() / 255.0


def center_crop(video, crop_size):
    """
    对视频进行中心裁剪
    
    Args:
        video: 形状为[T, C, H, W]的视频张量
        crop_size: 裁剪尺寸，可以是整数（方形裁剪）或(height, width)元组
        
    Returns:
        中心裁剪后的视频
    """
    if isinstance(crop_size, int):
        crop_size = (crop_size, crop_size)
    
    _, _, h, w = video.shape
    
    # 计算裁剪的起始位置（中心裁剪）
    h_start = max(0, (h - crop_size[0]) // 2)
    w_start = max(0, (w - crop_size[1]) // 2)
    
    # 执行裁剪
    return video[:, :, h_start:h_start+crop_size[0], w_start:w_start+crop_size[1]]


class TestSetGenerator:
    def __init__(self, 
                 data_dir, 
                 videoinfo, 
                 output_dir,
                 degradation_params=None,
                 num_samples=10,
                 num_frames=8,
                 sampling_interval=1,
                 fps=8,
                 center_crop_size=None):
        """
        测试集生成器
        
        Args:
            data_dir: 视频数据目录
            videoinfo: 包含视频路径和标题的CSV文件
            output_dir: 输出目录
            degradation_params: 退化参数 (从YAML加载)
            num_samples: 要生成的样本数量
            num_frames: 从每个视频中提取的帧数
            sampling_interval: 采样帧之间的间隔
            fps: 输出视频的帧率
            center_crop_size: 如果不为None，则对视频进行中心裁剪到指定尺寸
        """
        self.data_dir = data_dir if isinstance(data_dir, str) else data_dir[0]
        self.output_dir = Path(output_dir)
        self.num_samples = num_samples
        self.num_frames = num_frames
        self.sampling_interval = sampling_interval
        self.fps = fps
        self.center_crop_size = center_crop_size
        
        # 创建输出目录结构
        self.hr_frames_dir = self.output_dir / "hr_frames"
        self.hr_videos_dir = self.output_dir / "hr_videos"
        self.lr_frames_dir = self.output_dir / "lr_frames"
        self.lr_videos_dir = self.output_dir / "lr_videos"
        
        self.hr_frames_dir.mkdir(parents=True, exist_ok=True)
        self.hr_videos_dir.mkdir(parents=True, exist_ok=True)
        self.lr_frames_dir.mkdir(parents=True, exist_ok=True)
        self.lr_videos_dir.mkdir(parents=True, exist_ok=True)
        
        # 读取视频信息文件
        self.videoinfo = pd.read_csv(videoinfo)
        
        # 初始化视频解码器
        self.v_decoder = DecordInit()
        
        # 设置退化参数
        self.degradation_params = degradation_params
        
        # 结果收集
        self.result_data = []

    def _sample_frames(self, video_reader, total_frames):
        """采样特定数量的帧"""
        max_start_idx = total_frames - self.num_frames * self.sampling_interval
        
        if max_start_idx < 0:
            # 如果视频太短，无法以指定间隔采样足够帧数，尝试减小间隔
            new_interval = max(1, (total_frames - 1) // (self.num_frames - 1))
            print(f"视频帧数不足，调整采样间隔: {self.sampling_interval} -> {new_interval}")
            self.sampling_interval = new_interval
            max_start_idx = total_frames - self.num_frames * self.sampling_interval
        
        if max_start_idx < 0:
            # 如果仍然不够，则使用所有帧，并重复最后一帧
            frame_indices = list(range(0, total_frames))
            while len(frame_indices) < self.num_frames:
                frame_indices.append(frame_indices[-1])
            return frame_indices[:self.num_frames]
        
        # 随机选择起始帧索引
        start_idx = random.randint(0, max_start_idx)
        return [start_idx + i * self.sampling_interval for i in range(self.num_frames)]

    def process_video(self, video_idx, video_id):
        """处理单个视频"""
        try:
            # 获取视频路径和文本
            video_path = os.path.join(self.data_dir, self.videoinfo.iloc[video_idx]['path'])
            
            # 对于新的测试集，使用字典中指定的字段
            if 'name' in self.videoinfo.columns:
                text = self.videoinfo.iloc[video_idx]['name']
            elif 'text' in self.videoinfo.columns:
                text = self.videoinfo.iloc[video_idx]['text']
            else:
                text = f"Video {video_id}"
            
            # 解码视频
            v_reader = self.v_decoder(video_path)
            total_frames = len(v_reader)
            
            # 采样视频帧
            frame_indices = self._sample_frames(v_reader, total_frames)
            
            # 读取视频帧
            video = v_reader.get_batch(frame_indices)  # T H W C (RGB), 0-255
            height, width = video.shape[1:3]  # HWC格式
            
            # 检查视频尺寸，如果最短边小于320就跳过
            min_dimension = min(height, width)
            if min_dimension < 320:
                print(f"跳过视频 {video_id}: 最短边 {min_dimension} 小于320")
                return None
            
            if isinstance(video, torch.Tensor):
                video = video.numpy()
            else:
                video = video.asnumpy()
            
            # 转换为tensor并调整维度
            video = torch.from_numpy(video).permute(0, 3, 1, 2).contiguous()  # T C H W
            video = to_tensor(video)  # 归一化到[0,1]
            
            # 检查视频质量
            if torch.isnan(video).any():
                print(f'视频帧中存在NaN值，跳过该视频: {video_path}')
                return None
            
            # 记录原始尺寸
            original_size = (height, width)
                
            # 如果需要中心裁剪，则对视频进行裁剪
            if self.center_crop_size is not None:
                # 检查是否可以进行裁剪
                h, w = video.shape[2:4]
                if isinstance(self.center_crop_size, int):
                    crop_h = crop_w = self.center_crop_size
                else:
                    crop_h, crop_w = self.center_crop_size
                
                if h >= crop_h and w >= crop_w:
                    video = center_crop(video, self.center_crop_size)
                    print(f"视频已中心裁剪到尺寸: {video.shape[2:4]}")
                else:
                    print(f"警告: 视频尺寸({h}x{w})小于裁剪尺寸({crop_h}x{crop_w})，跳过裁剪")
            
            # 不需要随机裁剪，使用中心裁剪后的视频
            video_gt = video.clone()
            
            # 应用退化 - 生成低分辨率视频
            if self.degradation_params is not None:
                # 确保退化参数中包含设备信息
                degradation_params = self.degradation_params.copy()
                degradation_params['device'] = video_gt.device
                lr_video = process_video_tensor(video_gt.clone(), degradation_params)
            else:
                lr_video = video_gt.clone()
            
            # 归一化到[-1, 1]
            video_tensor = normalize(video_gt, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])    
            lr_video = normalize(lr_video, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            
            # 使用处理后的尺寸
            processed_size = (video_gt.shape[2], video_gt.shape[3])
            
            # 保存处理结果，包括原始尺寸和处理后的尺寸
            self._save_results(video_id, video_tensor, lr_video, text, video_path, 
                              original_size, processed_size)
            
            return {
                "video_id": video_id,
                "video_path": video_path,
                "text": text,
                "original_size": original_size,
                "processed_size": processed_size
            }
        
        except Exception as e:
            print(f"处理视频时出错: {e}")
            return None

    def _save_results(self, video_id, hr_video, lr_video, text, video_path, 
                     original_size, processed_size):
        """保存处理结果"""
        # 将规范化的张量转换回 [0,1] 范围用于保存
        hr_for_save = (hr_video + 1) / 2
        lr_for_save = (lr_video + 1) / 2
        
        # 保存为 uint8 用于视频
        hr_video_uint8 = ((hr_video + 1) / 2 * 255).clamp(0, 255).to(dtype=torch.uint8).cpu()
        hr_video_uint8 = hr_video_uint8.permute(0, 2, 3, 1).contiguous()  # T C H W -> T H W C
        
        lr_video_uint8 = ((lr_video + 1) / 2 * 255).clamp(0, 255).to(dtype=torch.uint8).cpu()
        lr_video_uint8 = lr_video_uint8.permute(0, 2, 3, 1).contiguous()  # T C H W -> T H W C
        
        # 打印尺寸信息以便调试
        print(f"HR视频尺寸: {hr_video_uint8.shape}")
        print(f"LR视频尺寸: {lr_video_uint8.shape}")
        
        # 保存HR视频
        hr_video_path = str(self.hr_videos_dir / f"{video_id}.mp4")
        self.save_video_with_ffmpeg(hr_video_uint8, hr_video_path, self.fps)
        
        # 保存LR视频 - 确保尺寸是偶数，这对ffmpeg很重要
        lr_video_path = str(self.lr_videos_dir / f"{video_id}.mp4")
        self.save_video_with_ffmpeg(lr_video_uint8, lr_video_path, self.fps)
        
        # 保存HR帧
        hr_frames_dir = self.hr_frames_dir / f"{video_id}"
        hr_frames_dir.mkdir(exist_ok=True)
        
        # 保存LR帧
        lr_frames_dir = self.lr_frames_dir / f"{video_id}"
        lr_frames_dir.mkdir(exist_ok=True)
        
        # 保存每一帧
        for i in range(hr_video.size(0)):
            # 保存HR帧
            save_image(hr_for_save[i], hr_frames_dir / f"frame_{i:03d}.png")
            
            # 保存LR帧
            save_image(lr_for_save[i], lr_frames_dir / f"frame_{i:03d}.png")
        
        # 记录低清视频的实际尺寸
        lr_height, lr_width = lr_video.shape[2:4]
        
        # 收集元数据
        self.result_data.append({
            "video_path": video_id,
            "sampled_frame_caption": text,
            "lr_video": str(self.lr_videos_dir / f"{video_id}.mp4"),
            "num_frames": self.num_frames,
        })

    def save_video_with_ffmpeg(self, frames, output_path, fps=8):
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
        
        # 获取视频尺寸
        _, h, w, _ = frames.shape
        
        # 确保高度和宽度是偶数，这对ffmpeg的yuv420p格式很重要
        if h % 2 == 1 or w % 2 == 1:
            print(f"调整视频尺寸从 {h}x{w} 到偶数尺寸", end=" ")
            # 创建新的偶数尺寸帧数组
            new_h = h + (h % 2)
            new_w = w + (w % 2)
            print(f"-> {new_h}x{new_w}")
            
            # 使用numpy的resize函数调整尺寸
            new_frames = np.zeros((frames.shape[0], new_h, new_w, frames.shape[3]), dtype=frames.dtype)
            
            # 复制原始帧数据
            new_frames[:, :h, :w, :] = frames
            
            # 如果高度是奇数，复制最后一行
            if h % 2 == 1:
                new_frames[:, -1, :w, :] = frames[:, -1, :, :]
            
            # 如果宽度是奇数，复制最后一列
            if w % 2 == 1:
                new_frames[:, :h, -1, :] = frames[:, :, -1, :]
            
            # 如果高度和宽度都是奇数，复制右下角像素
            if h % 2 == 1 and w % 2 == 1:
                new_frames[:, -1, -1, :] = frames[:, -1, -1, :]
            
            frames = new_frames
        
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

    def generate_test_set(self):
        """生成测试集"""
        indices = list(range(len(self.videoinfo)))
        random.shuffle(indices)  # 完全随机打乱所有索引
        
        processed_count = 0
        current_idx = 0
        skipped_count = 0
        
        # 使用tqdm显示进度
        progress_bar = tqdm.tqdm(total=self.num_samples, desc="生成测试集")
        
        while processed_count < self.num_samples and current_idx < len(indices):
            video_idx = indices[current_idx]
            result = self.process_video(video_idx, f"video_{processed_count:04d}")
            
            if result is not None:
                processed_count += 1
                progress_bar.update(1)
            else:
                skipped_count += 1
            
            current_idx += 1
        
        # 保存结果元数据
        self.save_metadata()
        
        progress_bar.close()
        
        # 打印统计信息
        print(f"\n处理完成统计:")
        print(f"- 成功处理的视频数: {processed_count}")
        print(f"- 跳过的视频数: {skipped_count}")
        print(f"- 检查的视频总数: {current_idx}")
        
        if processed_count < self.num_samples:
            print(f"\n警告: 只找到了 {processed_count} 个符合条件的视频，少于要求的 {self.num_samples} 个")
        
        return processed_count

    def save_metadata(self):
        """保存元数据到CSV文件"""
        # 创建DataFrame并保存
        result_df = pd.DataFrame(self.result_data)
        csv_path = self.output_dir / "test_set_metadata.csv"
        result_df.to_csv(csv_path, index=False)
        print(f"已保存元数据到: {csv_path}")


if __name__ == "__main__":
    import argparse
    import time
    
    # 测试参数
    parser = argparse.ArgumentParser(description="Sana视频测试集生成器")
    parser.add_argument("--data_dir", type=str, default='/oss_openvid/videos', 
                        help="视频数据目录")
    parser.add_argument("--videoinfo", type=str, 
                        default='/oss_openvid/OpenVidHD.csv',
                        help="视频信息CSV文件")
    parser.add_argument("--output_dir", type=str, default="results/openvid_test_512x512_HD", 
                        help="输出目录")
    parser.add_argument("--num_samples", type=int, default=10, 
                        help="要生成的样本数量")
    parser.add_argument("--num_frames", type=int, default=32,
                        help="每个视频要提取的帧数")
    parser.add_argument("--sampling_interval", type=int, default=3,
                        help="采样帧间隔")
    parser.add_argument("--fps", type=int, default=8,
                        help="输出视频的帧率")
    parser.add_argument("--center_crop", type=int, default=512, 
                        help="如果指定，则对视频进行中心裁剪到此尺寸(正方形)")
    parser.add_argument("--center_crop_h", type=int, default=None,
                        help="中心裁剪的高度，与center_crop_w一起使用可进行矩形裁剪")
    parser.add_argument("--center_crop_w", type=int, default=None,
                        help="中心裁剪的宽度，与center_crop_h一起使用可进行矩形裁剪")
    parser.add_argument("--degradation_yaml", type=str, 
                        default="./diffusion/data/datasets/video_degra.yaml", 
                        help="退化参数配置文件")
    args = parser.parse_args()

    # 处理裁剪参数
    center_crop_size = None
    if args.center_crop is not None:
        center_crop_size = args.center_crop
    elif args.center_crop_h is not None and args.center_crop_w is not None:
        center_crop_size = (args.center_crop_h, args.center_crop_w)

    # 加载退化参数
    with open(args.degradation_yaml, 'r') as f:
        degradation_params = yaml.safe_load(f)

    # 创建生成器
    generator = TestSetGenerator(
        data_dir=args.data_dir,
        videoinfo=args.videoinfo,
        output_dir=args.output_dir,
        degradation_params=degradation_params,
        num_samples=args.num_samples,
        num_frames=args.num_frames,
        sampling_interval=args.sampling_interval,
        fps=args.fps,
        center_crop_size=center_crop_size
    )
    
    # 开始生成测试集
    start_time = time.time()
    print(f"\n开始生成视频测试集...")
    print(f"数据目录: {args.data_dir}")
    print(f"输出目录: {args.output_dir}")
    print(f"样本数量: {args.num_samples}")
    print(f"每个视频帧数: {args.num_frames}")
    print(f"采样间隔: {args.sampling_interval}")
    print(f"输出帧率: {args.fps}")
    
    # 显示中心裁剪信息
    if center_crop_size is not None:
        if isinstance(center_crop_size, int):
            print(f"中心裁剪: {center_crop_size}x{center_crop_size}")
        else:
            print(f"中心裁剪: {center_crop_size[0]}x{center_crop_size[1]}")
    else:
        print("中心裁剪: 未启用")
        
    print(f"退化参数文件: {args.degradation_yaml}\n")
    
    # 显示退化参数
    print("退化参数概览:")
    print(f"- 缩放概率: {degradation_params['resize_prob']}")
    print(f"- 高斯噪声概率: {degradation_params['gaussian_noise_prob']}")
    print(f"- 模糊核大小: {degradation_params['blur_kernel_size']}")
    print(f"- 编解码器: {degradation_params['codec']}\n")

    try:
        # 生成测试集
        processed_count = generator.generate_test_set()
        
        # 打印测试报告
        total_time = time.time() - start_time
        print("\n=== 测试集生成报告 ===")
        print(f"总样本数: {processed_count}")
        print(f"总耗时: {total_time:.2f} 秒")
        print(f"平均速度: {processed_count/total_time:.2f} 样本/秒")
        print(f"测试集保存在: {args.output_dir}")
        print("\n✅ 测试集生成完成")

    except Exception as e:
        print(f"\n❌ 测试集生成过程中出现错误: {str(e)}")
        raise e 
