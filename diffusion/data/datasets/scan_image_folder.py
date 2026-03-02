#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import argparse
from PIL import Image
from tqdm import tqdm
import sys

def scan_image_folder(folder_path, output_csv, supported_formats=None):
    """
    扫描图像文件夹，输出图像文件名和尺寸到CSV文件
    
    Args:
        folder_path (str): 图像文件夹路径
        output_csv (str): 输出CSV文件路径
        supported_formats (list): 支持的图像格式，默认为常见格式
    """
    if supported_formats is None:
        supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp']
    
    # 将格式转换为小写以便比较
    supported_formats = [fmt.lower() for fmt in supported_formats]
    
    print(f"开始扫描文件夹: {folder_path}")
    print(f"支持的格式: {supported_formats}")
    
    # 收集所有图像文件
    image_files = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            file_ext = os.path.splitext(file)[1].lower()
            if file_ext in supported_formats:
                full_path = os.path.join(root, file)
                # 计算相对于base folder的相对路径
                rel_path = os.path.relpath(full_path, folder_path)
                image_files.append((full_path, rel_path))
    
    print(f"找到 {len(image_files)} 个图像文件")
    
    # 处理图像并写入CSV
    successful_count = 0
    failed_count = 0
    
    with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        # 写入CSV头部
        writer.writerow(['filename', 'width', 'height', 'text'])
        
        for full_path, rel_path in tqdm(image_files, desc="处理图像"):
            try:
                with Image.open(full_path) as img:
                    width, height = img.size
                    
                    # 写入CSV行：相对路径，宽度，高度，空文本
                    writer.writerow([rel_path, width, height, ''])
                    successful_count += 1
                    
            except Exception as e:
                print(f"处理失败: {rel_path} - {str(e)}")
                failed_count += 1
                continue
    
    print(f"\n扫描完成!")
    print(f"成功处理: {successful_count} 个文件")
    print(f"处理失败: {failed_count} 个文件")
    print(f"结果保存到: {output_csv}")


def add_text_to_csv(csv_file, text_mapping_file=None, default_text=""):
    """
    为CSV文件添加文本描述
    
    Args:
        csv_file (str): CSV文件路径
        text_mapping_file (str): 文本映射文件路径（可选）
        default_text (str): 默认文本
    """
    # 读取文本映射（如果提供）
    text_mapping = {}
    if text_mapping_file and os.path.exists(text_mapping_file):
        print(f"读取文本映射文件: {text_mapping_file}")
        with open(text_mapping_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or '\t' not in line:
                    continue
                parts = line.split('\t', 1)
                if len(parts) == 2:
                    filename, text = parts
                    text_mapping[filename] = text
        print(f"加载了 {len(text_mapping)} 条文本映射")
    
    # 读取CSV并更新文本列
    rows = []
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows.append(header)
        
        for row in reader:
            if len(row) >= 4:
                filename = row[0]
                # 查找文本映射，如果没有则使用默认文本
                text = text_mapping.get(filename, default_text)
                row[3] = text
            rows.append(row)
    
    # 写回CSV文件
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    
    print(f"文本更新完成，保存到: {csv_file}")


def main():
    parser = argparse.ArgumentParser(description="扫描图像文件夹并生成CSV索引文件")
    parser.add_argument("--folder_path", type=str, default='datasets/DF2K/HR', help="图像文件夹路径")
    parser.add_argument("--output", "-o", default="datasets/DF2K/DF2K.csv", help="输出CSV文件路径")
    parser.add_argument("--formats", nargs='+', 
                       default=['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'],
                       help="支持的图像格式")
    parser.add_argument("--text_mapping", help="文本映射文件路径（可选）")
    parser.add_argument("--default_text", default="", help="默认文本描述")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.folder_path):
        print(f"错误: 文件夹不存在: {args.folder_path}")
        sys.exit(1)
    
    # 扫描图像文件夹
    scan_image_folder(args.folder_path, args.output, args.formats)
    
    # 添加文本描述（如果提供）
    if args.text_mapping or args.default_text:
        add_text_to_csv(args.output, args.text_mapping, args.default_text)


if __name__ == "__main__":
    main() 
