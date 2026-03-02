import math
import random
import numpy as np
import torch
import torch.nn.functional as F
from diffusion.data.datasets.degradations import circular_lowpass_kernel, random_mixed_kernels, random_add_gaussian_noise_pt, random_add_poisson_noise_pt
from diffusion.data.datasets.diffjpeg import DiffJPEG

def filter2D(img, kernel):
    """PyTorch version of cv2.filter2D

    Args:
        img (Tensor): (b, c, h, w)
        kernel (Tensor): (b, k, k)
    """
    k = kernel.size(-1)
    b, c, h, w = img.size()
    if k % 2 == 1:
        img = F.pad(img, (k // 2, k // 2, k // 2, k // 2), mode='reflect')
    else:
        raise ValueError('Wrong kernel size')

    ph, pw = img.size()[-2:]

    if kernel.size(0) == 1:
        # apply the same kernel to all batch images
        img = img.view(b * c, 1, ph, pw)
        kernel = kernel.view(1, 1, k, k)
        return F.conv2d(img, kernel, padding=0).view(b, c, h, w)
    else:
        img = img.view(1, b * c, ph, pw)
        kernel = kernel.view(b, 1, k, k).repeat(1, c, 1, 1).view(b * c, 1, k, k)
        return F.conv2d(img, kernel, groups=b * c).view(b, c, h, w)

class RealESRGANDegradation:
    def __init__(self, opt):
        # 从外部传入的opt字典中获取参数
        self.opt = {
            # 第一次退化参数
            'resize_prob': opt.get('resize_prob', [0.2, 0.7, 0.1]),
            'resize_range': opt.get('resize_range', [0.15, 1.5]),
            'gaussian_noise_prob': opt.get('gaussian_noise_prob', 0.5),
            'noise_range': opt.get('noise_range', [1, 30]),
            'poisson_scale_range': opt.get('poisson_scale_range', [0.05, 3]),
            'gray_noise_prob': opt.get('gray_noise_prob', 0.4),
            'jpeg_range': opt.get('jpeg_range', [30, 95]),
            
            # 第二次退化参数
            'second_blur_prob': opt.get('second_blur_prob', 0.8),
            'resize_prob2': opt.get('resize_prob2', [0.3, 0.4, 0.3]),
            'resize_range2': opt.get('resize_range2', [0.3, 1.2]),
            'gaussian_noise_prob2': opt.get('gaussian_noise_prob2', 0.5),
            'noise_range2': opt.get('noise_range2', [1, 25]),
            'poisson_scale_range2': opt.get('poisson_scale_range2', [0.05, 2.5]),
            'gray_noise_prob2': opt.get('gray_noise_prob2', 0.4),
            'jpeg_range2': opt.get('jpeg_range2', [30, 95]),
            
            # 核生成参数
            'kernel_list': opt.get('kernel_list', ['iso', 'aniso', 'generalized_iso', 'generalized_aniso', 'plateau_iso', 'plateau_aniso']),
            'kernel_prob': opt.get('kernel_prob', [0.45, 0.25, 0.12, 0.03, 0.12, 0.03]),
            'blur_sigma': opt.get('blur_sigma', [0.2, 3]),
            'betag_range': opt.get('betag_range', [0.5, 4]),
            'betap_range': opt.get('betap_range', [1, 2]),
            'sinc_prob': opt.get('sinc_prob', 0.1),
            
            'kernel_list2': opt.get('kernel_list2', ['iso', 'aniso', 'generalized_iso', 'generalized_aniso', 'plateau_iso', 'plateau_aniso']),
            'kernel_prob2': opt.get('kernel_prob2', [0.45, 0.25, 0.12, 0.03, 0.12, 0.03]),
            'blur_sigma2': opt.get('blur_sigma2', [0.2, 1.5]),
            'betag_range2': opt.get('betag_range2', [0.5, 4]),
            'betap_range2': opt.get('betap_range2', [1, 2]),
            'sinc_prob2': opt.get('sinc_prob2', 0.1),
            
            'final_sinc_prob': opt.get('final_sinc_prob', 0.8),
            'scale': opt.get('scale', 2)
        }
        
        self.jpeger = DiffJPEG(differentiable=False)
        self.kernel_range = [2*v+1 for v in range(3, 11)]  # 7-21
        self.pulse_tensor = torch.zeros(21, 21).float()
        self.pulse_tensor[10, 10] = 1

    def _generate_kernel(self, stage=1):
        """生成退化核（适配RealESRGAN的双阶段退化）"""
        kernel_size = random.choice(self.kernel_range)
        if stage == 1:
            params = {
                'kernel_list': self.opt['kernel_list'],
                'kernel_prob': self.opt['kernel_prob'],
                'blur_sigma': self.opt['blur_sigma'],
                'betag_range': self.opt['betag_range'],
                'betap_range': self.opt['betap_range'],
                'sinc_prob': self.opt['sinc_prob']
            }
        else:
            params = {
                'kernel_list': self.opt['kernel_list2'],
                'kernel_prob': self.opt['kernel_prob2'],
                'blur_sigma': self.opt['blur_sigma2'],
                'betag_range': self.opt['betag_range2'],
                'betap_range': self.opt['betap_range2'],
                'sinc_prob': self.opt['sinc_prob2']
            }

        if np.random.uniform() < params['sinc_prob']:
            if kernel_size < 13:
                omega_c = np.random.uniform(np.pi/3, np.pi)
            else:
                omega_c = np.random.uniform(np.pi/5, np.pi)
            kernel = circular_lowpass_kernel(omega_c, kernel_size, pad_to=False)
        else:
            kernel = random_mixed_kernels(
                params['kernel_list'],
                params['kernel_prob'],
                kernel_size,
                params['blur_sigma'],
                params['blur_sigma'],
                [-math.pi, math.pi],
                params['betag_range'],
                params['betap_range'],
                noise_range=None)
        
        # Pad核到21x21
        pad_size = (21 - kernel_size) // 2
        return np.pad(kernel, ((pad_size, pad_size), (pad_size, pad_size)))

    def __call__(self, hr_tensor):
        """
        输入:
            hr_tensor: 归一化后的HR图像张量 (C,H,W), 范围[-1,1]
        返回:
            lr_tensor: 退化后的LR图像张量 (C,H,W), 范围[-1,1]
        """
        # 新增：获取原始尺寸
        ori_h, ori_w = hr_tensor.shape[1], hr_tensor.shape[2]  # [C,H,W]
        
        # 转换到[0,1]范围
        hr_tensor = (hr_tensor + 1) / 2
        
        # 生成退化核
        device = hr_tensor.device
        kernel1 = torch.FloatTensor(self._generate_kernel(stage=1)).to(device)
        kernel2 = torch.FloatTensor(self._generate_kernel(stage=2)).to(device)
        self.jpeger.to(device)
        
        # 生成最终sinc核
        if np.random.uniform() < self.opt['final_sinc_prob']:
            kernel_size = random.choice(self.kernel_range)
            omega_c = np.random.uniform(np.pi/3, np.pi)
            sinc_kernel = circular_lowpass_kernel(omega_c, kernel_size, pad_to=21)
            sinc_kernel = torch.FloatTensor(sinc_kernel).to(device)
        else:
            sinc_kernel = self.pulse_tensor.to(device)

        # 第一次退化流程
        out = filter2D(hr_tensor.unsqueeze(0), kernel1)
        
        # 随机缩放
        updown_type = random.choices(['up', 'down', 'keep'], self.opt['resize_prob'])[0]
        if updown_type == 'up':
            scale = np.random.uniform(1, self.opt['resize_range'][1])
        elif updown_type == 'down':
            scale = np.random.uniform(self.opt['resize_range'][0], 1)
        else:
            scale = 1
        out = F.interpolate(out, scale_factor=scale, mode=random.choice(['area', 'bilinear', 'bicubic']))
        
        # 添加噪声
        if np.random.uniform() < self.opt['gaussian_noise_prob']:
            out = random_add_gaussian_noise_pt(
                out, sigma_range=self.opt['noise_range'], 
                gray_prob=self.opt['gray_noise_prob'], clip=True)
        else:
            out = random_add_poisson_noise_pt(
                out, scale_range=self.opt['poisson_scale_range'],
                gray_prob=self.opt['gray_noise_prob'], clip=True)
        
        # JPEG压缩
        jpeg_p = out.new_zeros(out.size(0)).uniform_(*self.opt['jpeg_range'])
        out = torch.clamp(out, 0, 1)
        out = self.jpeger(out, quality=jpeg_p)

        # 第二次退化流程
        if np.random.uniform() < self.opt['second_blur_prob']:
            out = filter2D(out, kernel2)
        
        # 随机缩放
        updown_type = random.choices(['up', 'down', 'keep'], self.opt['resize_prob2'])[0]
        if updown_type == 'up':
            scale = np.random.uniform(1, self.opt['resize_range2'][1])
        elif updown_type == 'down':
            scale = np.random.uniform(self.opt['resize_range2'][0], 1)
        else:
            scale = 1
        out = F.interpolate(out, scale_factor=scale, mode=random.choice(['area', 'bilinear', 'bicubic']))
        
        # 添加噪声
        if np.random.uniform() < self.opt['gaussian_noise_prob2']:
            out = random_add_gaussian_noise_pt(
                out, sigma_range=self.opt['noise_range2'], 
                gray_prob=self.opt['gray_noise_prob2'], clip=True)
        else:
            out = random_add_poisson_noise_pt(
                out, scale_range=self.opt['poisson_scale_range2'],
                gray_prob=self.opt['gray_noise_prob2'], clip=True)

        # 最终处理
        if np.random.uniform() < 0.5:
            # 先resize后sinc+JPEG
            # 修改缩放方式：基于原始尺寸计算
            target_h = ori_h // self.opt['scale']
            target_w = ori_w // self.opt['scale']
            out = F.interpolate(out, size=(target_h, target_w), 
                              mode=random.choice(['area', 'bilinear', 'bicubic']))
            out = filter2D(out, sinc_kernel)
            jpeg_p = out.new_zeros(out.size(0)).uniform_(*self.opt['jpeg_range2'])
            out = torch.clamp(out, 0, 1)
            out = self.jpeger(out, quality=jpeg_p)
        else:
            # 先JPEG后resize+sinc
            # 修改缩放方式：基于原始尺寸计算
            target_h = ori_h // self.opt['scale']
            target_w = ori_w // self.opt['scale']
            jpeg_p = out.new_zeros(out.size(0)).uniform_(*self.opt['jpeg_range2'])
            out = torch.clamp(out, 0, 1)
            out = self.jpeger(out, quality=jpeg_p)
            out = F.interpolate(out, size=(target_h, target_w),
                              mode=random.choice(['area', 'bilinear', 'bicubic']))
            out = filter2D(out, sinc_kernel)

        # 转换回[-1,1]范围
        lr_tensor = torch.clamp((out * 255.0).round(), 0, 255) / 255.
        lr_tensor = lr_tensor.squeeze(0) * 2 - 1
        
        return lr_tensor

