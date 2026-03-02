import av
import logging
import io
import cv2
import os
import os.path as osp
import math
import numpy as np
import yaml
import random
import torch
from torch.nn import functional as F
# from PIL import Image

from basicsr.data.degradations import circular_lowpass_kernel, random_mixed_kernels
from basicsr.data.transforms import augment
from basicsr.utils import img2tensor, tensor2img
from basicsr.data.degradations import add_gaussian_noise_pt, add_poisson_noise_pt
from basicsr.data.transforms import paired_random_crop
from basicsr.utils import DiffJPEG, USMSharp
from basicsr.utils.img_process_util import filter2D

def load_degradation_params(yaml_path):
    """
    从YAML文件加载退化参数
    """
    with open(yaml_path, 'r') as file:
        return yaml.safe_load(file)

def apply_compression_to_tensor_image(image_tensor, codec, bitrate):
    """
    Apply compression to a single image tensor using specified codec and bitrate.

    Args:
        image_tensor (torch.Tensor): The input image tensor with shape (1, C, H, W).
        codec (str): The codec to use for compressing the image.
        bitrate (int): The target bitrate for compression.

    Returns:
        torch.Tensor: The compressed image as a torch tensor with shape (1, C, H, W).
    """
    # 确保是单张图片的输入，且形状为 (1, C, H, W)
    if image_tensor.dim() != 4 or image_tensor.shape[0] != 1:
        raise ValueError("Input tensor must have shape (1, C, H, W)")

    # 设置日志级别以避免过多的日志输出
    logging.getLogger('libav').setLevel(50)

     # 保存原始尺寸
    original_size = (image_tensor.shape[2], image_tensor.shape[3])  # (H, W)

    # 计算需要调整到的偶数尺寸
    even_size = (original_size[0] + (original_size[0] % 2), original_size[1] + (original_size[1] % 2))

    # 调整尺寸
    image_tensor = torch.nn.functional.interpolate(image_tensor, size=even_size, mode='bilinear', align_corners=False)

    # 调整图像数据范围至 0-255 并转换为 uint8
    img = (image_tensor.squeeze(0) * 255).byte().cpu().numpy()  # 从 (1, C, H, W) 去掉批次维度并转换

    # 创建一个内存中的字节流
    buf = io.BytesIO()

    # 使用 PyAV 打开一个输出容器写入内存
    with av.open(buf, 'w', format='mp4') as container:
        stream = container.add_stream(codec, rate=1)
        stream.height = img.shape[1]  # H
        stream.width = img.shape[2]  # W
        stream.pix_fmt = 'yuv420p'
        stream.bit_rate = bitrate

        # 由于 PyAV 需要 CHW -> HWC 并且数据类型为 uint8
        img = np.transpose(img, (1, 2, 0))  # CHW -> HWC
        frame = av.VideoFrame.from_ndarray(img, format='rgb24')
        for packet in stream.encode(frame):
            container.mux(packet)

        # 确保所有帧都已编码
        for packet in stream.encode():
            container.mux(packet)

    # 重新打开内存中的流以解码
    buf.seek(0)
    with av.open(buf, 'r', format='mp4') as container:
        for frame in container.decode(video=0):
            # 将解码的帧转换回图像，并确保布局为 CHW
            img = frame.to_rgb().to_ndarray()
            img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
            img = torch.from_numpy(img).float() / 255.0  # 转回 0-1 范围

    img = img.unsqueeze(0)
    img = torch.nn.functional.interpolate(img, size=original_size, mode='bilinear', align_corners=False)
    img = img.to(image_tensor.device)

    return img


def apply_degradation(img_gt, setted_params, jpeger, usm_sharpener):
    """
    根据参数对单个帧应用退化效果
    """

    # adding
    device = setted_params['device']

    gt = img_gt.to(device)
    # USM sharpen the GT images
    if setted_params['gt_usm'] is True:
        gt = usm_sharpener(gt)

    # kernel1 = setted_params['kernel1'].clone().to(device)
    # kernel2 = setted_params['kernel2'].clone().to(device)
    # sinc_kernel = setted_params['sinc_kernel'].clone().to(device)

    ori_h, ori_w = gt.size()[2:4]

    # # ----------------------- The first degradation process ----------------------- #
    # # blur
    # out = filter2D(gt, kernel1)
    # # random resize
    # scale = setted_params['resize_scale']
    # mode = setted_params['resize_mode']
    # out = F.interpolate(out, scale_factor=scale, mode=mode)
    
    # # print(f'sigma: {setted_params["sigma"]},gray_noise: {setted_params["gray_noise"]},noise_scale: {setted_params["noise_scale"]}')
    
    # # add noise
    # if setted_params['gray']==1:
    #     out = add_gaussian_noise_pt(
    #         out, sigma=setted_params['sigma'].clone().to(device), clip=True, rounds=False, gray_noise=setted_params['gray_noise'].clone().to(device))
    # else:
    #     out = add_poisson_noise_pt(
    #         out,
    #         scale=setted_params['noise_scale'].clone().to(device),
    #         gray_noise=setted_params['gray_noise'].clone().to(device),
    #         clip=True,
    #         rounds=False)
    # # JPEG compression
    # jpeg_p = setted_params['jpeg_p'].clone().to(device)
    # out = torch.clamp(out, 0, 1)  # clamp to [0, 1], otherwise JPEGer will result in unpleasant artifacts
    # # print(f'jpeg_p: {jpeg_p}')
    # out = jpeger(out, quality=jpeg_p)

    # out = apply_compression_to_tensor_image(out, setted_params['codec'], setted_params['bitrate'])

    # # ----------------------- The second degradation process ----------------------- #
    # # blur
    # if setted_params['second_blur']==1:
    #     out = filter2D(out, kernel2)
    # # random resize
    # scale = setted_params['resize_scale2']
    # mode = setted_params['resize_mode2']
    # out = F.interpolate(
    #     out, size=(int(ori_h / setted_params['scale'] * scale), int(ori_w / setted_params['scale'] * scale)), mode=mode)
    # # add noise
    # if setted_params['gray2']==1:
    #     out = add_gaussian_noise_pt(
    #         out, sigma=setted_params['sigma2'].clone().to(device), clip=True, rounds=False, gray_noise=setted_params['gray_noise2'].clone().to(device))
    # else:
    #     out = add_poisson_noise_pt(
    #         out,
    #         scale=setted_params['noise_scale2'].clone().to(device),
    #         gray_noise=setted_params['gray_noise2'].clone().to(device),
    #         clip=True,
    #         rounds=False)

    # # JPEG compression + the final sinc filter
    # # We also need to resize images to desired sizes. We group [resize back + sinc filter] together
    # # as one operation.
    # # We consider two orders:
    # #   1. [resize back + sinc filter] + JPEG compression
    # #   2. JPEG compression + [resize back + sinc filter]
    # # Empirically, we find other combinations (sinc + JPEG + Resize) will introduce twisted lines.
    # jpeg_p2 = setted_params['jpeg_p2'].clone().to(device)
    # # print(f'jpeg_p2: {jpeg_p2}')
    # mode = setted_params['resize_mode3']

    # def operation_1(out, setted_params, mode, sinc_kernel):
    #     out = F.interpolate(out, size=(ori_h // setted_params['scale'], ori_w // setted_params['scale']), mode=mode)
    #     out = filter2D(out, sinc_kernel)
    #     return out

    # def operation_2(out, jpeg_p2):
    #     out = torch.clamp(out, 0, 1)
    #     out = jpeger(out, quality=jpeg_p2)
    #     return out

    # def operation_3(out, setted_params):
    #     out = apply_compression_to_tensor_image(out, setted_params['codec2'], setted_params['bitrate2'])
    #     return out
    
    # operations = {
    #     1: lambda x: operation_1(x, setted_params, mode, sinc_kernel),
    #     2: lambda x: operation_2(x, jpeg_p2),
    #     3: lambda x: operation_3(x, setted_params)
    # }

    # order = setted_params['operations']
    # for op_index in order:
    #     out = operations[op_index](out)
    
    lq = F.interpolate(gt, size=(ori_h // 4, ori_w // 4), mode='bilinear', align_corners=False)
    
    # clamp and round
    lq = torch.clamp((lq * 255.0).round(), 0, 255) / 255.


    return lq

def set_degra(params):

    kernel_range = [2 * v + 1 for v in range(3, 11)]  # kernel size ranges from 7 to 21
    # TODO: kernel range is now hard-coded, should be in the configure file
    pulse_tensor = torch.zeros(21, 21).float()  # convolving with pulse tensor brings no blurry effect
    pulse_tensor[10, 10] = 1

    # ------------------------ Generate kernels (used in the first degradation) ------------------------ #
    kernel_size = random.choice(kernel_range)
    if np.random.uniform() < params['sinc_prob']:
        # this sinc filter setting is for kernels ranging from [7, 21]
        if kernel_size < 13:
            omega_c = np.random.uniform(np.pi / 3, np.pi)
        else:
            omega_c = np.random.uniform(np.pi / 5, np.pi)
        kernel = circular_lowpass_kernel(omega_c, kernel_size, pad_to=False)
    else:
        kernel = random_mixed_kernels(
            params['kernel_list'],
            params['kernel_prob'],
            kernel_size,
            params['blur_sigma'],
            params['blur_sigma'], [-math.pi, math.pi],
            params['betag_range'],
            params['betap_range'],
            noise_range=None)
    # pad kernel
    pad_size = (21 - kernel_size) // 2
    kernel = np.pad(kernel, ((pad_size, pad_size), (pad_size, pad_size)))

    # ------------------------ Generate kernels (used in the second degradation) ------------------------ #
    kernel_size = random.choice(kernel_range)
    if np.random.uniform() < params['sinc_prob2']:
        if kernel_size < 13:
            omega_c = np.random.uniform(np.pi / 3, np.pi)
        else:
            omega_c = np.random.uniform(np.pi / 5, np.pi)
        kernel2 = circular_lowpass_kernel(omega_c, kernel_size, pad_to=False)
    else:
        kernel2 = random_mixed_kernels(
            params['kernel_list2'],
            params['kernel_prob2'],
            kernel_size,
            params['blur_sigma2'],
            params['blur_sigma2'], [-math.pi, math.pi],
            params['betag_range2'],
            params['betap_range2'],
            noise_range=None)

    # pad kernel
    pad_size = (21 - kernel_size) // 2
    kernel2 = np.pad(kernel2, ((pad_size, pad_size), (pad_size, pad_size)))

    # ------------------------------------- the final sinc kernel ------------------------------------- #
    if np.random.uniform() < params['final_sinc_prob']:
        kernel_size = random.choice(kernel_range)
        omega_c = np.random.uniform(np.pi / 3, np.pi)
        sinc_kernel = circular_lowpass_kernel(omega_c, kernel_size, pad_to=21)
        sinc_kernel = torch.FloatTensor(sinc_kernel)
    else:
        sinc_kernel = pulse_tensor

    # BGR to RGB, HWC to CHW, numpy to tensor
    kernel = torch.FloatTensor(kernel)
    kernel2 = torch.FloatTensor(kernel2)

    # random resize
    updown_type = random.choices(['up', 'down', 'keep'], params['resize_prob'])[0]
    if updown_type == 'up':
        scale = np.random.uniform(1, params['resize_range'][1])
    elif updown_type == 'down':
        scale = np.random.uniform(params['resize_range'][0], 1)
    else:
        scale = 1
    mode = random.choice(['area', 'bilinear', 'bicubic'])

    # add noise
    gray_noise_prob = params['gray_noise_prob']
    gray_noise = torch.rand(1)
    gray_noise = (gray_noise < gray_noise_prob).float()
    sigma = 0
    noise_scale = 0
    if np.random.uniform() < params['gaussian_noise_prob']:
        gray = 1
        sigma_range = params['noise_range']
        sigma = torch.rand(1) * (sigma_range[1] - sigma_range[0]) + sigma_range[0]
    else:
        gray = 0
        scale_range = params['poisson_scale_range']
        noise_scale = torch.rand(1) * (scale_range[1] - scale_range[0]) + scale_range[0]

    # 创建一个形状为 size0 的全零张量
    jpeg_p = torch.zeros(1)
    jpeg_p.uniform_(*params['jpeg_range'])

    codec = random.choices(params['codec'], params['codec_prob'])[0]
    bitrate = params['bitrate']
    bitrate = np.random.randint(bitrate[0], bitrate[1] + 1)



    if np.random.uniform() < params['second_blur_prob']:
        second_blur = 1
    else:
        second_blur = 0

    updown_type = random.choices(['up', 'down', 'keep'], params['resize_prob2'])[0]
    if updown_type == 'up':
        scale2 = np.random.uniform(1, params['resize_range2'][1])
    elif updown_type == 'down':
        scale2 = np.random.uniform(params['resize_range2'][0], 1)
    else:
        scale2 = 1
    mode2 = random.choice(['area', 'bilinear', 'bicubic'])

    # add noise
    gray_noise_prob = params['gray_noise_prob2']
    gray_noise2 = torch.rand(1)
    gray_noise2 = (gray_noise < gray_noise_prob).float()
    sigma2 = 0
    noise_scale2 = 0
    if np.random.uniform() < params['gaussian_noise_prob2']:
        gray2 = 1
        sigma_range = params['noise_range2']
        sigma2= torch.rand(1) * (sigma_range[1] - sigma_range[0]) + sigma_range[0]
    else:
        gray2 = 0
        scale_range = params['poisson_scale_range2']
        noise_scale2 = torch.rand(1) * (scale_range[1] - scale_range[0]) + scale_range[0]

    mode3 = random.choice(['area', 'bilinear', 'bicubic'])

    operations = [1, 2, 3]
    random.shuffle(operations)

    # 创建一个形状为 size0 的全零张量
    jpeg_p2 = torch.zeros(1)
    jpeg_p2.uniform_(*params['jpeg_range2'])

    codec2 = random.choices(params['codec2'], params['codec_prob2'])[0]
    bitrate2 = params['bitrate2']
    bitrate2 = np.random.randint(bitrate2[0], bitrate2[1] + 1)

    return_d = {'kernel1': kernel, 'kernel2': kernel2, 'sinc_kernel': sinc_kernel, 'resize_scale':scale, 'resize_mode':mode, 'gray':gray,'gray_noise':gray_noise, 'sigma':sigma, 'noise_scale':noise_scale, 'jpeg_p': jpeg_p, 'second_blur':second_blur, 'resize_scale2':scale2, 'resize_mode2':mode2, 'gray2':gray2,'gray_noise2':gray_noise2, 'sigma2':sigma2, 'noise_scale2':noise_scale2, 'jpeg_p2': jpeg_p2,
    'resize_mode3':mode3, 'operations':operations,
    'codec':codec, 'bitrate':bitrate, 'codec2':codec2, 'bitrate2':bitrate2}

    merged_dict = {**params, **return_d}
    return merged_dict


def process_video_tensor(input_tensor, params):
    """
    处理视频Tensor中的所有帧, 输入为 tchw 的Tensor
    """
    # 获取设备信息
    device = input_tensor.device
    params['device'] = device
    
    # 设置降质参数（提前生成并固定参数）
    setted_params = set_degra(params)
    jpeger = DiffJPEG(differentiable=False).to(device)
    usm_sharpener = USMSharp().to(device)
    
    # print(setted_params)

    # 初始化输出Tensor
    t, c, h, w = input_tensor.shape
    output_tensor = torch.zeros_like(input_tensor)
    
    # 处理每一帧并收集结果
    processed_frames = []
    for time_index in range(t):
        frame = input_tensor[time_index].unsqueeze(0)
        
        with torch.no_grad():
            degraded_frame = apply_degradation(frame, setted_params, jpeger, usm_sharpener)
        processed_frames.append(degraded_frame.squeeze(0))

    # 将处理后的帧堆叠成一个张量
    output_tensor = torch.stack(processed_frames, dim=0)
    
    return output_tensor




