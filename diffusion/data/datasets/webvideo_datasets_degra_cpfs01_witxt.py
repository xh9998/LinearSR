import io
import os
import cv2
import math
import yaml
import torch
import json
import pandas as pd
import decord
import random
import numpy as np
from torch.nn import functional as F
from torchvision.transforms.functional import normalize

try:
    from .video_transforms import to_tensor
except:
    from video_transforms import to_tensor
from PIL import Image

from einops import rearrange
# from petrel_client.client import Client


def flow_warp(x, flow, interpolation='bilinear', padding_mode='zeros', align_corners=True):
    """Warp an image or a feature map with optical flow.
    Args:
        x (Tensor): Tensor with size (n, c, h, w).
        flow (Tensor): Tensor with size (n, h, w, 2). The last dimension is
            a two-channel, denoting the width and height relative offsets.
            Note that the values are not normalized to [-1, 1].
        interpolation (str): Interpolation mode: 'nearest' or 'bilinear'.
            Default: 'bilinear'.
        padding_mode (str): Padding mode: 'zeros' or 'border' or 'reflection'.
            Default: 'zeros'.
        align_corners (bool): Whether align corners. Default: True.
    Returns:
        Tensor: Warped image or feature map.
    """
    if x.size()[-2:] != flow.size()[1:3]:
        raise ValueError(f'The spatial sizes of input ({x.size()[-2:]}) and '
                         f'flow ({flow.size()[1:3]}) are not the same.')
    _, _, h, w = x.size()
    # create mesh grid
    device = flow.device
    grid_y, grid_x = torch.meshgrid(torch.arange(0, h, device=device), torch.arange(0, w, device=device))
    grid = torch.stack((grid_x, grid_y), 2).type_as(x)  # (w, h, 2)
    grid.requires_grad = False

    grid_flow = grid + flow
    # scale grid_flow to [-1,1]
    grid_flow_x = 2.0 * grid_flow[:, :, :, 0] / max(w - 1, 1) - 1.0
    grid_flow_y = 2.0 * grid_flow[:, :, :, 1] / max(h - 1, 1) - 1.0
    grid_flow = torch.stack((grid_flow_x, grid_flow_y), dim=3)
    output = F.grid_sample(x, grid_flow, mode=interpolation, padding_mode=padding_mode, align_corners=align_corners)
    return output


def random_crop(video, crop_size):
    crop_size_h, crop_size_w = crop_size
    h, w = video.shape[-2:]
    x_start = random.randint(0, w - crop_size_w)
    y_start = random.randint(0, h - crop_size_h)
    return video[:, :, y_start:y_start + crop_size_h, x_start:x_start + crop_size_w]


class DecordInit(object):
    """Using Decord(https://github.com/dmlc/decord) to initialize the video_reader."""

    def __init__(self, num_threads=1):
        self.num_threads = num_threads
        self.ctx = decord.cpu(0)

    def __call__(self, filename):
        """Perform the Decord initialization.
        Args:
            results (dict): The resulting dict to be modified and passed
                to the next transform in pipeline.
        """
        reader = decord.VideoReader(filename, ctx=self.ctx, num_threads=self.num_threads)
        return reader

    def __repr__(self):
        repr_str = (f'{self.__class__.__name__}('
                    f'sr={self.sr},'
                    f'num_threads={self.num_threads})')
        return repr_str


class WebVideoCPFS01_degra_witxt(torch.utils.data.Dataset):
    """Load the WebVideo video files
    
    Args:
        target_video_len (int): the number of video frames will be load.

    """

    def __init__(self, configs, degrad_config):
        self.configs = configs
        self.data_path = configs.data_path
        self.videoinfo = pd.read_csv(configs.videoinfo)

        self.target_video_len = configs.num_frames  # 8
        if isinstance(configs.image_size, int):
            self.patch_size = (configs.image_size, configs.image_size)  # 320
        else:
            self.patch_size = tuple(configs.image_size)

        self.interval_list = degrad_config.get('interval_list', [1, 2, 3, 4, 5, 6])
        self.random_downsample_range = degrad_config.get('random_downsample_range', [1.5, 12])
        self.fix_downsample = degrad_config.get('fix_downsample', 4)

        self.v_decoder = DecordInit()

    def _sample_index(self, length, sample_length, interval, rm_frist=0, rm_last=0):
        complete_idx_set = list(range(rm_frist, length - rm_last, interval))
        length_new = len(complete_idx_set)
        pivot = random.randint(0, length_new - sample_length)
        select_idx = complete_idx_set[pivot:pivot + sample_length]
        return select_idx

    def __getitem__(self, index):

        while True:
            try:
                video_path = os.path.join(self.data_path, self.videoinfo.iloc[index]['path'])

                # # 生成随机数，以90%的概率选择 self.videoinfo.iloc[index]['name']，以10%的概率选择空字符串
                # if random.random() < 0.9:
                #     video_prompt = self.videoinfo.iloc[index]['name']
                # else:
                #     video_prompt = ''

                video_prompt = self.videoinfo.iloc[index]['name']

                video_name = self.videoinfo.iloc[index]['videoid']
                v_reader = self.v_decoder(video_path)  # Decode

                total_frames = len(v_reader)

                # Sampling video frames
                sample_interval = random.choice(self.interval_list)
                remove_side_len = 0
                assert total_frames >= self.target_video_len * sample_interval + remove_side_len * 2  # remove the first and last 20 frames
                frame_indice = self._sample_index(total_frames, self.target_video_len, sample_interval, remove_side_len,
                                                  remove_side_len)
                video = v_reader.get_batch(frame_indice)  # T H W C (RGB), 0-255
                if isinstance(video, torch.Tensor):
                    video = video.numpy(
                    )  # when import load_model_and_preprocess, video will be tensor, I don't know why, so weird~
                else:
                    video = video.asnumpy()
                video = torch.from_numpy(video).permute(0, 3, 1, 2).contiguous()  # T C H W
                video = to_tensor(video)  # 0-1
                del v_reader

                h, w = video.shape[-2:]
                if h > 310 and h < 320:  # for webvideo only, since lots of videos with a hight of 316
                    new_h = 320
                    new_w = int(w * new_h / h)
                    video = F.interpolate(video, (new_h, new_w), mode='bilinear')

                h, w = video.shape[-2:]
                if not torch.isnan(video).any():
                    if h >= self.patch_size[0] and w >= self.patch_size[1]:
                        break
                    else:
                        print(f'video is smaller than crop size | {h}x{w}...')
                        index = random.randint(0, self.videoinfo.shape[0] - 1)
                else:
                    print('video has nan...')
                    index = random.randint(0, self.videoinfo.shape[0] - 1)
            except Exception as e:
                print(e)
                index = random.randint(0, self.videoinfo.shape[0] - 1)

        # -------------------- Do augmentation for training: crop, flips -------------------- #
        # random crop
        video_gt = random_crop(video, self.patch_size)

        # # -------------------- Do augmentation for training -------------------- #
        # while True:
        #     video_in = video_gt.clone()

        #     # random downsample
        #     interpolation_list = ['area', 'bilinear', 'bicubic', 'nearest']
        #     random_mode = random.choice(interpolation_list)
        #     scale = np.random.uniform(self.random_downsample_range[0], self.random_downsample_range[1])
        #     video_in = F.interpolate(video_in, scale_factor=1.0/scale, mode=random_mode)

        #     # fixed downsample
        #     interpolation_list = ['area', 'bilinear', 'bicubic', 'nearest']
        #     fix_mode = random.choice(interpolation_list)
        #     video_in = F.interpolate(video_in, (int(self.patch_size[0]//self.fix_downsample), int(self.patch_size[1]//self.fix_downsample)), mode=fix_mode)

        #     if not torch.isnan(video_in).any(): # avoid nan bug
        #         break
        #     else:
        #         print('video_in has nan...')

        # # clamp and round
        # video_in = torch.clamp((video_in * 255.0).round(), 0, 255) / 255.

        # video_in = normalize(video_in, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        video_gt = normalize(video_gt, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)

        # video_in: T C H/4 W/4 | video_gt: T C H W
        return {'video_gt': video_gt.detach(), 'video_prompt': video_prompt, 'video_name': video_name}

    def __len__(self):
        return self.videoinfo.shape[0]

    def load_json(self, file_path):
        with open(file_path, 'r') as f:
            meta_data = json.load(f)

        return meta_data


# Test the dataset
if __name__ == '__main__':

    import argparse
    import torchvision
    import video_transforms

    import torch.utils.data as Data
    import torchvision.transforms as transform

    from PIL import Image

    parser = argparse.ArgumentParser()
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--frame_interval", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=(320, 320))
    # parser.add_argument("--image-size", type=int, default=512) # val
    parser.add_argument("--dataset", type=str, default='webvideo10m')
    parser.add_argument("--data-path", type=str, default="datasets/webvid/")  # TBD
    config = parser.parse_args()
    config.device = 'cpu'

    degrad_config = {
        'interval_list': [1, 2, 3, 4, 5, 6],
        'random_downsample_range': [1, 2],
        'fix_downsample': 4,
    }

    dataset = WebVideoCPFS01_degra(config, degrad_config)
    dataloader = Data.DataLoader(dataset=dataset, batch_size=1, shuffle=True, num_workers=1)

    for i, video_data in enumerate(dataloader):
        try:
            video_in = video_data['video_in']
            video_gt = video_data['video_gt']
            print('video_prompt', video_data['video_prompt'])
            video_in = ((video_in[0] + 1) / 2 * 255).to(dtype=torch.uint8).cpu().permute(0, 2, 3, 1)
            video_gt = ((video_gt[0] + 1) / 2 * 255).to(dtype=torch.uint8).cpu().permute(0, 2, 3, 1)
            print('video_in', video_in.shape)
            print('video_gt', video_gt.shape)
            torchvision.io.write_video(f'testdata/video_in_{i}.mp4', video_in, fps=8)
            torchvision.io.write_video(f'testdata/video_gt_{i}.mp4', video_gt, fps=8)
        except Exception as e:
            print(e)

        if i == 11:
            exit()

    print('Done!')
