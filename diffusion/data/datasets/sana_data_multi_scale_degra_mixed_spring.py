# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

from diffusion.data.builder import DATASETS
from diffusion.data.datasets.sana_data_multi_scale_degra_mixed import MixedMultiScaleDataset


@DATASETS.register_module()
class MixedMultiScaleDatasetSpring(MixedMultiScaleDataset):
    """Compatibility wrapper that exposes ratio statistics for multi-scale sampler."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # choose the first ratio as the primary bucket
        ratio_keys = list(self.aspect_ratio.keys())
        self.fixed_ratio = float(ratio_keys[0]) if ratio_keys else 1.0
        hw = self.aspect_ratio.get(ratio_keys[0], (1024, 1024))
        self.fixed_height = hw[0]
        self.fixed_width = hw[1]
        dataset_len = len(self)
        self.ratio_nums = {}
        for key in ratio_keys:
            ratio_val = float(key)
            self.ratio_nums[ratio_val] = dataset_len if ratio_val == self.fixed_ratio else 0

    def get_data_info(self, idx):
        return {
            "height": self.fixed_height,
            "width": self.fixed_width,
            "key": str(idx),
        }
