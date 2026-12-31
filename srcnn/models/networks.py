# Copyright Larry. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import torch
from torch import nn

from srcnn.config import validate_scale


class SRCNN(nn.Module):
    """Map a pre-upsampled luminance image to a high-resolution luminance image.

    The default 9-5-5 / 64-32 configuration follows the paper's final model used
    for the state-of-the-art comparison. The network keeps the input spatial size
    with same padding; training scores only the central region whose receptive
    fields stay inside the sub-image, matching the paper's unpadded objective.
    Bicubic pre-upsampling and chroma handling happen outside the network.

    Attributes:
        architecture (dict[str, int]): Scale and channel widths saved with the weights.
        receptive_field_radius (int): Spatial radius of the 9-5-5 convolution stack.
    """

    def __init__(self, scale: int = 2, channels: int = 64, mapping_channels: int = 32) -> None:
        """Build the three SRCNN convolution layers.

        Args:
            scale (int): Upscaling factor handled by the image pipeline. Defaults to 2.
            channels (int): Feature width after the first convolution. Defaults to 64.
            mapping_channels (int): Feature width after the second convolution. Defaults to 32.

        Raises:
            ValueError: If the scale or a channel width is invalid.
        """
        super().__init__()
        validate_scale(scale)
        if type(channels) is not int or channels < 1 or type(mapping_channels) is not int or mapping_channels < 1:
            raise ValueError("Channel widths must be positive integers")
        self.architecture = dict(scale=scale, channels=channels, mapping_channels=mapping_channels)
        self.receptive_field_radius = 8
        # Feature extraction layer.
        self.features = nn.Sequential(nn.Conv2d(1, channels, (9, 9), stride=(1, 1), padding=(4, 4)), nn.ReLU(True))
        # Non-linear mapping layer.
        self.map = nn.Sequential(nn.Conv2d(channels, mapping_channels, (5, 5), stride=(1, 1), padding=(2, 2)), nn.ReLU(True))
        # Rebuild the high-resolution luminance patch.
        self.reconstruction = nn.Conv2d(mapping_channels, 1, (5, 5), stride=(1, 1), padding=(2, 2))
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct high-resolution luminance from pre-upsampled input.

        Args:
            x (torch.Tensor): Single-channel pre-upsampled images of shape (N, 1, H, W).

        Returns:
            torch.Tensor: Unclipped single-channel predictions of shape (N, 1, H, W).
        """
        return self._forward_impl(x)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the three convolutional stages in order.

        Args:
            x (torch.Tensor): Single-channel pre-upsampled images.

        Returns:
            torch.Tensor: Unclipped single-channel predictions.
        """
        out = self.features(x)
        out = self.map(out)
        return self.reconstruction(out)

    def _initialize_weights(self) -> None:
        """Initialize all filter weights with the paper's Gaussian std 0.001 and zero biases."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, 0.0, 0.001)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
