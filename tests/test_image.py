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
import random

import numpy as np
import pytest
import torch

from srcnn.utils.image import (
    bgr_to_tensor,
    bicubic_downsample,
    bicubic_preupsample,
    bicubic_resize,
    bicubic_upsample,
    random_crop,
    replace_luma,
    rgb_to_y,
    rgb_to_ycbcr,
    tensor_to_bgr,
    ycbcr_to_rgb,
)


@pytest.mark.parametrize("scale", [2, 3, 4, 8])
def test_bicubic_downsample_matches_individual_images(scale: int) -> None:
    """Keep batched antialiased downsampling independent per image.

    Args:
        scale (int): Upscaling factor under test.
    """
    gt = torch.rand(2, 3, 96, 96)
    lr = bicubic_downsample(gt, scale)
    assert lr.shape == (2, 3, 96 // scale, 96 // scale)
    torch.testing.assert_close(lr, torch.stack([bicubic_downsample(image, scale) for image in gt]))


def test_training_crop_preserves_original_orientation() -> None:
    """Return the original image when the crop covers its full size."""
    image = np.arange(96 * 96 * 3, dtype=np.uint8).reshape(96, 96, 3)
    np.testing.assert_array_equal(random_crop(image, 96, rng=random.Random(0)), image)


def test_image_conversion_preserves_padded_pixels_and_rounds_rgb() -> None:
    """Preserve padded pixels, channel order and rounded RGB bytes."""
    patch = random_crop(np.full((1, 19, 3), [0, 127, 255], np.uint8), 64, rng=random.Random(0))
    assert patch.dtype == np.uint8
    rgb = torch.tensor([1.0, 127 / 255, 0.0]).view(3, 1, 1)
    torch.testing.assert_close(bgr_to_tensor(patch), rgb.expand(3, 64, 64))
    np.testing.assert_array_equal(tensor_to_bgr(torch.tensor([0.5, 0.2, 0.1]).view(3, 1, 1)), [[[26, 51, 128]]])


@pytest.mark.parametrize("scale", [2, 3, 4, 8])
def test_downsampling_clamps_bicubic_overshoot(scale: int) -> None:
    """Clamp bicubic downsample overshoot to [0, 1].

    Args:
        scale (int): Upscaling factor under test.
    """
    image = torch.zeros(3, 96, 96)
    image[:, :, 48:] = 1.0
    lr = bicubic_downsample(image, scale)
    assert lr.min() == 0 and lr.max() == 1


@pytest.mark.parametrize("scale", [2, 3, 4, 8])
def test_downsampling_preserves_linear_interiors(scale: int) -> None:
    """Sample half-pixel centers correctly for every resize scale.

    Args:
        scale (int): Upscaling factor under test.
    """
    ramp = torch.linspace(0, 1, 96).view(1, 1, 96).expand(3, 96, 96)
    result = bicubic_downsample(ramp, scale)
    expected = (torch.arange(96 // scale) * scale + (scale - 1) / 2) / 95
    torch.testing.assert_close(result[0, 5, 2:-2], expected[2:-2])


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_bicubic_upsample_and_preupsample_shapes(scale: int) -> None:
    """Return exact scale-factor shapes for batched and single images.

    Args:
        scale (int): Upscaling factor under test.
    """
    lr = torch.rand(2, 3, 11, 13)
    up = bicubic_upsample(lr, scale)
    assert up.shape == (2, 3, 11 * scale, 13 * scale)
    assert up.min() >= 0 and up.max() <= 1
    single = bicubic_upsample(lr[0], scale)
    torch.testing.assert_close(single, up[0])


@pytest.mark.parametrize("size", [(33, 33), (33, 41)])
@pytest.mark.parametrize("scale", [2, 3, 4])
def test_bicubic_preupsample_supports_paper_subimage_sizes(size: tuple[int, int], scale: int) -> None:
    """Pre-upsample odd and 33-pixel sub-images at every scale.

    Args:
        size (tuple[int, int]): Patch height and width.
        scale (int): Upscaling factor under test.
    """
    image = torch.rand(2, 3, *size)
    result = bicubic_preupsample(image, scale)
    assert result.shape == image.shape
    assert result.min() >= 0 and result.max() <= 1
    torch.testing.assert_close(result[0], bicubic_preupsample(image[0], scale))
    torch.testing.assert_close(result, bicubic_preupsample(image, scale))


def test_bicubic_resize_rejects_invalid_size() -> None:
    """Reject malformed resize targets and non-image tensors."""
    with pytest.raises(ValueError):
        bicubic_resize(torch.rand(3, 8, 8), (0, 8))
    with pytest.raises(ValueError):
        bicubic_resize(torch.rand(8), (8, 8))


@pytest.mark.parametrize("scale", [0, -1, 2.0, True])
def test_resize_rejects_invalid_scale(scale: int | float) -> None:
    """Reject invalid scale factors for both resize directions.

    Args:
        scale (int | float): Upscaling factor under test.
    """
    with pytest.raises(ValueError):
        bicubic_downsample(torch.rand(3, 8, 8), scale)
    with pytest.raises(ValueError):
        bicubic_upsample(torch.rand(3, 8, 8), scale)


def test_bicubic_downsample_rejects_indivisible_dimensions() -> None:
    """Reject downsampling dimensions not divisible by scale."""
    with pytest.raises(ValueError, match="divisible"):
        bicubic_downsample(torch.rand(1, 3, 10, 12), 4)


def test_ycbcr_roundtrip_and_luma_replacement() -> None:
    """Round-trip YCbCr and replace luminance while preserving chroma."""
    rgb = torch.rand(2, 3, 16, 24)
    ycbcr = rgb_to_ycbcr(rgb)
    torch.testing.assert_close(ycbcr[:, :1], rgb_to_y(rgb))
    torch.testing.assert_close(ycbcr_to_rgb(ycbcr).clamp(0, 1), rgb, atol=2e-5, rtol=0)
    replaced = replace_luma(rgb, rgb_to_y(rgb))
    torch.testing.assert_close(replaced, rgb, atol=2e-5, rtol=0)
    with pytest.raises(ValueError):
        replace_luma(rgb, torch.rand(2, 1, 8, 8))


def test_color_conversion_rejects_wrong_layout() -> None:
    """Reject non-NCHW and non-RGB tensors in color conversions."""
    with pytest.raises(ValueError):
        rgb_to_y(torch.rand(3, 8, 8))
    with pytest.raises(ValueError):
        rgb_to_ycbcr(torch.rand(1, 1, 8, 8))
    with pytest.raises(ValueError):
        ycbcr_to_rgb(torch.rand(1, 1, 8, 8))
