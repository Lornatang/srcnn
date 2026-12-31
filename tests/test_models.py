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
import pytest
import torch

from srcnn.models.networks import SRCNN


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_srcnn_preserves_pre_upsampled_shape(scale: int) -> None:
    """Preserve spatial size and state-dict keys for every supported scale.

    Args:
        scale (int): Upscaling factor under test.
    """
    model = SRCNN(scale, channels=8, mapping_channels=4).eval()
    keys = set(model.state_dict())
    assert keys == {
        "features.0.weight",
        "features.0.bias",
        "map.0.weight",
        "map.0.bias",
        "reconstruction.weight",
        "reconstruction.bias",
    }
    assert model.architecture == {"scale": scale, "channels": 8, "mapping_channels": 4}
    output = model(torch.rand(2, 1, 7, 9))
    assert output.shape == (2, 1, 7, 9)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("scale", [0, 1, 5, 2.0, False])
def test_srcnn_rejects_invalid_scale(scale: int) -> None:
    """Reject unsupported and non-integer scale values.

    Args:
        scale (int): Upscaling factor under test.
    """
    with pytest.raises(ValueError):
        SRCNN(scale)


@pytest.mark.parametrize("channels,mapping_channels", [(0, 4), (4, 0), (False, 4), (4, 2.0)])
def test_srcnn_rejects_invalid_channel_widths(channels: int, mapping_channels: int) -> None:
    """Reject non-positive and boolean channel widths.

    Args:
        channels (int): Feature channel count.
        mapping_channels (int): Channel count for the mapping layer.
    """
    with pytest.raises(ValueError):
        SRCNN(2, channels, mapping_channels)


def test_srcnn_preserves_gradients_outside_display_range() -> None:
    """Keep gradients defined for raw predictions outside [0, 1]."""
    model = SRCNN(2, 4, 2)
    with torch.no_grad():
        model.reconstruction.weight.zero_()
        model.reconstruction.bias.fill_(2.0)
    sr = model(torch.rand(1, 1, 12, 12))
    assert (sr == 2.0).all()
    (sr - 0.5).square().mean().backward()
    assert model.reconstruction.bias.grad[0] > 0


def test_srcnn_initialization_matches_paper() -> None:
    """Initialize every filter from N(0, 0.001) with zero biases."""
    torch.manual_seed(0)
    model = SRCNN()
    assert model.receptive_field_radius == 8
    for layer in (model.features[0], model.map[0], model.reconstruction):
        assert layer.weight.mean().item() == pytest.approx(0.0, abs=0.0002)
        assert layer.weight.std().item() == pytest.approx(0.001, abs=0.00005)
        assert torch.count_nonzero(layer.bias) == 0


def test_srcnn_convolution_kernels_match_paper() -> None:
    """Match the 9-5-5 convolution kernel sizes and activation layout."""
    model = SRCNN()
    assert tuple(model.features[0].weight.shape) == (64, 1, 9, 9)
    assert tuple(model.map[0].weight.shape) == (32, 64, 5, 5)
    assert tuple(model.reconstruction.weight.shape) == (1, 32, 5, 5)
    assert isinstance(model.features[1], torch.nn.ReLU)
    assert isinstance(model.map[1], torch.nn.ReLU)
