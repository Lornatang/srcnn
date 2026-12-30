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
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from srcnn.config import BenchmarkSource, Config, DataConfig, DatasetSource, EvaluationConfig, ModelConfig, TrainingConfig


def encode_image(image):
    """Encode an OpenCV image as a Hugging Face image struct."""
    return {"bytes": cv2.imencode(".png", image)[1].tobytes(), "path": None}


def write_shard(root: Path, rows: list[dict], file: str = "test-00000-of-00001.parquet") -> Path:
    """Write one Parquet shard under the snapshot's data directory."""
    path = Path(root, "data", file)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def make_image_pair(name="a.png", scale=2, value=127, lr_size=(32, 40)):
    """Build a constant-color benchmark pair at the requested scale."""
    height, width = lr_size
    return {
        "filename": name,
        "scale": scale,
        "degradation": "bicubic",
        "lr": encode_image(np.full((height, width, 3), value, np.uint8)),
        "gt": encode_image(np.full((height * scale, width * scale, 3), value, np.uint8)),
    }


@pytest.fixture
def sample_config(tmp_path):
    """Create a small training recipe with two synthetic benchmarks."""
    rng = np.random.default_rng(7)
    rows = [{"filename": f"{i}.png", "image": encode_image(rng.integers(0, 256, (105, 129, 3), dtype=np.uint8))} for i in range(3)]
    originals = Path(tmp_path, "originals")
    benchmark_a = Path(tmp_path, "A")
    benchmark_b = Path(tmp_path, "B")
    write_shard(originals, rows, "validation-00000-of-00001.parquet")
    write_shard(benchmark_a, [make_image_pair(scale=scale, value=0) for scale in (2, 3, 4)])
    write_shard(
        benchmark_b,
        [make_image_pair(name, scale, value) for scale in (2, 3, 4) for name, value in (("a.png", 127), ("b.png", 230))],
    )
    return Config(
        model=ModelConfig(scale=2, channels=4, mapping_channels=2),
        data=DataConfig(train=DatasetSource(str(originals), "validation"), patch_size=12, workers=0, batch_size=2),
        train=TrainingConfig(epochs=1),
        evaluation=EvaluationConfig(benchmarks=(BenchmarkSource(str(benchmark_a)), BenchmarkSource(str(benchmark_b)))),
    )
