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
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import yaml

from srcnn.config import (
    BenchmarkSource,
    Config,
    DataConfig,
    DatasetSource,
    EvaluationConfig,
    LossConfig,
    ModelConfig,
    OptimizerConfig,
    TrainingConfig,
    load_config,
)

TRAIN = DatasetSource("org/train")
BENCHMARK = BenchmarkSource("org/test")


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_config_round_trips_published_recipes(scale: int, tmp_path: Path) -> None:
    """Round-trip each published recipe through YAML with paper defaults.

    Args:
        scale (int): Upscaling factor under test.
        tmp_path (Path): Temporary directory for this test.
    """
    config = load_config(f"srcnn-x{scale}")
    assert config.name == f"srcnn-x{scale}"
    assert config.model.scale == scale and config.model.channels == 64 and config.model.mapping_channels == 32
    assert config.data.train.dataset == "ChangyuLiu/T91"
    assert config.data.train.split == "train" and config.data.train.revision
    assert config.data.patch_size == 33 and config.data.patch_stride == 14 and config.data.batch_size == 16
    assert config.data.prefetch_factor == 2 and config.data.validation_batch_size == 8
    assert [src.expected_count for src in config.evaluation.benchmarks] == [5, 14, 200]
    assert all(src.degradation == "bicubic" for src in config.evaluation.benchmarks)
    assert [source.name for source in config.evaluation.benchmarks] == ["Set5", "Set14", "BSD200"]
    assert all(src.split == "test" and src.revision for src in config.evaluation.benchmarks)
    assert config.optimizer == OptimizerConfig(1e-4, 0.9, 0.0, nesterov=False, reconstruction_lr_scale=0.1)
    assert config.optimizer.milestones == () and config.optimizer.gamma == 0.1
    assert config.loss == LossConfig(1.0)
    assert config.train.ema_decay is None and not config.train.ema_buffers
    assert config.evaluation.selection_metric == "psnr"
    processed_per_epoch = (22092 // config.data.batch_size) * config.data.batch_size
    assert (config.train.epochs - 1) * processed_per_epoch < 800_000_000 <= config.train.epochs * processed_per_epoch
    saved = Path(tmp_path, "recipe.yaml")
    saved.write_text(yaml.safe_dump(asdict(config)))
    assert load_config(saved) == config
    assert load_config(config) is config


@pytest.mark.parametrize(
    "section,values",
    [
        (ModelConfig, {"scale": 5}),
        (ModelConfig, {"scale": 3.0}),
        (ModelConfig, {"channels": False}),
        (ModelConfig, {"mapping_channels": 0}),
        (ModelConfig, {"initial_weights": " "}),
        (DataConfig, {"train": TRAIN, "patch_size": 0}),
        (DataConfig, {"train": TRAIN, "batch_size": 0}),
        (DataConfig, {"train": TRAIN, "workers": -1}),
        (DataConfig, {"train": TRAIN, "prefetch_factor": 0}),
        (DataConfig, {"train": TRAIN, "validation_batch_size": False}),
        (DataConfig, {"train": TRAIN, "patch_stride": 0}),
        (DataConfig, {"train": TRAIN, "patch_stride": False}),
        (TrainingConfig, {"ema_buffers": "false"}),
        (TrainingConfig, {"ema_decay": 1}),
        (TrainingConfig, {"ema_decay": False}),
        (TrainingConfig, {"seed": -1}),
        (TrainingConfig, {"epochs": 0}),
        (OptimizerConfig, {"lr": -1}),
        (OptimizerConfig, {"lr": False}),
        (OptimizerConfig, {"momentum": 1}),
        (OptimizerConfig, {"weight_decay": -1}),
        (OptimizerConfig, {"reconstruction_lr_scale": 0}),
        (OptimizerConfig, {"nesterov": True, "momentum": 0}),
        (OptimizerConfig, {"lr": float("nan")}),
        (OptimizerConfig, {"milestones": (-2,)}),
        (OptimizerConfig, {"milestones": (0,)}),
        (OptimizerConfig, {"milestones": (2, 1)}),
        (OptimizerConfig, {"milestones": (1, 1)}),
        (OptimizerConfig, {"milestones": (1.0,)}),
        (OptimizerConfig, {"gamma": 0}),
        (OptimizerConfig, {"gamma": float("nan")}),
        (LossConfig, {"pixel": 0}),
        (LossConfig, {"pixel": -1}),
        (LossConfig, {"pixel": False}),
        (LossConfig, {"pixel": float("nan")}),
        (EvaluationConfig, {"benchmarks": ()}),
        (EvaluationConfig, {"benchmarks": (BENCHMARK,), "selection_metric": "unknown"}),
        (EvaluationConfig, {"benchmarks": (BenchmarkSource("a/Set5"), BenchmarkSource("b/set5"))}),
        (EvaluationConfig, {"benchmarks": (BENCHMARK,), "y_only": 1}),
    ],
)
def test_config_section_rejects_invalid_values(section: type, values: dict) -> None:
    """Reject invalid field values at configuration-section construction.

    Args:
        section (type): Configuration class to validate.
        values (dict): Invalid configuration arguments.
    """
    with pytest.raises(ValueError):
        section(**values)


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_config_allows_paper_size_patch_for_every_scale(scale: int) -> None:
    """Allow the paper's 33-pixel sub-image for every supported scale.

    Args:
        scale (int): Upscaling factor under test.
    """
    config = Config(data=DataConfig(TRAIN, patch_size=33), evaluation=EvaluationConfig((BENCHMARK,)), model=ModelConfig(scale=scale))
    assert config.data.patch_size == 33 and config.model.scale == scale


@pytest.mark.parametrize(
    "bad",
    [
        "evaluation: {benchmarks: [{dataset: a, expected_count: 0}]}",
        "evaluation: {benchmarks: [{dataset: a, degradation: ''}]}",
        "optimizer: {lr: -1}",
        "data: {train: {dataset: x, split: null}}",
        "train: 5",
        "model: {scal: 4}",
        "data: {}",
        "evaluation: {}",
    ],
)
def test_load_config_rejects_invalid_yaml(tmp_path: Path, bad: str) -> None:
    """Wrap malformed recipe fields and unknown keys as ValueError.

    Args:
        tmp_path (Path): Temporary directory for this test.
        bad (str): Invalid YAML content.
    """
    path = Path(tmp_path, "bad.yaml")
    values = asdict(load_config("srcnn-x2"))
    values.update(yaml.safe_load(bad))
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="Invalid recipe"):
        load_config(path)


def test_config_round_trips_learning_rate_milestones(tmp_path: Path) -> None:
    """Round-trip a custom learning-rate milestone schedule.

    Args:
        tmp_path (Path): Temporary directory for this test.
    """
    base = load_config("srcnn-x2")
    cfg = replace(base, optimizer=replace(base.optimizer, milestones=(10, 20), gamma=0.5))
    path = Path(tmp_path, "schedule.yaml")
    path.write_text(yaml.safe_dump(asdict(cfg)))
    assert load_config(path) == cfg


def test_resume_settings_require_matching_benchmarks(sample_config: Config) -> None:
    """Keep selection inputs in resume settings but allow loader tuning.

    Args:
        sample_config (Config): Small training recipe with local test data.
    """
    settings = sample_config.build_resume_settings()
    loader_data = replace(sample_config.data, workers=3, prefetch_factor=4, validation_batch_size=1)
    assert settings != replace(sample_config, evaluation=EvaluationConfig((BENCHMARK,))).build_resume_settings()
    assert settings == replace(sample_config, data=loader_data).build_resume_settings()
    assert settings != replace(sample_config, optimizer=OptimizerConfig(lr=1e-3)).build_resume_settings()
