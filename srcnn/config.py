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
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

import yaml

SUPPORTED_SCALES = (2, 3, 4)
PRETRAINED_DIR = Path("results", "pretrained_models")
TRAIN_DIR = Path("results", "train")


def _validate_int(name: str, value: int, minimum: int = 1) -> None:
    """Require an integer in range and reject booleans.

    Args:
        name (str): Configuration field to report.
        value (int): Field value to check.
        minimum (int): Inclusive lower bound.

    Raises:
        ValueError: If the value is not an integer or is below the minimum.
    """
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def validate_scale(scale: int) -> None:
    """Check a super-resolution factor before building a model or resizing.

    Args:
        scale (int): Requested integer magnification.

    Raises:
        ValueError: If the scale is unsupported.
    """
    if type(scale) is not int or scale not in SUPPORTED_SCALES:
        raise ValueError(f"scale must be one of {SUPPORTED_SCALES}")


@dataclass(frozen=True)
class DatasetSource:
    """Identify one Parquet split on the Hub or in a local snapshot.

    Attributes:
        dataset (str): Hub repository ID or path to a local snapshot directory.
        split (str): Split prefix used in the Parquet filenames.
        revision (str | None): Hub commit, tag or branch. Leave unset for local snapshots.
    """

    dataset: str
    split: str = "test"
    revision: str | None = None

    def __post_init__(self) -> None:
        """Validate the source fields before resolving any files.

        Raises:
            ValueError: If the dataset, split or optional revision is invalid.
        """
        if not isinstance(self.dataset, str) or not self.dataset.strip() or Path(self.dataset).name in ("", ".."):
            raise ValueError("Expected a named dataset or snapshot")
        if not isinstance(self.split, str) or not self.split.replace("_", "").isalnum():
            raise ValueError("Invalid dataset split")
        if self.revision is not None and (not isinstance(self.revision, str) or not self.revision.strip()):
            raise ValueError("Invalid dataset revision")

    @property
    def name(self) -> str:
        """The repository or directory basename used in evaluation reports.

        Returns:
            str: Name used in reports and saved runs.
        """
        return Path(self.dataset).name


@dataclass(frozen=True)
class BenchmarkSource(DatasetSource):
    """Define the checks applied to one paired evaluation split.

    Attributes:
        degradation: Required degradation label for each selected pair.
        expected_count: Required number of pairs at the chosen scale, if specified.
    """

    degradation: str = "bicubic"
    expected_count: int | None = None

    def __post_init__(self) -> None:
        """Validate the split identity and per-scale requirements.

        Raises:
            ValueError: If the degradation or pair count is invalid.
        """
        super().__post_init__()
        if not isinstance(self.degradation, str) or not self.degradation.strip():
            raise ValueError("Expected a degradation label")
        if self.expected_count is not None:
            _validate_int("expected_count", self.expected_count)


@dataclass(frozen=True)
class ModelConfig:
    """Define the SRCNN architecture and its initialization.

    Attributes:
        scale (int): Integer upscaling factor of 2, 3 or 4.
        channels (int): Feature width of the first convolution.
        mapping_channels (int): Feature width of the second convolution.
        initial_weights (str | None): Standalone weights for a fresh run.
    """

    scale: int = 2
    channels: int = 64
    mapping_channels: int = 32
    initial_weights: str | None = None

    def __post_init__(self) -> None:
        """Validate the scale, network widths and optional starting weights."""
        validate_scale(self.scale)
        _validate_int("channels", self.channels)
        _validate_int("mapping_channels", self.mapping_channels)
        if self.initial_weights is not None and (not isinstance(self.initial_weights, str) or not self.initial_weights.strip()):
            raise ValueError("Invalid initial_weights")


@dataclass(frozen=True)
class DataConfig:
    """Configure crop sampling, loader workers and batch sizes.

    Attributes:
        train (DatasetSource): Snapshot containing embedded high-resolution images.
        patch_size (int): Side length of each training target in high-resolution pixels.
        batch_size (int): Global training batch size shared across all ranks.
        workers (int): Loader workers per rank. Zero loads samples in the main process.
        prefetch_factor (int): Number of training batches queued per worker.
        validation_batch_size (int): Maximum number of equal-size validation pairs per rank and batch.
        patch_stride (int | None): Extract every stride-aligned sub-image when set; otherwise sample random crops.
    """

    train: DatasetSource
    patch_size: int = 33
    batch_size: int = 16
    workers: int = 4
    prefetch_factor: int = 2
    validation_batch_size: int = 8
    patch_stride: int | None = None

    def __post_init__(self) -> None:
        """Validate the training source, patch dimensions and loader settings."""
        if not isinstance(self.train, DatasetSource):
            raise ValueError("Provide a training source")
        _validate_int("patch_size", self.patch_size)
        _validate_int("batch_size", self.batch_size)
        _validate_int("workers", self.workers, minimum=0)
        _validate_int("prefetch_factor", self.prefetch_factor)
        _validate_int("validation_batch_size", self.validation_batch_size)
        if self.patch_stride is not None:
            _validate_int("patch_stride", self.patch_stride)


@dataclass(frozen=True)
class TrainingConfig:
    """Configure the training schedule and averaging.

    Attributes:
        epochs (int): Target total number of epochs, including those already completed.
        seed (int): Seed for Python and PyTorch random number generators.
        ema_decay (float | None): Exponential moving average decay. None disables averaging.
        ema_buffers (bool): Average model buffers with the parameters. False copies the live buffers.
        log_interval (int): Number of batches between training loss reports.
    """

    epochs: int = 100
    seed: int = 0
    ema_decay: float | None = 0.999
    ema_buffers: bool = False
    log_interval: int = 100

    def __post_init__(self) -> None:
        """Validate epoch counts, logging frequency and EMA settings."""
        _validate_int("epochs", self.epochs)
        _validate_int("seed", self.seed, minimum=0)
        _validate_int("log_interval", self.log_interval)
        if self.ema_decay is not None and (type(self.ema_decay) not in (int, float) or not isfinite(self.ema_decay) or not 0 <= self.ema_decay < 1):
            raise ValueError("ema_decay must be in [0, 1) or null")
        if type(self.ema_buffers) is not bool:
            raise ValueError("ema_buffers must be true or false")


@dataclass(frozen=True)
class OptimizerConfig:
    """Configure SGD and its lower learning rate for the reconstruction layer.

    Attributes:
        lr (float): Learning rate for the feature extraction and mapping layers.
        momentum (float): Momentum used by SGD.
        weight_decay (float): Optional L2 penalty. The paper uses 0.
        nesterov (bool): Whether SGD uses Nesterov momentum.
        reconstruction_lr_scale (float): Multiplier applied to lr for the reconstruction layer.
        milestones (tuple[int, ...]): Epochs at which to multiply the learning rate by gamma.
        gamma (float): Learning rate multiplier at each milestone.
    """

    lr: float = 1e-4
    momentum: float = 0.9
    weight_decay: float = 0.0
    nesterov: bool = False
    reconstruction_lr_scale: float = 0.1
    milestones: tuple[int, ...] = ()
    gamma: float = 0.1

    def __post_init__(self) -> None:
        """Require finite SGD parameters and a valid layer learning rate multiplier."""
        for name, value in (
            ("lr", self.lr),
            ("momentum", self.momentum),
            ("weight_decay", self.weight_decay),
            ("reconstruction_lr_scale", self.reconstruction_lr_scale),
            ("gamma", self.gamma),
        ):
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"Invalid {name}")
        if self.lr <= 0 or not 0 <= self.momentum < 1 or self.weight_decay < 0 or self.reconstruction_lr_scale <= 0 or self.gamma <= 0:
            raise ValueError("Invalid optimizer parameters")
        if type(self.nesterov) is not bool or (self.nesterov and self.momentum == 0):
            raise ValueError("nesterov requires a positive momentum")
        previous = 0
        for epoch in self.milestones:
            _validate_int("milestones", epoch)
            if epoch <= previous:
                raise ValueError("milestones must be strictly increasing positive integers")
            previous = epoch


@dataclass(frozen=True)
class LossConfig:
    """Weight the pixel reconstruction objective.

    Attributes:
        pixel (float): Weight of the mean squared luminance reconstruction error.
    """

    pixel: float = 1.0

    def __post_init__(self) -> None:
        """Require a finite, positive pixel loss coefficient."""
        if type(self.pixel) not in (int, float) or not isfinite(self.pixel) or self.pixel <= 0:
            raise ValueError("Invalid pixel")


@dataclass(frozen=True)
class EvaluationConfig:
    """Configure the shared benchmarks for validation and standalone evaluation.

    Attributes:
        benchmarks (tuple[BenchmarkSource, ...]): Paired snapshots with equal weight in selection and evaluation.
        selection_metric (str): Maximize PSNR or SSIM when selecting the best generator.
        y_only (bool): Compute PSNR and SSIM on BT.601 luminance when true and RGB otherwise.
    """

    benchmarks: tuple[BenchmarkSource, ...]
    selection_metric: str = "psnr"
    y_only: bool = True

    def __post_init__(self) -> None:
        """Validate benchmark identities, metric selection and color mode."""
        if not self.benchmarks or not all(isinstance(source, BenchmarkSource) for source in self.benchmarks):
            raise ValueError("Provide at least one benchmark")
        if len({source.name.casefold() for source in self.benchmarks}) != len(self.benchmarks):
            raise ValueError("Benchmarks must have unique names")
        if self.selection_metric not in ("psnr", "ssim"):
            raise ValueError("selection_metric must be psnr or ssim")
        if type(self.y_only) is not bool:
            raise ValueError("y_only must be true or false")


@dataclass(frozen=True)
class Config:
    """Combine validated settings for one SRCNN training or evaluation recipe.

    Attributes:
        model (ModelConfig): Architecture and initialization.
        data (DataConfig): Training source, patch sampling and batching.
        train (TrainingConfig): Runtime settings and target epoch.
        optimizer (OptimizerConfig): SGD and layer learning rate settings.
        loss (LossConfig): Pixel reconstruction loss weight.
        evaluation (EvaluationConfig): Checkpoint selection and benchmark settings.
    """

    data: DataConfig
    evaluation: EvaluationConfig
    model: ModelConfig = ModelConfig()
    train: TrainingConfig = TrainingConfig()
    optimizer: OptimizerConfig = OptimizerConfig()
    loss: LossConfig = LossConfig()

    @property
    def name(self) -> str:
        """The scale identifier shared by runs and exported weights.

        Returns:
            str: Name used in reports and saved runs.
        """
        return f"srcnn-x{self.model.scale}"

    def build_resume_settings(self) -> dict:
        """Collect the settings that must match when resuming a run.

        Returns:
            dict: Recipe fields that affect the training state or checkpoint selection.
                The target epoch, logging, I/O settings and initial weights may change between invocations.
        """
        settings = asdict(self)
        for section, name in (
            ("model", "initial_weights"),
            ("train", "epochs"),
            ("train", "log_interval"),
            ("data", "workers"),
            ("data", "prefetch_factor"),
            ("data", "validation_batch_size"),
        ):
            del settings[section][name]
        return settings


def load_config(path: Config | str | Path) -> Config:
    """Load a nested YAML recipe or reuse an existing configuration.

    Args:
        path (Config | str | Path): Validated configuration, built-in recipe name or path to a YAML file.

    Returns:
        Config: Recipe with defaults applied and cross-section constraints checked.

    Raises:
        OSError: If the recipe cannot be read.
        yaml.YAMLError: If the file contains malformed YAML.
        ValueError: If the top level is not a mapping or a recipe field is unknown or invalid.
    """
    if isinstance(path, Config):
        return path
    recipe = Path(path)
    if not recipe.suffix and recipe.name == str(path) and not recipe.is_file():
        recipe = Path(__file__).with_name("configs") / f"{recipe.name}.yaml"
    values = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    try:
        data = values.pop("data")
        data["train"] = DatasetSource(**data["train"])
        evaluation = values.pop("evaluation")
        evaluation["benchmarks"] = tuple(BenchmarkSource(**item) for item in evaluation["benchmarks"])
        optimizer = values.pop("optimizer", {})
        if "milestones" in optimizer:
            optimizer["milestones"] = tuple(optimizer["milestones"])
        return Config(
            model=ModelConfig(**values.pop("model", {})),
            data=DataConfig(**data),
            train=TrainingConfig(**values.pop("train", {})),
            optimizer=OptimizerConfig(**optimizer),
            loss=LossConfig(**values.pop("loss", {})),
            evaluation=EvaluationConfig(**evaluation),
            **values,
        )
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError(f"Invalid recipe {path}: {error}") from error
