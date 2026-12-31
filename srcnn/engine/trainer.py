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
import math
import random
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.optim import SGD, Optimizer
from torch.optim.lr_scheduler import MultiStepLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, DistributedSampler

from srcnn.config import TRAIN_DIR, Config, ModelConfig, load_config
from srcnn.data.dataset import TrainingDataset, build_training_data
from srcnn.metrics.quality import EvaluationResult
from srcnn.models.networks import SRCNN
from srcnn.utils.checkpoint import TrainingProgress, TrainingRecords, load_checkpoint, load_weights, save_checkpoint, save_weights
from srcnn.utils.image import bicubic_preupsample, bicubic_resize, bicubic_upsample, rgb_to_y

from .evaluator import evaluate_batches
from .runtime import TrainingContext, build_epoch_record, log_epoch_metrics, save_run_metadata, training_context


class Trainer:
    """Manage optimization, validation and checkpoints for one experiment.

    Attributes:
        config (Config): Validated recipe for this run.
        device (torch.device): Device holding the network and input batches.
        generator (SRCNN): Live network updated by the generator optimizer.
        eval_generator (SRCNN): Averaged or live generator used for validation and export.
        ema (AveragedModel | None): Smoothed generator used for validation and export.
        progress (TrainingProgress): Batch counts, accepted updates and validation history.
    """

    def __init__(self, config: Config, context: TrainingContext, resume: Path | None = None, *, metadata: dict | None = None) -> None:
        """Initialize the network and optimizer required by the recipe.

        Args:
            config (Config): Model, optimization and evaluation settings.
            context (TrainingContext): Device and distributed process identity.
            resume (Path | None): Full checkpoint to restore in place of initial weights.
            metadata (dict | None): Training and benchmark snapshot identities
                saved with the checkpoint and compared on resume.

        Raises:
            ValueError: If the supplied checkpoint does not match the current experiment.
        """
        self.config = config
        self.context = context
        self.device = context.device
        model, training = config.model, config.train
        self.use_cuda = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=self.use_cuda)
        self.updated_optimizers: set[Optimizer] = set()
        self.optimizer_steps: dict[Optimizer, int] = {}
        self.schedulers: list[MultiStepLR] = []
        self.components: dict[str, nn.Module | Optimizer | MultiStepLR | torch.amp.GradScaler] = {"scaler": self.scaler}
        self.generator = _build_generator(model, resume)
        self.generator_optimizer, self.generator_forward = self._prepare_model("generator", self.generator)
        self.ema = None
        if training.ema_decay is not None:
            self.ema = AveragedModel(self.generator, multi_avg_fn=get_ema_multi_avg_fn(training.ema_decay), use_buffers=training.ema_buffers)
            self.components["ema"] = self.ema
        self.eval_generator = self.generator if self.ema is None else cast(SRCNN, self.ema.module)
        self.settings = {
            **config.build_resume_settings(),
            "dataset": metadata,
            "world_size": self.context.world_size,
            "device_type": self.device.type,
        }
        if resume:
            self.progress, self.records = load_checkpoint(resume, self.components, self.settings, rank=context.rank)
            self.optimizer_steps[self.generator_optimizer] = self.progress.generator_updates
        else:
            self.progress, self.records = TrainingProgress(), TrainingRecords()

    def train_batch(self, lr: torch.Tensor, gt: torch.Tensor) -> dict[str, torch.Tensor]:
        """Optimize the reconstruction objective and update the gradient scaler once per batch.

        Args:
            lr (torch.Tensor): Low-resolution RGB inputs in NCHW layout on the training device.
                Inputs may also already be pre-upsampled to the target size.
            gt (torch.Tensor): Aligned high-resolution RGB targets in the same layout.

        Returns:
            dict[str, torch.Tensor]: Detached scalar losses for the active objective.
        """
        if self.use_cuda:
            lr = lr.contiguous(memory_format=torch.channels_last)
            gt = gt.contiguous(memory_format=torch.channels_last)
        _, losses = self._train_generator(lr, gt)
        self._update_training_state()
        return {name: value.detach() for name, value in losses.items()}

    def train_epoch(self, training: DataLoader, log: Callable[[str, float, int], None] | None) -> None:
        """Train one shuffled epoch using deterministic crops.

        Args:
            training (DataLoader): Rank-local batches of high-resolution patches.
            log (Callable[[str, float, int], None] | None): Scalar logger on the primary rank.

        Raises:
            RuntimeError: If the generator did not complete an update.
        """
        training_config = self.config.train
        epoch = self.progress.epoch
        cast(DistributedSampler, training.sampler).set_epoch(epoch)
        cast(TrainingDataset, training.dataset).epoch.fill_(epoch)
        self.updated_optimizers.clear()
        self.generator.train()
        if self.use_cuda:
            torch.backends.cudnn.benchmark = True
        for index, batch in enumerate(training):
            gt = batch["gt"].to(self.device, non_blocking=True).float().div_(255)
            lr = bicubic_preupsample(gt, self.config.model.scale)
            losses = self.train_batch(lr, gt)
            if self.progress.step == 1 or self.progress.step % training_config.log_interval == 0:
                values = torch.stack(list(losses.values()))
                if self.context.distributed:
                    dist.all_reduce(values)
                    values.div_(self.context.world_size)
                if log is not None:
                    scalars = dict(zip(losses, values.tolist(), strict=True))
                    for name, value in scalars.items():
                        log(f"train/{name}", value, self.progress.step)
                    print(f"Epoch {epoch + 1}/{training_config.epochs} batch {index + 1}/{len(training)} loss {scalars['generator']:.6f}")
        if self.generator_optimizer not in self.updated_optimizers:
            raise RuntimeError("No generator updates completed in this epoch")
        for scheduler in self.schedulers:
            if scheduler.optimizer in self.updated_optimizers:
                scheduler.step()

    def fit(self, training: DataLoader, validation: dict[str, list[dict]], run: Path) -> None:
        """Train through the target epoch and export the final network.

        Args:
            training (DataLoader): Shuffled uint8 RGB target patches.
            validation (dict[str, list[dict]]): Cached batches for this rank, grouped by benchmark.
            run (Path): Directory for logs, checkpoints and exported weights.

        Raises:
            RuntimeError: If an entire epoch completes without a generator update.
        """
        training_config = self.config.train
        with ExitStack() as stack:
            if self.use_cuda:
                stack.callback(setattr, torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
            report = training_writer = None
            if self.context.is_main_process:
                from torch.utils.tensorboard import SummaryWriter

                # Training uses batch steps while validation uses epochs. Purge each timeline independently.
                logs = Path(run, "tensorboard")
                training_writer = stack.enter_context(SummaryWriter(str(Path(logs, "train")), purge_step=self.progress.step + 1))
                writer = stack.enter_context(SummaryWriter(str(logs), purge_step=self.progress.epoch or None))
                report = partial(log_epoch_metrics, add_scalar=writer.add_scalar)
                if self.records.rows:
                    report(self.records.rows[-1])
            executor = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="srcnn-save"))
            pending = None
            while self.progress.epoch < training_config.epochs:
                self.train_epoch(training, training_writer.add_scalar if training_writer else None)
                metrics = self._validate(validation)
                if pending is not None:
                    pending.result()
                pending = self._save_epoch_checkpoint(run, metrics, executor, report=report)
            if pending is not None:
                pending.result()
        if self.context.is_main_process:
            save_weights(Path(run, "generator.pt"), self.eval_generator)

    def _prepare_model(self, name: str, model: SRCNN) -> tuple[SGD, nn.Module]:
        """Prepare a trainable network and register its checkpoint state.

        Args:
            name (str): Component name used for the model and optimizer.
            model (SRCNN): Raw model shared by the optimizer and checkpoints.

        Returns:
            tuple[SGD, nn.Module]: Optimizer and the training-only forward module.
        """
        settings = self.config.optimizer
        model.to(self.device)
        if self.use_cuda:
            model.to(memory_format=torch.channels_last)
        # Validation, EMA and portable weights always use the unwrapped model.
        forward = cast(nn.Module, model)
        if self.context.distributed:
            devices = [torch.cuda.current_device()] if self.use_cuda else None
            forward = DistributedDataParallel(forward, device_ids=devices, gradient_as_bucket_view=True)
        param_groups: list[dict[str, Any]] = [
            {"params": model.features.parameters()},
            {"params": model.map.parameters()},
            {"params": model.reconstruction.parameters(), "lr": settings.lr * settings.reconstruction_lr_scale},
        ]
        optimizer = SGD(param_groups, lr=settings.lr, momentum=settings.momentum, weight_decay=settings.weight_decay, nesterov=settings.nesterov)
        self.optimizer_steps[optimizer] = 0
        optimizer.register_step_post_hook(lambda opt, *_: self.optimizer_steps.__setitem__(opt, self.optimizer_steps.get(opt, 0) + 1))
        self.components[name] = model
        self.components[f"{name}_optimizer"] = optimizer
        if settings.milestones:
            scheduler = MultiStepLR(optimizer, list(settings.milestones), gamma=settings.gamma)
            self.schedulers.append(scheduler)
            self.components[f"{name}_scheduler"] = scheduler
        return optimizer, forward

    def _optimize(self, loss: torch.Tensor, optimizer: SGD) -> None:
        """Clear gradients and request one scaled optimizer step.

        Args:
            loss (torch.Tensor): Differentiable scalar objective.
            optimizer (SGD): Optimizer whose parameters receive the gradients.
        """
        optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(optimizer)

    def _update_training_state(self) -> None:
        """Advance the scaler and count only optimizer steps that took effect."""
        self.scaler.update()
        self.progress.step += 1
        count = self.optimizer_steps.get(self.generator_optimizer, 0)
        if count > self.progress.generator_updates:
            self.progress.generator_updates = count
            if self.ema is not None:
                self.ema.update_parameters(self.generator)
            self.updated_optimizers.add(self.generator_optimizer)

    def _prepare_luma(self, lr: torch.Tensor, gt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-upsample low-resolution inputs and convert both sides to luminance.

        Args:
            lr (torch.Tensor): Low-resolution RGB or luminance batch in NCHW layout.
                Inputs may already be pre-upsampled to the target size or have
                ceil(target / scale) spatial dimensions.
            gt (torch.Tensor): High-resolution RGB or luminance target batch.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Pre-upsampled luminance input and target luminance.

        Raises:
            ValueError: If the spatial sizes do not match the configured scale.
        """
        if lr.ndim != 4 or gt.ndim != 4:
            raise ValueError("Expected low-resolution and target batches in NCHW layout")
        scale = self.config.model.scale
        if lr.shape[-2:] == gt.shape[-2:]:
            upsampled = lr.float()
        elif (math.ceil(gt.shape[-2] / scale), math.ceil(gt.shape[-1] / scale)) == tuple(lr.shape[-2:]):
            upsampled = bicubic_resize(lr.float(), (gt.shape[-2], gt.shape[-1]))
        elif lr.shape[-2] * scale == gt.shape[-2] and lr.shape[-1] * scale == gt.shape[-1]:
            upsampled = bicubic_upsample(lr.float(), scale)
        else:
            raise ValueError("Low-resolution inputs must be 1/scale of ground truth")
        lr_y = upsampled if upsampled.size(1) == 1 else rgb_to_y(upsampled)
        gt_float = gt.float()
        gt_y = gt_float if gt_float.size(1) == 1 else rgb_to_y(gt_float)
        return lr_y, gt_y

    def _train_generator(self, lr: torch.Tensor, gt: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Optimize the generator with MSE on the central valid luminance region.

        Args:
            lr (torch.Tensor): Low-resolution RGB or luminance input batch.
            gt (torch.Tensor): Matching high-resolution target batch.

        Returns:
            tuple[torch.Tensor, dict[str, torch.Tensor]]: Generated luminance and scalar loss terms.
        """
        lr_y, gt_y = self._prepare_luma(lr, gt)
        radius = self.generator.receptive_field_radius
        if lr_y.shape[-2] > 2 * radius and lr_y.shape[-1] > 2 * radius:
            target_y = gt_y[..., radius:-radius, radius:-radius]
        else:
            # Tiny test patches cannot produce an unpadded response; keep the loss defined.
            target_y = gt_y
        with torch.autocast(self.device.type, enabled=self.use_cuda):
            sr = self.generator_forward(lr_y)
            if target_y.shape[-2:] != sr.shape[-2:]:
                sr = sr[..., radius:-radius, radius:-radius]
            loss = self.config.loss.pixel * F.mse_loss(sr, target_y)
            losses = {"pixel": loss, "generator": loss}
        self._optimize(loss, self.generator_optimizer)
        return sr, losses

    def _save_epoch_checkpoint(
        self,
        run: Path,
        metrics: EvaluationResult,
        executor: ThreadPoolExecutor,
        report: Callable[[dict], None] | None = None,
    ) -> Future[None] | None:
        """Record common validation results and publish the epoch's artifacts.

        Args:
            run (Path): Experiment directory for portable weights and the full checkpoint.
            metrics (EvaluationResult): Scores and counts for all benchmarks and their equal-weight means.
            executor (ThreadPoolExecutor): Single background checkpoint writer.
            report (Callable[[dict], None] | None): Log one row after the checkpoint is durable.

        Returns:
            Future[None] | None: Write to await on rank zero before saving another epoch.
        """
        improved = self.progress.finish_epoch(**metrics["mean"])
        if self.context.is_main_process:
            self.records.rows.append(build_epoch_record(self.progress, metrics))
        return save_checkpoint(
            Path(run, "last.pt"),
            self.progress,
            self.components,
            settings=self.settings,
            executor=executor,
            rank=self.context.rank,
            records=self.records,
            improved=improved,
            report=report,
        )

    def _validate(self, validation: dict[str, list[dict]]) -> EvaluationResult:
        """Synchronize exported buffers and score all validation shards.

        Args:
            validation (dict[str, list[dict]]): Local benchmark batches indexed by dataset name.

        Returns:
            EvaluationResult: Global scores after reducing distributed totals.
        """
        # Avoid tuning cuDNN for each benchmark image shape.
        if self.use_cuda:
            torch.backends.cudnn.benchmark = False
        # Local BatchNorm updates can differ. All shards must score the same exported network.
        if self.context.distributed:
            for network in (self.generator, self.ema):
                if network is None:
                    continue
                for buffer in network.buffers():
                    if buffer.device.type == self.device.type:
                        dist.broadcast(buffer, src=0)
        return evaluate_batches(self.eval_generator, validation, self.config, device=self.device, distributed=self.context.distributed)


def _build_generator(model: ModelConfig, resume: Path | None) -> SRCNN:
    """Construct a fresh SRCNN or initialize it from matching standalone weights.

    Args:
        model (ModelConfig): Architecture and optional starting weights.
        resume (Path | None): Checkpoint supplying the parameters when resuming.

    Returns:
        SRCNN: Trainable network with the configured architecture.

    Raises:
        ValueError: If the starting model has a different architecture.
    """
    architecture = {"scale": model.scale, "channels": model.channels, "mapping_channels": model.mapping_channels}
    if resume or not model.initial_weights:
        return SRCNN(**architecture)
    generator = cast(SRCNN, load_weights(Path(model.initial_weights)))
    if generator.architecture != architecture:
        raise ValueError("Initial generator architecture does not match the recipe")
    return generator.train()


def train(
    config: Config | str | Path,
    *,
    device: str = "auto",
    output: str | Path = TRAIN_DIR,
    resume: str | Path | None = None,
    initial_weights: str | Path | None = None,
) -> Path:
    """Start a new experiment or resume from an epoch boundary.

    Each configured benchmark contributes equally to checkpoint selection.

    Args:
        config (Config | str | Path): Validated recipe or path to a YAML file.
        device (str): CPU, CUDA device or automatic device selection.
        output (str | Path): Parent directory for new experiments.
        resume (str | Path | None): Full training checkpoint. A resumed run
            continues in the checkpoint directory and ignores the output argument.
        initial_weights (str | Path | None): Override the initial generator for a fresh run.

    Returns:
        Path: Run directory containing the metrics, checkpoints and exported weights.

    Raises:
        ValueError: If the recipe or snapshot is invalid, the checkpoint is
            incompatible or the target epoch has already been reached.
        RuntimeError: If an epoch finishes without a generator update.
    """
    recipe = load_config(config)
    if initial_weights is not None:
        if resume:
            raise ValueError("Choose either resume or initial_weights")
        recipe = replace(recipe, model=replace(recipe.model, initial_weights=str(initial_weights)))
    with training_context(device) as context:
        seed = recipe.train.seed + context.rank
        random.seed(seed)
        torch.manual_seed(seed)
        training, validation, metadata = build_training_data(recipe, context.device, rank=context.rank, world_size=context.world_size)
        checkpoint = Path(resume) if resume else None
        trainer = Trainer(recipe, context, checkpoint, metadata=metadata)
        if trainer.progress.epoch >= recipe.train.epochs:
            raise ValueError("Set train.epochs higher than the completed epoch to resume")
        run = checkpoint.parent if checkpoint else Path(output, recipe.name, datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        if context.distributed:
            paths = [str(run)]
            dist.broadcast_object_list(paths, src=0)
            run = Path(paths[0])
        if context.is_main_process:
            if checkpoint:
                trainer.records.save_artifacts(run, recipe.evaluation.selection_metric)
            else:
                run.mkdir(parents=True)
            save_run_metadata(run, recipe, context, metadata=metadata, backend="eager", epoch=trainer.progress.epoch)
        trainer.fit(training, validation, run)
        if context.distributed:
            dist.barrier()
        return run
