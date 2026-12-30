# Running experiments

All relative paths resolve from your working directory. Use a built-in recipe by name
(for example, srcnn-x2) or a custom YAML path. The Config definition in srcnn/config.py
contains the complete field list and defaults.

## Inputs

Install .[train] for the full workflow or .[data] for PSNR and SSIM evaluation.
Recipes pin numbered Parquet snapshots. Hugging Face handles downloading and the local
Arrow cache. OpenCV decodes the embedded bytes for each requested sample.

| Source | Split | Revision | Columns |
| --- | --- | --- | --- |
| ImageNet | validation | 2eeae33e131bf1db85641c447f20e2a5575480d1 | filename, image |
| Set5 | test | dc763738f41206a7f195831e50f0cf16a4abd051 | filename, scale, degradation, lr, gt |
| Set14 | test | 8dda982e72f45629547286319c2d10c7fd393d53 | filename, scale, degradation, lr, gt |
| BSD100 | test | fd7f0f514e6ca10583505ecafc6af7e74d4d6af0 | filename, scale, degradation, lr, gt |

The reader expects image structs containing encoded bytes and plain filenames without
directory components. Point dataset at the repository or a local snapshot root. The
reader looks in its data/ subdirectory. The pinned snapshots have this layout:

```text
ImageNet/data/validation-00000-of-00003.parquet
ImageNet/data/validation-00001-of-00003.parquet
ImageNet/data/validation-00002-of-00003.parquet
Set5/data/test-00000-of-00001.parquet
Set14/data/test-00000-of-00001.parquet
BSD100/data/test-00000-of-00001.parquet
```

The filename contains the split, a zero-based five-digit index and the total shard
count. Even a single shard needs its index and count. Root-level files and names such
as data/test.parquet are unsupported. An incomplete sequence or mismatched count fails
before training.

The reader validates required columns, unique filenames within each scale and the
LR/GT dimensions. The supplied recipes require 5, 14 and 100 bicubic pairs for Set5,
Set14 and BSD100. Stored 2x, 3x, 4x and 8x pairs are available; SRCNN recipes select
2x, 3x or 4x. For another benchmark, set degradation to the label in its rows and
optionally provide a positive expected_count.

### Local snapshots

In a copy of a recipe, replace dataset entries with local snapshot directories and
remove revision. Keep the split names from the Parquet filenames.

```yaml
data:
  train:
    dataset: /data/ImageNet
    split: validation
  patch_size: 96
  batch_size: 16
  workers: 4
  prefetch_factor: 2
  validation_batch_size: 8

optimizer:
  lr: 0.0001
  milestones: []
  gamma: 0.1

evaluation:
  selection_metric: psnr
  y_only: true
  benchmarks:
    - dataset: /data/Set5
      degradation: bicubic
      expected_count: 5
      split: test
```

Once snapshots are cached, set HF_HUB_OFFLINE=1 to reuse them offline.

### Training and validation

Each training crop is determined by the seed, epoch and filename. Crops preserve the
original orientation. Short axes are extended by repeating edge pixels. OpenCV decodes
BGR; the loader converts it to RGB before batching. Workers send uint8 targets.

The training device converts each batch to float in [0, 1], applies antialiased
bicubic downsampling with the configured scale, then upsamples the LR result back to
the target size. Both sides are converted to BT.601 luminance. The network receives
one luminance channel and predicts the high-resolution luminance patch. MSE is
computed on the raw network output, before display clipping.

Validation and standalone evaluation use the same stored LR and GT pairs at the
requested scale. Each epoch evaluates all configured benchmark pairs and averages
scores per dataset before weighting datasets equally.

## Recipes

| Section | Behavior |
| --- | --- |
| model | Set scale (2, 3 or 4), first-layer channels, second-layer channels and optional initial weights. |
| data | Set the source, patch size, batch sizes, workers and prefetch factor. Patch size must be divisible by scale. |
| train | Set epochs, seed, logging interval, EMA decay and buffer policy. |
| optimizer | SGD uses lr, momentum, weight_decay, nesterov, reconstruction_lr_scale, milestones and gamma. |
| loss | Set the pixel MSE weight. |
| evaluation | selection_metric selects best.pt; benchmarks lists validation datasets; y_only sets luminance evaluation. |

The bundled recipes use 100 epochs as a runnable baseline on the pinned ImageNet
split. Increase train.epochs for a longer run. Each epoch has floor(4891 / batch_size)
training batches with the default batch size of 16.

The reconstruction layer receives one tenth of the main learning rate, matching the
original paper's 1e-4 / 1e-5 split. Optional optimizer.milestones and gamma apply
MultiStepLR decay at epoch boundaries; the bundled recipes leave milestones empty
for a constant learning rate. At a milestone, both parameter groups decay together.

### Training performance

| Field | Default | Meaning |
| --- | ---: | --- |
| data.batch_size | 16 | Total number of patches per step across all processes |
| data.workers | 4 | Persistent loader processes per rank. Zero loads data in the training process |
| data.prefetch_factor | 2 | Batches queued by each worker when workers are active |
| data.validation_batch_size | 8 | Maximum equal-size validation pairs per rank and batch |
| train.log_interval | 100 | Log global step 1 and every multiple of this interval |

CUDA training uses pinned host batches, channels-last convolutions, mixed precision
with gradient scaling and cuDNN benchmarking. CPU training uses eager FP32.
Validation uses the unwrapped generator in FP32.

### Distributed training

Launch one process per GPU with torchrun:

```shell
torchrun --standalone --nproc-per-node=2 --module srcnn train --config srcnn-x2 --device cuda
```

CUDA ranks use NCCL and select their device from LOCAL_RANK. CPU ranks use Gloo.
The global batch size must be divisible by the process count. Only rank zero writes
logs and model files. Make the same inputs and resume path visible to every rank.

### Checkpoint selection

At the end of each epoch, every benchmark contributes equally to the mean PSNR and
SSIM. SRCNN selects best.pt by the configured selection_metric (PSNR by default) and
also tracks best_psnr.pt and best_ssim.pt independently. Use separate data for an
independent test of the selected checkpoint.

Use train.ema_decay: null to disable EMA. With EMA active, validation and generator
exports use averaged parameters. Set train.ema_buffers to true to include buffers
when a model defines them.

## Artifacts

Each fresh run creates results/train/<recipe-name>/<timestamp>/.

| File | Contents |
| --- | --- |
| config.yaml, environment.json | Original recipe and environment, including the Git revision when available |
| history.jsonl | One UTC timestamp, starting epoch, resolved configuration and environment per launch |
| data.json | Training and benchmark sources, splits, resolved revisions, shard hashes and image counts |
| metrics.csv, tensorboard/ | Epoch scores, optimizer update counts in CSV and training losses in TensorBoard |
| best.pt | Generator selected by the configured metric |
| best_psnr.pt, best_ssim.pt | Best generator for each measured metric |
| generator.pt | Final EMA or live generator, including its architecture |
| last.pt | Full state for the next epoch, including optimizer, scaler, EMA and random streams |

step counts processed batches. generator_updates counts successful optimizer steps,
which may differ when AMP skips an update. Standalone exports contain the network
kind, architecture and parameters. A single background writer commits the CPU
snapshot to last.pt by atomic replacement before updating best weights and CSV rows.
Allow extra host and disk space for these snapshots.

## Resume

Set train.epochs to the desired total, above the number of completed epochs.
A target at or below the completed epoch count leaves all run files unchanged.
Resuming after an interruption repeats any unfinished epoch. The checkpoint restores
the CSV and best weights, including a missing or partially written export.

The original recipe, environment and data manifest are preserved. Each accepted
launch appends to history.jsonl.

```shell
srcnn train --config results/train/srcnn-x2/RUN/config.yaml --resume results/train/srcnn-x2/RUN/last.pt
srcnn evaluate --config srcnn-x2 --weights results/train/srcnn-x2/RUN/best.pt
```

The checkpoint takes priority over model.initial_weights. Keep the device type and
process count the same. You may change the target epoch, logging interval, worker
count, prefetch factor and validation batch size. The crop sequence is independent
of worker scheduling. Resume checks the training source, validation benchmarks,
shard hashes and training settings.

## Evaluation protocol

1. Upsample the stored LR image to the stored GT size using bicubic interpolation.
2. Convert both images to BT.601 luminance and run one FP32 forward pass in evaluation mode.
3. Remove scale pixels from each edge of the SR and GT luminance images.
4. Compute PSNR on normalized floating-point Y values with an MSE offset of 1e-8.
5. For SSIM, round Y to 8-bit intensities and use a valid 11x11 Gaussian window with
   sigma 1.5. Compute local moments in float64 to preserve precision on flat patches.
6. Average each metric over every image in each benchmark, then average benchmark
   means with equal weight.

When y_only is false, predicted luminance is combined with chroma from the bicubic
upsampled input and PSNR/SSIM are computed over RGB channels.

## Legacy weights

The original scripts trained a state_dict checkpoint whose architecture widths were
fixed at 64 and 32. Convert it before prediction or evaluation:

```shell
python scripts/convert_legacy_weights.py --input legacy.pth.tar --output results/pretrained_models/srcnn-x2.pt --scale 2
```

The scale is not encoded in a legacy state_dict, so pass the scale used by the old
run. Conversion validates the parameter names and shapes strictly.
