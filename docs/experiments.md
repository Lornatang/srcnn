# Running experiments

All relative paths resolve from your working directory. Use a built-in recipe by name
(for example, srcnn-x2) or a custom YAML path. The Config definition in srcnn/config.py
contains the complete field list and defaults.

## Inputs

Install .[train] for the full workflow or .[data] for PSNR and SSIM evaluation.
Recipes pin numbered Parquet snapshots. Hugging Face handles downloading and the local
Arrow cache. OpenCV decodes the embedded bytes for each requested sample.

| Source | Split | Revision | Columns | Role |
| --- | --- | --- | --- | --- |
| T91 | train | 210fc51fa382193caa765c33b88d318a8ff7389e | filename, image | Paper 91-image training set |
| Set5 | test | dc763738f41206a7f195831e50f0cf16a4abd051 | filename, scale, degradation, lr, gt | Validation and test benchmark (5 pairs) |
| Set14 | test | 8dda982e72f45629547286319c2d10c7fd393d53 | filename, scale, degradation, lr, gt | Validation and test benchmark (14 pairs) |
| BSD200 | test | 035a3366db83e71b5e079e48aa00bdc30eb0b790 | filename, scale, degradation, lr, gt | Validation and test benchmark (200 pairs) |

The reader expects image structs containing encoded bytes and plain filenames without
directory components. Point dataset at the repository or a local snapshot root. The
reader looks in its data/ subdirectory. The pinned snapshots have this layout:

```text
T91/data/train-00000-of-00003.parquet
T91/data/train-00001-of-00003.parquet
T91/data/train-00002-of-00003.parquet
Set5/data/test-00000-of-00001.parquet
Set14/data/test-00000-of-00001.parquet
BSD200/data/test-00000-of-00001.parquet
```

The filename contains the split, a zero-based five-digit index and the total shard
count. Even a single shard needs its index and count. Root-level files and names such
as data/test.parquet are unsupported. An incomplete sequence or mismatched count fails
before training.

The reader validates required columns, unique filenames within each scale and the
LR/GT dimensions. Supplied recipes require 5, 14 and 200 bicubic pairs for Set5,
Set14 and BSD200. Stored 2x, 3x, 4x and 8x pairs are available; SRCNN recipes select
2x, 3x or 4x. For another benchmark, set degradation to the label in its rows and
optionally provide a positive expected_count.

### Local snapshots

In a copy of a recipe, replace dataset entries with local snapshot directories and
remove revision. Keep the split names from the Parquet filenames.

```yaml
data:
  train:
    dataset: /data/T91
    split: train
  patch_size: 33
  patch_stride: 14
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
    - dataset: /data/Set14
      degradation: bicubic
      expected_count: 14
      split: test
    - dataset: /data/BSD200
      degradation: bicubic
      expected_count: 200
      split: test
```

Once snapshots are cached, set HF_HUB_OFFLINE=1 to reuse them offline.

### Training and validation

T91 contains 91 RGB originals. With `patch_size: 33` and `patch_stride: 14`, the
loader indexes every stride-aligned 33x33 sub-image once and shuffles all 22,092
windows each epoch. Each location is decoded on demand; the original orientation is
preserved. OpenCV decodes BGR; the loader converts it to RGB before batching. Workers
send uint8 targets.

When `patch_stride` is unset, training instead uses repeatable random 33x33 crops
determined by the seed, epoch and filename, extending short axes by repeat padding.

The training device converts each batch to float in [0, 1], downsamples with
antialiased bicubic filtering to `ceil(size / scale)`, then restores the exact original
height and width with bicubic interpolation. This mirrors the original MATLAB
training script and supports the paper's 33-pixel sub-images at every scale. Both
sides are converted to BT.601 luminance. The network receives one luminance channel
and predicts the high-resolution luminance sub-image.

MSE is computed only on the central valid region: the 9-5-5 stack has a receptive-field
radius of 8, so a 33x33 input scores the central 17x17 region. Same-padding layers make
this central crop equal to the unpadded convolution result while keeping full-size
inference available. The loss is evaluated on raw predictions before display clipping.

Validation during training and standalone evaluation both use Set5, Set14 and BSD200.
Each epoch evaluates all configured benchmark pairs, averages scores inside each
benchmark and then weights the three benchmark means equally.

## Recipes

| Section | Behavior |
| --- | --- |
| model | Set scale (2, 3 or 4), first-layer channels, second-layer channels and optional initial weights. |
| data | Set the T91 source, 33-pixel sub-image size, stride, batch sizes, workers and prefetch factor. |
| train | Set epochs, seed, logging interval, optional EMA decay and buffer policy. |
| optimizer | SGD uses lr, momentum, weight_decay (0 in the paper), nesterov, reconstruction_lr_scale, milestones and gamma. |
| loss | Set the pixel MSE weight on the central valid region. |
| evaluation | selection_metric selects best.pt; benchmarks lists the shared validation/evaluation datasets; y_only sets luminance evaluation. |

### Epoch budget

The paper reports 8e8 sub-image backpropagations. In PyTorch, one epoch processes
`(22,092 // 16) * 16 = 22,080` samples and `22,092 // 16 = 1,380` full batches with
`batch_size: 16` and `drop_last=True`. The recipes therefore set:

```text
ceil(8e8 / 22,080) = 36,232 epochs
```

The paper reports 24,800 sub-images for its T91 version; the pinned T91 snapshot yields
22,092 stride-14 windows, so epochs are derived from the actual PyTorch loader length.
The paper does not state a mini-batch size; the original Caffe solver used batch 128
and 15,000,000 iterations. The recipes keep batch 16 as the PyTorch project convention
and account for it in the epoch conversion above.

The reconstruction layer receives one tenth of the main learning rate, matching the
paper's 1e-4 / 1e-5 split. Weight decay is 0 and all filters initialize from
N(0, 0.001) with zero biases. Optional optimizer.milestones and gamma apply MultiStepLR
decay at epoch boundaries; bundled recipes leave milestones empty for a constant
learning rate. At a milestone, both parameter groups decay together. Compare the full
[paper-alignment notes](paper-alignment.md) before reproducing paper numbers.

### Training performance

| Field | Default | Meaning |
| --- | ---: | --- |
| data.patch_size | 33 | Side length of each training sub-image |
| data.patch_stride | 14 | Stride for deterministic T91 sub-image extraction |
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

At the end of each epoch, Set5, Set14 and BSD200 each contribute equally to the mean
PSNR and SSIM. SRCNN selects best.pt by the configured selection_metric (PSNR by
default) and tracks best_psnr.pt and best_ssim.pt independently. Because validation
and evaluation share the same benchmark list, use separate data or a new benchmark
when an independent test score is needed.

The paper does not use EMA, so the bundled recipes set train.ema_decay: null and
validate/export live weights. EMA from the srgan-style engine remains optional: set a
decay such as 0.999 to validate and export averaged parameters; train.ema_buffers
controls whether buffers are averaged when a model defines them.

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
| generator.pt | Final generator (live, or EMA when enabled), including its architecture |
| last.pt | Full state for the next epoch, including optimizer, scaler, optional EMA and random streams |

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
count, prefetch factor and validation batch size. The sub-image order is independent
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

## Model weights

Fetch a verified standalone generator into results/pretrained_models/:

```shell
srcnn download srcnn-x2
srcnn download all
```

The downloader retrieves the original T91 `.pth.tar` checkpoint from the legacy
[Google Drive folder](https://drive.google.com/drive/folders/17ju2HN7Y6pyPK2CC_AqnAfTOe9_3hCQ8),
verifies its SHA-256 digest against `srcnn/SHA256SUMS`, converts it to a standalone
`.pt` file and reuses an existing valid local copy.

| Model | Legacy checkpoint | Source SHA-256 |
| --- | --- | --- |
| `srcnn-x2` | `srcnn_x2-T91-7d6e0623.pth.tar` | `0a9140dd5637fde1ac5b508549bc8994d89920b62a7f433f4618a3f7dc2a0599` |
| `srcnn-x3` | `srcnn_x3-T91-919a959c.pth.tar` | `b60d8f4cfb5c3ca92745a49cd010218b72ae42acc109e470d8df22c36e71c868` |
| `srcnn-x4` | `srcnn_x4-T91-7c460643.pth.tar` | `7b1b855456fd7f524b73a0f23c6d1c62e0dbbfee0923b75d0605c3c46ccfd11a` |

## Legacy weights

The original scripts trained a state_dict checkpoint whose architecture widths were
fixed at 64 and 32. To convert a manually downloaded checkpoint before prediction or
evaluation, call the package helper:

```python
from pathlib import Path

from srcnn.utils.checkpoint import convert_legacy_checkpoint

convert_legacy_checkpoint(
    Path("legacy.pth.tar"),
    Path("results/pretrained_models/srcnn-x2.pt"),
    scale=2,
)
```

The scale is not encoded in a legacy state_dict, so pass the scale used by the old
run. Conversion validates the parameter names and shapes strictly.
