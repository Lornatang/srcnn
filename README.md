# SRCNN

Train, evaluate and run SRCNN for single-image super-resolution in PyTorch.
The default model follows the final 9-5-5, 64-32 network from
[Image Super-Resolution Using Deep Convolutional Networks][paper]. It reconstructs
the BT.601 luminance channel after bicubic pre-upsampling. The same pipeline handles
2x, 3x and 4x magnification and preserves input chroma. See
[paper alignment](docs/paper-alignment.md) for the item-by-item audit and known deviations.

## Quick start

We recommend **Python 3.13**; the project supports Python 3.12 and 3.13.
The project pins PyTorch 2.16.0. Install the training and evaluation extras:

```shell
python -m pip install -e ".[train]"
srcnn train --config srcnn-x2
RUN=$(ls -dt results/train/srcnn-x2/* | head -1)
srcnn evaluate --config srcnn-x2 --weights "$RUN/best.pt"
srcnn predict --weights "$RUN/best.pt" --input assets/butterfly_lr.png --output results/butterfly-x2.png
```

The installation includes the `srcnn` command. You can also use `python -m srcnn`.
The bundled recipes use the paper-scale 36,232 epochs; lower `train.epochs` for a quick smoke run.
Prediction selects CUDA when available. Use `--device cpu` for the CPU or `--device cuda:1` to select a GPU.
Prediction uses FP16 on CUDA and FP32 on CPU. Evaluation stays in FP32.
A folder processes one image at a time by default. Use `--batch-size` to batch matching sizes,
or `--tile-size` to process a large image in overlapping regions.

```shell
srcnn predict --weights results/pretrained_models/srcnn-x2.pt --input images --output results/upscaled --batch-size 2
srcnn predict --weights results/pretrained_models/srcnn-x4.pt --input large.png --output results/large-x4.png --tile-size 128
```

Tiles include context on each edge. The automatic margin is 8 input pixels, matching the
9x9 -> 5x5 -> 5x5 receptive-field radius. A smaller `--tile-overlap` saves memory but may introduce seams.

| Input | Legacy SRCNN 2x sample |
| :---: | :---: |
| <img src="assets/butterfly_lr.png" width="180" alt="Low-resolution butterfly"> | <img src="assets/butterfly_sr.png" width="180" alt="Super-resolved butterfly"> |

## Model weights

Training exports standalone `.pt` files containing the architecture and parameters. Use `best.pt` for the
selected checkpoint or `generator.pt` for the final network (live weights, or EMA when enabled).

Legacy `.pth.tar` checkpoints from this repository's original training scripts can be converted:

```shell
python scripts/convert_legacy_weights.py \
  --input results/pretrained_models/srcnn_x2-T91-7d6e0623.pth.tar \
  --output results/pretrained_models/srcnn-x2.pt --scale 2
```

The original weights are available from the [Google Drive folder][legacy-weights] or
[Baidu Drive][legacy-weights-baidu] (password `llot`).

## Datasets

Training and evaluation read embedded images from numbered Parquet shards in Hugging Face Hub snapshots.
The first run downloads the required shards and builds a local Arrow cache. There is no image extraction step.
Each snapshot must place shards like `data/<split>-00000-of-00001.parquet` under its root.

| Source | Split | Columns | Use |
| --- | --- | --- | --- |
| [ChangyuLiu/T91][t91] | `train` | `filename`, `image` | 91 paper training originals; stride-14 extraction yields 22,092 sub-images |
| [ChangyuLiu/Set5][set5] | `test` | `filename`, `scale`, `degradation`, `lr`, `gt` | Shared validation and test benchmark (5 pairs) |
| [ChangyuLiu/Set14][set14] | `test` | `filename`, `scale`, `degradation`, `lr`, `gt` | Reported benchmark (14 pairs) |
| [ChangyuLiu/BSD200][bsd200] | `test` | `filename`, `scale`, `degradation`, `lr`, `gt` | Reported benchmark (200 pairs) |

The bundled recipes pin each revision. Training uses the paper's 91-image T91 dataset;
validation and standalone evaluation both use Set5, Set14 and BSD200.
The benchmark snapshots also store 8x pairs; SRCNN recipes use 2x, 3x and 4x.
See the [experiment guide](docs/experiments.md#inputs) for the local snapshot layout.

## Evaluate

Use a built-in recipe name such as `srcnn-x2`, `srcnn-x3` or `srcnn-x4`, or pass a custom YAML file.
All three [recipes](srcnn/configs/) ship with the Python package.

```shell
python -m pip install -e ".[data]"
srcnn evaluate --config srcnn-x2 --weights results/train/srcnn-x2/RUN/best.pt
srcnn evaluate --config srcnn-x2 --weights results/pretrained_models/srcnn-x2.pt --datasets Set14 BSD200 --output results/evaluation
```

Each result reports the image count, PSNR and SSIM. The mean weights each benchmark equally.
PSNR and SSIM are computed on BT.601 luminance after removing `scale` pixels from every edge.
Validation during training and standalone evaluation share the same Set5, Set14 and BSD200 benchmarks.

```python
from srcnn import evaluate

scores = evaluate("srcnn-x2", weights="results/pretrained_models/srcnn-x2.pt", datasets=["Set5"])
print(scores["datasets"]["Set5"]["psnr"])
print(scores["mean"]["ssim"])
```

## Train

Training follows the paper's 91-image sub-image protocol:

1. Extract every aligned 33x33 RGB sub-image from T91 with stride 14 (22,092 windows).
2. Downsample each with antialiased bicubic filtering to `ceil(size / scale)`, then pre-upsample back to 33x33.
3. Convert both images to BT.601 luminance.
4. Run the 9-5-5 network and compute MSE only on the central 17x17 valid region, before clipping.
5. Validate the live generator on Set5, Set14 and BSD200 and select `best.pt` by mean PSNR.

The optimizer follows the paper: SGD with momentum 0.9, weight decay 0, learning rate 1e-4 for the
feature-extraction and mapping layers, and 1e-5 for the reconstruction layer. All filter weights use
Gaussian initialization with standard deviation 0.001 and all biases start at zero.

PyTorch epochs match the paper's 8e8 sub-image backpropagations. With 22,092 windows, batch 16
and `drop_last=True`, one epoch processes `(22,092 // 16) * 16 = 22,080` samples. The recipe therefore
uses `ceil(8e8 / 22,080) = 36,232` epochs. The paper reports 24,800 sub-images for its T91 version;
this pinned snapshot yields 22,092, so the epoch count is derived from the actual PyTorch loader.
Optional `optimizer.milestones` and `gamma` apply MultiStepLR decay; bundled recipes keep milestones
empty and use a constant learning rate.

```shell
python -m pip install -e ".[train]"
srcnn train --config srcnn-x4
```

CUDA training automatically uses mixed precision, channels-last tensors and cuDNN tuning.
The paper does not use EMA, so the bundled recipes set `train.ema_decay: null`. The optional
srgan-style averaging remains available by setting a decay such as `0.999`.
Pass `--initial-weights results/pretrained_models/srcnn-x2.pt` to fine-tune from standalone weights.

For two GPUs, launch one process per GPU; the default global batch of 16 gives each GPU eight patches.

```shell
torchrun --standalone --nproc-per-node=2 --module srcnn train --config srcnn-x4 --device cuda
```

## Python API

Public classes and helpers are available from the top-level `srcnn` package.

- `Predictor` loads standalone weights once and upscales arrays, files or folders.
- `evaluate()` scores configured benchmarks and returns per-dataset scores and equal-weight means.
- `train()` accepts a recipe name, YAML path or `Config` object and returns the run directory.
- `load_config()` loads and validates a recipe without importing PyTorch.

```python
from dataclasses import replace

import cv2
from srcnn import Predictor, load_config, train

base = load_config("srcnn-x2")
config = replace(base, train=replace(base.train, epochs=5), data=replace(base.data, batch_size=8))
run_dir = train(config, device="auto", output="results/train")

predictor = Predictor(run_dir / "best.pt", device="auto")
image = cv2.imread("assets/butterfly_lr.png")
result = predictor(image)
predictor.predict("assets/butterfly_lr.png", "results/butterfly-x2.png")
```

## Artifacts

Each fresh run creates `results/train/<recipe-name>/<timestamp>/`:

| File | Contents |
| --- | --- |
| `config.yaml`, `environment.json`, `data.json` | Resolved recipe, runtime and snapshot provenance |
| `history.jsonl` | One record per launch with timestamp and resume epoch |
| `metrics.csv`, `tensorboard/` | Per-epoch validation scores and training losses |
| `best.pt`, `best_psnr.pt`, `best_ssim.pt` | Best generator snapshots by metric |
| `generator.pt` | Final generator (live, or EMA when enabled) |
| `last.pt` | Full state for resuming training |

`last.pt` stores model, optimizer, scaler, optional EMA and per-rank random states. Resume from an epoch boundary with:

```shell
srcnn train --config results/train/srcnn-x2/RUN/config.yaml --resume results/train/srcnn-x2/RUN/last.pt
```

Set `train.epochs` higher than the completed epoch to extend a run. See [docs/experiments.md](docs/experiments.md)
for validation, resume and recovery details.

## Code organization

| Module | Responsibility |
| --- | --- |
| `srcnn/cli.py` | Command arguments and calls to the Python API |
| `srcnn/config.py` | Recipe loading, typed fields and validation |
| `srcnn/configs/` | Packaged recipes with pinned data sources and benchmark checks |
| `srcnn/data/dataset.py` | Parquet schema checks, patch sampling and validation batches |
| `srcnn/models/networks.py` | Three-layer SRCNN model |
| `srcnn/metrics/quality.py` | PSNR, SSIM and result structure |
| `srcnn/engine/` | Training, evaluation, prediction, runtime and experiment records |
| `srcnn/utils/checkpoint.py` | Portable weights, training state and legacy conversion |
| `srcnn/utils/files.py` | Atomic file replacement |
| `srcnn/utils/image.py` | Image conversion, bicubic resampling, YCbCr conversion and crops |

See [CONTRIBUTING.md](CONTRIBUTING.md) for development commands and conventions and
[docs/paper-alignment.md](docs/paper-alignment.md) for the SRCNN paper audit.

## Paper reference results

These are the paper's reported results for the final 9-5-5 / 64-32 model trained on
ImageNet (Tables II-IV). The bundled recipes use the paper's 91-image T91 protocol and
evaluate Set5, Set14 and BSD200; reproducing the large-scale ImageNet numbers requires
the paper's 395,909-image ImageNet training run and its budget.

| Method | Scale | Set5 (PSNR/SSIM) | Set14 (PSNR/SSIM) | BSD200 (PSNR/SSIM) |
| :---: | :---: | --- | --- | --- |
| SRCNN | 2 | 36.66 / 0.9542 | 32.45 / 0.9067 | 30.29 / 0.8977 |
| SRCNN | 3 | 32.75 / 0.9090 | 29.30 / 0.8215 | 27.18 / 0.7971 |
| SRCNN | 4 | 30.49 / 0.8628 | 27.50 / 0.7513 | 25.60 / 0.7184 |

## Citation

```bibtex
@misc{dong2014image,
    title={Image Super-Resolution Using Deep Convolutional Networks},
    author={Chao Dong and Chen Change Loy and Kaiming He and Xiaoou Tang},
    year={2014},
    eprint={1501.00092},
    archivePrefix={arXiv},
    primaryClass={cs.CV}
}
```

The project is distributed under the [Apache License 2.0](LICENSE).

[paper]: https://arxiv.org/abs/1501.00092
[legacy-weights]: https://drive.google.com/drive/folders/17ju2HN7Y6pyPK2CC_AqnAfTOe9_3hCQ8
[legacy-weights-baidu]: https://pan.baidu.com/s/1yNs4rqIb004-NKEdKBJtYg?pwd=llot
[t91]: https://huggingface.co/datasets/ChangyuLiu/T91/tree/210fc51fa382193caa765c33b88d318a8ff7389e
[set5]: https://huggingface.co/datasets/ChangyuLiu/Set5/tree/dc763738f41206a7f195831e50f0cf16a4abd051
[set14]: https://huggingface.co/datasets/ChangyuLiu/Set14/tree/8dda982e72f45629547286319c2d10c7fd393d53
[bsd200]: https://huggingface.co/datasets/ChangyuLiu/BSD200/tree/035a3366db83e71b5e079e48aa00bdc30eb0b790
