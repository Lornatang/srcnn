# SRCNN

Train and upscale images with SRCNN at 2×, 3× or 4× in PyTorch.
The models follow the final 9-5-5 / 64-32 architecture from [Dong et al.][paper].
The recipes use BT.601 luminance after bicubic pre-upsampling, T91 stride-14 sub-images and epoch-based training.

[Pretrained models][weights] · [Datasets](#datasets) · [Experiment guide](docs/experiments.md) · [Development](CONTRIBUTING.md)
· [Code organization](CONTRIBUTING.md#code-organization) · [Paper alignment](docs/paper-alignment.md)

## Quick start

We recommend **Python 3.13**. The project supports Python 3.12 and 3.13 only.
The project pins PyTorch 2.16.0. See [development](CONTRIBUTING.md) for installation instructions.
If you already have a checkout, start at the installation step in the project root.
The installation includes the `srcnn` command. You can also use `python -m srcnn`.

```shell
git clone https://github.com/Lornatang/srcnn.git
cd srcnn
python -m pip install -e ".[train]"
srcnn download srcnn-x2
srcnn predict --input assets/butterfly_lr.png --output results/butterfly-x2.png
```

| Input | SRCNN 2× |
| :---: | :---: |
| <img src="assets/butterfly_lr.png" width="180" alt="Low-resolution butterfly"> | <img src="assets/butterfly_sr.png" width="180" alt="Super-resolved butterfly"> |

Prediction selects CUDA when available. Use `--device cpu` for the CPU or `--device cuda:1` to select a GPU.
Prediction uses FP16 on CUDA and FP32 on CPU. Benchmark evaluation stays in FP32.
A folder processes one image at a time by default.
Use `--batch-size` to batch matching sizes, or `--tile-size` to process a large image in smaller regions.

```shell
srcnn download srcnn-x4
srcnn predict --weights results/pretrained_models/srcnn-x4.pt --input images --output results/upscaled --batch-size 2
srcnn predict --input large.png --output results/large-x2.png --tile-size 128
```

Tiles include context on each edge. The automatic margin is 8 input pixels for the published generators.
A smaller `--tile-overlap` saves memory but may introduce seams. The final image must still fit in host memory.

## Model weights

The pretrained T91 checkpoints are distributed on the legacy [Google Drive folder][legacy-weights] or
[Baidu Drive][legacy-weights-baidu] (password `llot`).
The downloader verifies each checkpoint against the SHA-256 manifest packaged with the code,
converts it to a standalone `.pt` file and reuses verified local copies.

| Network | 2× | 3× | 4× |
| --- | --- | --- | --- |
| SRCNN | `srcnn-x2` | `srcnn-x3` | `srcnn-x4` |

Use `srcnn download all` to fetch every model into `results/pretrained_models/`.
The models upscale the luminance channel after bicubic pre-upsampling and preserve input chroma.
To convert a manually downloaded legacy `.pth.tar` checkpoint, use `scripts/convert_legacy_weights.py`.

```shell
python scripts/convert_legacy_weights.py \
  --input results/pretrained_models/srcnn_x2-T91-7d6e0623.pth.tar \
  --output results/pretrained_models/srcnn-x2.pt --scale 2
```

## Datasets

Training and evaluation read embedded images from Hugging Face Parquet snapshots. The recipes pin each revision
and split. The first run downloads the required shards and builds a memory-mapped Arrow cache. There is no
image extraction step. Use a [local Parquet snapshot](docs/experiments.md#inputs) to supply your own data.

| Source | Split | Use |
| --- | --- | --- |
| [ChangyuLiu/T91][t91] | `train` | 91 training originals; stride-14 extraction yields 22,092 sub-images |
| [ChangyuLiu/Set5][set5] | `test` | 5 stored bicubic pairs per scale |
| [ChangyuLiu/Set14][set14] | `test` | 14 stored bicubic pairs per scale |
| [ChangyuLiu/BSD200][bsd200] | `test` | 200 stored bicubic pairs per scale |

Training uses all T91 originals and validates on Set5, Set14 and BSD200 after each epoch.
The standalone evaluation command loads only the selected benchmarks.
The reader resolves numbered shards inside each snapshot's `data/` directory. The benchmark
repositories each contain `data/test-00000-of-00001.parquet`. Use the repository ID or the local snapshot root as `dataset`.

## Evaluate

Use a built-in recipe name such as `srcnn-x2` or pass the path to a custom YAML file.
All three [recipes](srcnn/configs/) ship with the Python package. The CLI and Python API use the same loader.

```shell
python -m pip install -e ".[data]"
srcnn download srcnn-x2
srcnn evaluate --config srcnn-x2
srcnn evaluate --config srcnn-x2 --datasets Set14 BSD200 --output results/evaluation
```

Each result includes the image count, PSNR and SSIM. The reported mean weights each benchmark equally.
PSNR and SSIM are computed on the BT.601 Y channel after cropping `scale` pixels from each edge.
Validation during training and standalone evaluation share Set5, Set14 and BSD200.

### Benchmark results

The table lists the paper's final 9-5-5 / 64-32 ImageNet-trained model results (Tables II-IV).
The downloadable legacy weights were trained on T91 with the original scripts, so their scores differ.
At 2×, 3× and 4×, 2, 3 and 4 pixels are cropped from each edge before computing PSNR and SSIM on the Y channel.

| Model | Scale | Set5 PSNR (dB) | Set5 SSIM | Set14 PSNR (dB) | Set14 SSIM | BSD200 PSNR (dB) | BSD200 SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SRCNN | 2× | 36.66 | 0.9542 | 32.45 | 0.9067 | 30.29 | 0.8977 |
| SRCNN | 3× | 32.75 | 0.9090 | 29.30 | 0.8215 | 27.18 | 0.7971 |
| SRCNN | 4× | 30.49 | 0.8628 | 27.50 | 0.7513 | 25.60 | 0.7184 |

See the [evaluation protocol](docs/experiments.md#evaluation-protocol) for metric definitions and reproduction steps.

## Train

Each batch contains 16 stride-14 33 × 33 RGB sub-images from T91 (22,092 per epoch). The training device generates
pre-upsampled inputs with antialiased bicubic filtering and scores the central 17 × 17 luminance region.
The recipes use SGD with momentum 0.9 and fixed learning rates. Each epoch runs 1,380 full batches; the epoch count
rounds the [paper's 8e8 sub-image budget](docs/experiments.md#epoch-budget) up to full epochs on the pinned T91 snapshot.

| Model | Epochs | Learning rate | Objective |
| --- | ---: | --- | --- |
| SRCNN | 36,232 | 1e-4 for first two layers, 1e-5 for reconstruction | Central-region pixel MSE |

```shell
python -m pip install -e ".[train]"
srcnn train --config srcnn-x2
```

The bundled recipes use the paper-scale 36,232 epochs; lower `train.epochs` for a quick smoke run.
CUDA training automatically uses mixed precision, channels-last tensors and cuDNN tuning.
The paper does not use EMA, so the bundled recipes set `train.ema_decay: null`.
Adjust the numeric [loader and batch settings](docs/experiments.md#training-performance) to fit your hardware.

For two GPUs, launch one process per GPU. The default global batch of 16 gives each GPU eight patches.

```shell
torchrun --standalone --nproc-per-node=2 --module srcnn train --config srcnn-x2 --device cuda
```

To start training from the downloaded pretrained weights, pass `--initial-weights`.

```shell
srcnn download srcnn-x2
srcnn train --config srcnn-x2 --initial-weights results/pretrained_models/srcnn-x2.pt
```

You can also set `model.initial_weights` in a recipe to the downloaded path and run `srcnn train --config <recipe>`.
Each epoch scores the live generator on Set5, Set14 and BSD200. The three dataset means have equal weight, and
SRCNN selects the highest mean PSNR. Report these scores as validation results because they determine checkpoint selection.

Use `best.pt` for the selected generator, `generator.pt` for the final generator (or EMA when enabled) and
[`last.pt` for resuming training](docs/experiments.md#resume).

## Python API

Public classes and helpers are available from the top-level `srcnn` package.

### Prediction

`Predictor` loads a standalone generator once and reuses it for files, folders and arrays.

```python
import cv2
from srcnn import Predictor

predictor = Predictor("results/pretrained_models/srcnn-x2.pt", device="auto")
predictor.predict("assets/butterfly_lr.png", "results/butterfly-x2.png")
predictor.predict("images", "results/upscaled")

image = cv2.imread("assets/butterfly_lr.png")
result = predictor(image)
```

- `weights` is a generator file from `srcnn download` or `train`.
- `device` accepts `"auto"`, `"cpu"`, or a CUDA device such as `"cuda:0"`.
- `predict()` accepts a file or directory. A directory writes one output image per input file.
- `batch_size`, `tile_size` and `tile_overlap` accept the same settings as the corresponding CLI options.
- `predictor(image)` accepts and returns OpenCV-style NumPy arrays (`uint8`, HWC, BGR).

### Evaluation

`evaluate()` scores a generator on the configured benchmarks.

```python
from srcnn import evaluate

scores = evaluate(
    "srcnn-x2",
    datasets=["Set5", "Set14"],
    device="auto",
)
print(scores["datasets"]["Set5"]["psnr"])
print(scores["datasets"]["Set5"]["ssim"])
print(scores["mean"]["psnr"])
```

The default weight path is `results/pretrained_models/<recipe-name>.pt`. Pass `weights` to score a training export
or `output="results/evaluation"` for one prediction directory per dataset. Validation during training and
standalone evaluation share Set5, Set14 and BSD200.

### Training

`train()` accepts a recipe path or a `Config` object and returns the run directory.

```python
from dataclasses import replace

from srcnn import load_config, train

if __name__ == "__main__":
    base = load_config("srcnn-x2")
    config = replace(base, train=replace(base.train, epochs=5), data=replace(base.data, batch_size=8))
    run_dir = train(config, device="auto", output="results/train")
```

Pass `initial_weights` to override the starting generator, or `resume="results/train/<model>/<timestamp>/last.pt"` to continue an existing run.
See the [experiment guide](docs/experiments.md) for run artifacts, resume rules, legacy conversion and TensorBoard.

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
[weights]: #model-weights
[legacy-weights]: https://drive.google.com/drive/folders/17ju2HN7Y6pyPK2CC_AqnAfTOe9_3hCQ8
[legacy-weights-baidu]: https://pan.baidu.com/s/1yNs4rqIb004-NKEdKBJtYg?pwd=llot
[t91]: https://huggingface.co/datasets/ChangyuLiu/T91/tree/210fc51fa382193caa765c33b88d318a8ff7389e
[set5]: https://huggingface.co/datasets/ChangyuLiu/Set5/tree/dc763738f41206a7f195831e50f0cf16a4abd051
[set14]: https://huggingface.co/datasets/ChangyuLiu/Set14/tree/8dda982e72f45629547286319c2d10c7fd393d53
[bsd200]: https://huggingface.co/datasets/ChangyuLiu/BSD200/tree/035a3366db83e71b5e079e48aa00bdc30eb0b790
