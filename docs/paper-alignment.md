# SRCNN paper alignment

This audit compares the repository with the original SRCNN paper, *Image Super-Resolution
Using Deep Convolutional Networks* (Dong et al., arXiv:1501.00092v3 / TPAMI 2015),
and its archived MATLAB/Caffe release scripts. The srgan repository is used only for
package structure, configuration, data loading, checkpointing and CLI conventions.

## Aligned with the paper

| Item | Paper / original release | Repository |
| --- | --- | --- |
| Final model | Three convolutions, 9-5-5, n1=64, n2=32; ReLU after the first two; single-channel luminance | `SRCNN` defaults to 9-5-5, 64/32, 1 input/output channel, ReLU after the first two; 57,184 filter weights |
| Pre-upsampling | Bicubic upscale of the LR image before the network | `bicubic_upsample` / `bicubic_preupsample` before the luminance network |
| Color | Sections IV-A to IV-D apply SR only to Y and bicubic-upscale Cb/Cr | Y-channel network with chroma preserved from the pre-upsampled RGB image |
| Scales | 2x, 3x and 4x, one network per scale | `srcnn-x2`, `srcnn-x3`, `srcnn-x4` recipes |
| Objective | MSE on raw predictions | MSE on unclipped central luminance predictions; pixel weight 1.0 |
| Initialization | Gaussian N(0, 0.001), zero biases, for all filters | All `Conv2d` weights use N(0, 0.001); all biases are zero |
| Optimizer | SGD, momentum 0.9, fixed learning rate | SGD, momentum 0.9, milestones empty by default |
| Layer learning rates | 1e-4 for the first two layers, 1e-5 for the last layer | `features` and `map` use 1e-4; `reconstruction` uses `lr * 0.1` = 1e-5 |
| Weight decay | 0 in the paper and original Caffe solver | `weight_decay: 0.0` in config defaults and recipes |
| Training sub-images | 33x33 sub-images; 91-image T91 decomposed with stride 14 | T91 snapshot pinned at revision `210fc51f...`; `patch_size: 33`, `patch_stride: 14` indexes 22,092 aligned windows |
| Training loss region | Unpadded convolutions produce a smaller output; MSE uses central pixels only | Same-padding 9-5-5 stack with MSE cropped to the central 17x17 valid region (radius 8) |
| Epoch budget | 8e8 sub-image backpropagations | `ceil(8e8 / ((22092 // 16) * 16)) = 36,232` PyTorch epochs; 22,080 processed samples and 1,380 batches per epoch |
| Validation and benchmarks | Set5 as validation; Set5, Set14 and BSD200 reported (5, 14, 200 images) | One unified benchmark list: Set5, Set14 and BSD200 for both training validation and standalone evaluation |
| Evaluation | Y-channel PSNR/SSIM after shaving `scale` border pixels | BT.601 Y metrics after removing `scale` pixels from each edge |

The central crop makes the loss equivalent to running the paper's unpadded convolution
stack on a 33x33 sub-image: the 17x17 central responses do not depend on zero padding.
Filter weights total 57,184, matching the paper's reported count; biases add 97 parameters.

## Deliberate implementation choices and remaining differences

| Item | Paper / original release | Current choice | Reason |
| --- | --- | --- | --- |
| Basic vs final kernel setting | Basic setting is 9-1-5; Section IV-D adopts 9-5-5 for state-of-the-art results | 9-5-5 only | Matches the final benchmark model and the paper-alignment model in `demo_SR.m`; 9-1-5 is not exposed as a separate model |
| Large-scale ImageNet experiment | Paper also trains on 395,909 ILSVRC 2013 detection-train images | Bundled recipes use the paper's 91-image T91 training set | The available `ChangyuLiu/ImageNet` snapshot is a 4,891-image validation subset, and no pinned Parquet mirror of the 395,909-image detection split exists; T91 is the paper's released 91-image protocol |
| T91 sub-image count | Paper reports 24,800 stride-14 sub-images from its 91 images | Pinned T91 snapshot yields 22,092 stride-14 windows; epochs use 22,092 | Epoch conversion uses the actual PyTorch loader length instead of a hard-coded paper count |
| Training preprocessing | Paper prose says Gaussian blur, subsample, then bicubic upscale; `generate_train.m` uses MATLAB bicubic down/up | `bicubic_preupsample`: antialiased bicubic to `ceil(size / scale)`, then bicubic to the exact target size | Gaussian kernel size/sigma are not specified; follows the original release code instead |
| Padding at inference | Paper training uses no padding; MATLAB `SRCNN.m` uses replicate-padded same convolution; Caffe demo elsewhere uses unpadded output with shaved borders | Same-padding PyTorch layers produce full-size output | Keeps the package API, tiled prediction and legacy weight conversion simple; interior predictions match; outer border can differ slightly from MATLAB replicate padding |
| First-two-layer biases | Official Caffe prototxt also sets `lr_mult: 0.1` on biases of layers 1 and 2 | Whole layer uses one learning rate (weights and biases) | Follows the paper text's per-layer statement and the previous PyTorch repository optimizer |
| Mini-batch size | Paper text does not state it; original Caffe solver uses batch 128 | Global batch 16 | Keeps the existing repository/srgan recipe convention; epoch conversion accounts for the 22,080 samples processed per epoch at batch 16 |
| Validation overlap | Paper uses Set5 as validation and also reports it among the three benchmarks | The same Set5/Set14/BSD200 list is used for training validation and standalone evaluation | Keeps the project's shared evaluation path aligned with the paper's benchmark sets; use separate data when an independent test score is needed |
| Color extension | Section IV-E evaluates 3-channel YCbCr/RGB networks | Luminance-only baseline | Sections IV-A to IV-D and the published Y-channel weights use the single-channel model; joint-color training is out of scope |
| PSNR rounding | MATLAB demo converts to uint8, shaves the border, then computes PSNR | Float BT.601 Y PSNR on [0, 1]; SSIM rounds Y to 8-bit in float64 | Keeps evaluation consistent with the srgan-style evaluator and existing tests |
| EMA | Not in the paper | Engine supports EMA; bundled recipes set `train.ema_decay: null` | Disabled in paper recipes so validation/export use live weights; optional for other runs |
| Learning-rate milestones | Fixed learning rate in paper | Optional MultiStepLR; bundled recipes leave `milestones: []` | Disabled in paper recipes; available for longer custom schedules |
| Asset directory | Original/reference repositories keep sample images under `assets/` | Sample images live under `assets/` | Matches the reference repository layout; README and docs reference `assets/butterfly_*.png` |

## What changed in this alignment pass

- Filter initialization changed from per-layer heuristic deviations to N(0, 0.001) for every layer.
- Recipe weight decay changed from 1e-4 to 0.
- Bundled recipes now train on the pinned paper T91 set with stride-14 33x33 sub-images.
- Recipes now validate and evaluate on the unified Set5, Set14 and BSD200 benchmarks.
- Training epochs now follow the paper's 8e8 sub-image backpropagations through PyTorch's 22,080 processed samples per epoch: 36,232 epochs.
- Loss excludes the 8-pixel receptive-field margin and scores the central valid region.
- Bundled recipes disable EMA; it remains opt-in in the engine.
- Sample images moved from `figure/` to `assets/` and all README links were updated.
- Regression tests cover initialization, central-region MSE, odd-size pre-upsampling, stride-14 sub-images, epoch conversion and dataset rounding.

## Verification target

The default T91 recipes align model structure, preprocessing, training budget in PyTorch
epochs and the Set5/Set14/BSD200 benchmark list with the paper's released single-machine
protocol. The large-scale 395,909-image ImageNet experiment is documented but not the
default recipe because its original Parquet snapshot is unavailable here. The CPU test
suite verifies mechanics, shapes, formulas, determinism, recovery and CLI behavior
with synthetic data.
