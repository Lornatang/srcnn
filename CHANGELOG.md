# Changelog

## Unreleased

- Require Python 3.13.x and PyTorch 2.16.0 or later.
- Reorganized SRCNN into a typed srcnn package with lazy top-level API and console script.
- Added validated YAML recipes for 2x, 3x and 4x with pinned Parquet snapshots.
- Added deterministic training sampling, equal-weight benchmark evaluation and resumable EMA training.
- Added standalone weight export, portable inference, overlapping tile prediction and batch folder handling.
- Fixed odd-scale antialiased bicubic downsampling to sample pixel centers for 3x.
- Aligned SRCNN training with the original paper: N(0, 0.001) filter initialization, zero weight decay, 33x33 sub-images, arbitrary-size pre-upsampling, central 17x17 valid-region MSE and recipes without EMA.
- Aligned training data with T91: 91 originals expanded to 22,092 stride-14 33x33 sub-images per epoch.
- Unified validation and evaluation on Set5, Set14 and BSD200.
- Derived 36,232 PyTorch epochs from the paper's 8e8 sub-image backpropagations and 22,080 processed samples per epoch.
- Moved sample images from figure/ to assets/ and updated documentation links.
- Added Apache headers and Google-style docstrings to the test suite, removed the test-only ruff exemption, and typed SGD parameter groups so mypy passes.
- Reworked README structure to mirror the reference repository: quick start, model weights, datasets, evaluate, train and Python API.
- Removed obsolete compatibility helpers, the scripts directory and their tests.
