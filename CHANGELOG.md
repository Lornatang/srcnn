# Changelog

## Unreleased

- Reorganized SRCNN into a typed srcnn package with lazy top-level API and console script.
- Added validated YAML recipes for 2x, 3x and 4x with pinned Parquet snapshots.
- Added deterministic crop sampling, equal-weight benchmark evaluation and resumable EMA training.
- Added standalone weight export, portable inference, overlapping tile prediction and batch folder handling.
- Fixed odd-scale antialiased bicubic downsampling to sample pixel centers for 3x.
- Added legacy .pth.tar checkpoint conversion and regression tests for recovery, tiling and CLI flows.
