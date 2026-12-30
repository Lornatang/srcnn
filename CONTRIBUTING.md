# Development

Use Python 3.13 (supported: 3.12 and 3.13) from the checkout root.

```shell
python -m pip install -e ".[train,dev]"
python -m ruff check .
python -m ruff format --check .
python -m mypy srcnn
python -m pytest -q
```

The default suite uses synthetic Parquet snapshots and small networks. It uses no
public weights or external services.

## Code organization

The CLI parses arguments and calls the same Python API used by library callers.

1. train() in srcnn/engine/trainer.py loads a recipe from srcnn/configs/.
2. training_context() resolves the device, rank and process count once.
   Trainer.fit() runs epochs; train_epoch() builds LR inputs and calls train_batch().
3. Validation and standalone evaluation share evaluate_batches().
4. checkpoint.py handles portable weights, legacy conversion and resumable training state.
5. utils/image.py owns resampling, BT.601 conversion and image byte conversion.

Keep implementations in named modules. Import internal symbols directly from their
defining modules. The root srcnn/__init__.py exposes the public API lazily so importing
the CLI or loading configuration does not import PyTorch.

## Naming

- Use PascalCase nouns for classes. Name configuration sections *Config and datasets *Dataset.
- Give state and result types a specific subject, such as TrainingProgress and EvaluationResult.
- Use snake_case verbs for functions and methods. Use build_* for construction, compute_*
  for metrics and paired load_* and save_* names for persisted data.
- Name conversions by direction, as in bgr_to_tensor and tensor_to_bgr.
- Prefix private helpers with a single underscore.
- Name tests test_<subject>_<behavior>. Use nouns for fixtures and make_* for test factories.

## Code style

Use import torch and torch.Tensor in type hints. Import nn with from torch import nn.
Build filesystem paths with Path(root, directory, filename). Use Google-style docstrings
for classes, functions and methods. Begin Python files with the Apache 2.0 header.
Limit each line to 150 characters. Add behavioral tests alongside changes.

## Test lanes

| File | Focus |
| --- | --- |
| test_config.py | Recipe loading, validation and round trips |
| test_models.py | SRCNN 9-5-5/64-32 kernels, paper initialization and gradients |
| test_image.py | Crops, bicubic pre-upsampling (including 33-pixel sub-images) and YCbCr conversion |
| test_metrics.py | PSNR and SSIM formulas |
| test_data.py | Parquet schemas, stride-14 sub-image indexing, crop determinism and rank partition |
| test_checkpoint.py | Portable weights, download verification, async snapshots, resume checks and legacy conversion |
| test_engine.py | Training, central-region loss, recovery, evaluation, prediction, tiling and CLI |
