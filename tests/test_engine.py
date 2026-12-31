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
import csv
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from subprocess import check_output
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch
import yaml
from torch import nn

from srcnn import Predictor, evaluate, load_config, train
from srcnn.cli import main as cli_main
from srcnn.config import Config
from srcnn.engine.runtime import TrainingContext
from srcnn.engine.trainer import Trainer
from srcnn.models.networks import SRCNN
from srcnn.utils.checkpoint import load_weights, save_weights

CPU = TrainingContext(torch.device("cpu"))


def test_initial_weights_require_matching_architecture(sample_config: Config, tmp_path: Path) -> None:
    """Load matching initial weights and reject architecture mismatches.

    Args:
        sample_config (Config): Small training recipe with local test data.
        tmp_path (Path): Temporary directory for this test.
    """
    path = Path(tmp_path, "initial.pt")
    model = SRCNN(2, 4, 2)
    save_weights(path, model)
    cfg = replace(sample_config, model=replace(sample_config.model, initial_weights=str(path)))
    trainer = Trainer(cfg, CPU)
    torch.testing.assert_close(trainer.generator.state_dict(), model.state_dict())
    wrong = replace(cfg, model=replace(cfg.model, channels=8))
    with pytest.raises(ValueError, match="architecture"):
        Trainer(wrong, CPU)


def test_training_loss_uses_central_valid_region(sample_config: Config) -> None:
    """Compute MSE only over the central 17x17 valid response.

    Args:
        sample_config (Config): Small training recipe with local test data.
    """
    trainer = Trainer(sample_config, CPU)
    lr = torch.rand(1, 3, 33, 33)
    gt = torch.rand(1, 3, 33, 33)
    with torch.no_grad():
        lr_y, gt_y = trainer._prepare_luma(lr, gt)
        prediction = trainer.generator(lr_y)
        expected = nn.functional.mse_loss(prediction[..., 8:-8, 8:-8], gt_y[..., 8:-8, 8:-8])
    losses = trainer.train_batch(lr, gt)
    torch.testing.assert_close(losses["generator"], expected)


def test_training_runs_with_paper_subimage_size_for_scale_two(sample_config: Config, tmp_path: Path) -> None:
    """Train with a 33x33 sub-image at an even upscaling factor.

    Args:
        sample_config (Config): Small training recipe with local test data.
        tmp_path (Path): Temporary directory for this test.
    """
    cfg = replace(sample_config, data=replace(sample_config.data, patch_size=33))
    run = train(cfg, device="cpu", output=tmp_path)
    assert Path(run, "last.pt").is_file()


def test_trainer_counts_only_successful_updates(sample_config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Count only optimizer steps that actually update the generator.

    Args:
        sample_config (Config): Small training recipe with local test data.
        monkeypatch (pytest.MonkeyPatch): Pytest fixture for replacing dependencies.
    """
    trainer = Trainer(sample_config, CPU)
    monkeypatch.setattr(trainer.scaler, "step", lambda *args: None)
    trainer.train_batch(torch.randn(1, 3, 6, 6), torch.zeros(1, 3, 12, 12))
    assert trainer.progress.step == 1 and trainer.progress.generator_updates == 0
    assert not trainer.updated_optimizers and trainer.ema.n_averaged == 0


def test_training_resumes_from_epoch_checkpoint(sample_config: Config, tmp_path: Path) -> None:
    """Restore metrics, history and weights when resuming an epoch.

    Args:
        sample_config (Config): Small training recipe with local test data.
        tmp_path (Path): Temporary directory for this test.
    """
    cfg = sample_config
    run = train(cfg, device="cpu", output=tmp_path)
    first = torch.load(Path(run, "last.pt"), weights_only=True)
    assert set(first) == {"settings", "progress", "states", "rank_rng", "rows", "best"}
    assert set(first["best"]["psnr"]) == {"kind", "architecture", "parameters"}
    with pytest.raises(ValueError, match="standalone"):
        load_weights(Path(run, "last.pt"))
    assert first["settings"]["device_type"] == "cpu" and len(first["rank_rng"]) == 1
    assert first["progress"]["epoch"] == first["states"]["ema"]["n_averaged"] == 1
    assert first["states"]["generator_optimizer"]["param_groups"][0]["lr"] == pytest.approx(1e-4)
    assert first["states"]["generator_optimizer"]["param_groups"][2]["lr"] == pytest.approx(1e-5)
    assert load_config(Path(run, "config.yaml")) == cfg
    metadata = json.loads(Path(run, "data.json").read_text())
    assert metadata == first["settings"]["dataset"]
    assert metadata["train"]["rows"] == 3 and set(metadata["benchmarks"]) == {"A", "B"}
    assert Path(run, "environment.json").is_file() and Path(run, "history.jsonl").is_file()
    assert Path(run, "best.pt").read_bytes() == Path(run, "best_psnr.pt").read_bytes()
    with Path(run, "metrics.csv").open() as handle:
        row = next(csv.DictReader(handle))
    scores = evaluate(cfg, Path(run, "generator.pt"), device="cpu")
    for key in ("psnr", "ssim"):
        mean = (float(row[f"A/{key}"]) + float(row[f"B/{key}"])) / 2
        assert mean == float(row[key]) == first["progress"][key]
        for name in ("A", "B"):
            assert scores["datasets"][name][key] == pytest.approx(float(row[f"{name}/{key}"]), abs=1e-4)

    extended = replace(cfg, train=replace(cfg.train, epochs=2))
    resumed = train(extended, resume=Path(run, "last.pt"), device="cpu")
    last = torch.load(Path(resumed, "last.pt"), weights_only=True)
    assert Path(resumed) == Path(run)
    assert load_config(Path(run, "config.yaml")) == cfg
    events = [json.loads(line) for line in Path(run, "history.jsonl").read_text().splitlines()]
    assert [event["resume_epoch"] for event in events] == [0, 1]
    assert events[-1]["config"]["train"]["epochs"] == 2
    assert last["progress"]["epoch"] == last["progress"]["step"] == 2
    assert last["states"]["ema"]["n_averaged"] == 2
    assert last["progress"]["best_psnr"] == max(first["progress"]["psnr"], last["progress"]["psnr"])
    assert len(Path(run, "metrics.csv").read_text().splitlines()) == 3
    assert any(not torch.equal(value, first["states"]["generator"][name]) for name, value in last["states"]["generator"].items() if "weight" in name)


def test_training_applies_and_resumes_learning_rate_milestones(sample_config: Config, tmp_path: Path) -> None:
    """Apply MultiStepLR decay and restore it on resume.

    Args:
        sample_config (Config): Small training recipe with local test data.
        tmp_path (Path): Temporary directory for this test.
    """
    cfg = replace(sample_config, optimizer=replace(sample_config.optimizer, milestones=(1,), gamma=0.1))
    run = train(cfg, device="cpu", output=tmp_path)
    state = torch.load(Path(run, "last.pt"), weights_only=True)["states"]
    assert state["generator_scheduler"]["last_epoch"] == 1
    assert state["generator_optimizer"]["param_groups"][0]["lr"] == pytest.approx(1e-5)
    assert state["generator_optimizer"]["param_groups"][2]["lr"] == pytest.approx(1e-6)
    extended = replace(cfg, train=replace(cfg.train, epochs=2))
    train(extended, device="cpu", resume=Path(run, "last.pt"))
    last = torch.load(Path(run, "last.pt"), weights_only=True)["states"]
    assert last["generator_scheduler"]["last_epoch"] == 2
    assert last["generator_optimizer"]["param_groups"][0]["lr"] == pytest.approx(1e-5)
    assert last["generator_optimizer"]["param_groups"][2]["lr"] == pytest.approx(1e-6)


def test_invalid_resume_preserves_artifacts(sample_config: Config, tmp_path: Path) -> None:
    """Reject a completed resume without changing run artifacts.

    Args:
        sample_config (Config): Small training recipe with local test data.
        tmp_path (Path): Temporary directory for this test.
    """
    run = train(sample_config, output=tmp_path, device="cpu")
    checkpoint = Path(run, "last.pt")
    Path(run, "best.pt").unlink()
    Path(run, "metrics.csv").write_text("untouched")
    before = {file: file.read_bytes() for file in Path(run).rglob("*") if file.is_file()}
    with pytest.raises(ValueError, match="epochs"):
        train(sample_config, resume=checkpoint, device="cpu")
    assert {file: file.read_bytes() for file in Path(run).rglob("*") if file.is_file()} == before


def test_resume_repairs_interrupted_epoch(sample_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Repair best weights and CSV from the last committed checkpoint.

    Args:
        sample_config (Config): Small training recipe with local test data.
        tmp_path (Path): Temporary directory for this test.
        monkeypatch (pytest.MonkeyPatch): Pytest fixture for replacing dependencies.
    """
    run = train(sample_config, device="cpu", output=tmp_path)
    best = Path(run, "best.pt")
    original = load_weights(best).state_dict()
    path = Path(run, "last.pt")
    committed = path.read_bytes()
    extended = replace(sample_config, train=replace(sample_config.train, epochs=2))
    save = torch.save

    def fail_checkpoint(payload: dict, destination: Path) -> None:
        """Raise while writing a simulated partial training checkpoint.

        Args:
            payload (dict): Checkpoint contents to write.
            destination (Path): Path to the staged checkpoint.
        """
        if "progress" in payload:
            destination.write_bytes(b"incomplete")
            raise OSError("disk full")
        save(payload, destination)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", fail_checkpoint)
        with pytest.raises(OSError, match="disk full"):
            train(extended, device="cpu", resume=path)
    assert path.read_bytes() == committed
    torch.testing.assert_close(load_weights(best).state_dict(), original, rtol=0, atol=0)
    csv_path = Path(run, "metrics.csv")
    assert len(csv_path.read_text().splitlines()) == 2
    assert torch.load(path, weights_only=True)["progress"]["epoch"] == 1
    best.unlink()
    csv_path.write_text("epoch\n2\n2\n")
    train(extended, device="cpu", resume=path)
    assert [row["epoch"] for row in csv.DictReader(csv_path.read_text().splitlines())] == ["1", "2"]
    assert best.read_bytes() == Path(run, "best_psnr.pt").read_bytes()


@pytest.mark.parametrize("workers", [0, 1])
def test_resumed_training_matches_continuous_run(sample_config: Config, tmp_path: Path, workers: int) -> None:
    """Match uninterrupted training after changing worker count on resume.

    Args:
        sample_config (Config): Small training recipe with local test data.
        tmp_path (Path): Temporary directory for this test.
        workers (int): Number of data loader workers.
    """
    sample_config = replace(sample_config, data=replace(sample_config.data, workers=workers))
    two = replace(sample_config, train=replace(sample_config.train, epochs=2))
    continuous = train(two, output=tmp_path, device="cpu")
    split = train(sample_config, output=tmp_path, device="cpu")
    resumed = replace(two, data=replace(two.data, workers=1 - workers))
    train(resumed, resume=Path(split, "last.pt"), device="cpu")
    expected = torch.load(Path(continuous, "last.pt"), weights_only=True)
    actual = torch.load(Path(split, "last.pt"), weights_only=True)
    torch.testing.assert_close(actual["states"], expected["states"], rtol=0, atol=0)
    assert actual["progress"] == expected["progress"]


@pytest.mark.parametrize("buffers", [False, True])
def test_trainer_exports_ema_generator(sample_config: Config, tmp_path: Path, buffers: bool) -> None:
    """Export EMA parameters with and without averaged buffers.

    Args:
        sample_config (Config): Small training recipe with local test data.
        tmp_path (Path): Temporary directory for this test.
        buffers (bool): Whether to include buffers in the moving average.
    """
    cfg = replace(
        sample_config,
        data=replace(sample_config.data, batch_size=1),
        train=replace(sample_config.train, ema_decay=0.5, ema_buffers=buffers),
    )
    run = train(cfg, device="cpu", output=tmp_path)
    states = torch.load(Path(run, "last.pt"), weights_only=True)["states"]
    exported = load_weights(Path(run, "generator.pt")).state_dict()
    for key, value in exported.items():
        torch.testing.assert_close(value, states["ema"]["module." + key], rtol=0, atol=0)
    assert any(not torch.equal(value, states["generator"][key]) for key, value in exported.items() if "weight" in key)


def test_evaluation_selects_benchmarks_and_averages_scores(sample_config: Config, tmp_path: Path) -> None:
    """Select benchmarks, save predictions and average dataset scores equally.

    Args:
        sample_config (Config): Small training recipe with local test data.
        tmp_path (Path): Temporary directory for this test.
    """
    path = Path(tmp_path, "net.pt")
    save_weights(path, SRCNN(2, 4, 2))
    scores = evaluate(sample_config, path, device="cpu", output=Path(tmp_path, "images"))
    a, b = scores["datasets"].values()
    assert a["num_images"] == 1 and b["num_images"] == 2
    assert Path(tmp_path, "images", "A", "a.png").exists()
    assert Path(tmp_path, "images", "B", "a.png").exists()
    for key in ("psnr", "ssim"):
        assert scores["mean"][key] == pytest.approx((a[key] + b[key]) / 2)
    assert evaluate(sample_config, path, device="cpu", datasets=["B"])["datasets"] == {"B": b}
    with pytest.raises(ValueError, match="scale"):
        evaluate(replace(sample_config, model=replace(sample_config.model, scale=4)), path, device="cpu")


def test_prediction_clips_and_rounds_output_pixels(tmp_path: Path) -> None:
    """Clip output luminance and round reconstructed pixels to uint8.

    Args:
        tmp_path (Path): Temporary directory for this test.
    """
    model = SRCNN(2, 4, 2)
    path = Path(tmp_path, "net.pt")
    with torch.no_grad():
        model.reconstruction.weight.zero_()
    for bias, expected in ((-1.0, 0), (0.5, 130), (2.0, 255)):
        with torch.no_grad():
            model.reconstruction.bias.fill_(bias)
        save_weights(path, model)
        image = Predictor(path, device="cpu")(np.zeros((8, 8, 3), np.uint8))
        np.testing.assert_array_equal(image, np.full((16, 16, 3), expected, np.uint8))


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_predictor_preserves_pixels_after_tiling(tmp_path: Path, scale: int) -> None:
    """Match tiled prediction with full-image prediction within one level.

    Args:
        tmp_path (Path): Temporary directory for this test.
        scale (int): Upscaling factor under test.
    """
    path = Path(tmp_path, "net.pt")
    save_weights(path, SRCNN(scale, 4, 2))
    image = np.random.default_rng(0).integers(0, 256, (39, 51, 3), dtype=np.uint8)
    source = Path(tmp_path, "input.png")
    assert cv2.imwrite(str(source), image)
    predictor = Predictor(path, device="cpu")
    assert predictor.dtype == torch.float32
    assert predictor.scale == scale
    full = predictor(image)
    assert full.shape == (39 * scale, 51 * scale, 3)
    tiled = Predictor(path, device="cpu", tile_size=17)(image)
    np.testing.assert_allclose(tiled, full, atol=1)
    with pytest.raises(ValueError):
        predictor.predict(source, source)
    output = Path(tmp_path, "out.png")
    predictor.predict(source, output)
    np.testing.assert_array_equal(cv2.imread(str(output)), full)


def test_predictor_batches_mixed_sizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Batch only equal-sized folder images and write all outputs.

    Args:
        tmp_path (Path): Temporary directory for this test.
        monkeypatch (pytest.MonkeyPatch): Pytest fixture for replacing dependencies.
    """
    path = Path(tmp_path, "net.pt")
    save_weights(path, SRCNN(2, 4, 2))
    source = Path(tmp_path, "images")
    source.mkdir()
    for name, height in [("a", 32), ("b", 33), ("c", 32)]:
        assert cv2.imwrite(str(Path(source, f"{name}.png")), np.ones((height, 32, 3), np.uint8))
    predictor = Predictor(path, device="cpu", batch_size=3)
    predict_batch = Mock(wraps=predictor._predict_batch)
    monkeypatch.setattr(predictor, "_predict_batch", predict_batch)
    output = Path(tmp_path, "out")
    predictor.predict(source, output)
    assert [len(call.args[0]) for call in predict_batch.call_args_list] == [2, 1]
    assert len(list(output.glob("*.png"))) == 3


def test_predictor_rejects_invalid_settings(tmp_path: Path) -> None:
    """Reject invalid batch, tile and overlap settings.

    Args:
        tmp_path (Path): Temporary directory for this test.
    """
    path = Path(tmp_path, "net.pt")
    save_weights(path, SRCNN(2, 4, 2))
    with pytest.raises(ValueError):
        Predictor(path, device="cpu", batch_size=0)
    with pytest.raises(ValueError):
        Predictor(path, device="cpu", tile_size=0)
    with pytest.raises(ValueError):
        Predictor(path, device="cpu", tile_overlap=2)


def test_small_model_overfits_one_pair(sample_config: Config) -> None:
    """Reduce reconstruction loss when overfitting one synthetic pair.

    Args:
        sample_config (Config): Small training recipe with local test data.
    """
    torch.manual_seed(7)
    cfg = replace(sample_config, optimizer=replace(sample_config.optimizer, lr=0.02))
    trainer = Trainer(cfg, CPU)
    lr = torch.rand(1, 3, 6, 6)
    gt = nn.functional.interpolate(lr, scale_factor=2, mode="bilinear")
    losses = [trainer.train_batch(lr, gt)["generator"].item() for _ in range(30)]
    assert losses[-1] < losses[0] * 0.5


def test_cli_import_does_not_load_torch() -> None:
    """Import the CLI without loading PyTorch."""
    result = check_output([sys.executable, "-c", "import sys; import srcnn.cli; print('torch' in sys.modules)"], text=True)
    assert result.strip() == "False"


def test_cli_runs_training_evaluation_and_prediction(
    sample_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise training, evaluation and tiled prediction through the CLI.

    Args:
        sample_config (Config): Small training recipe with local test data.
        tmp_path (Path): Temporary directory for this test.
        monkeypatch (pytest.MonkeyPatch): Pytest fixture for replacing dependencies.
        capsys (pytest.CaptureFixture[str]): Captured command output.
    """
    monkeypatch.chdir(tmp_path)
    recipe_path = Path(tmp_path, "small.yaml")
    recipe_path.write_text(yaml.safe_dump(asdict(sample_config)))
    cli_main(["train", "--config", str(recipe_path), "--device", "cpu"])
    log = capsys.readouterr().out
    assert "Epoch 1 A " in log and "Epoch 1 B " in log
    path = next(Path("results", "train", "srcnn-x2").glob("*/generator.pt"))
    cli_main(["evaluate", "--config", str(recipe_path), "--weights", str(path), "--device", "cpu", "--datasets", "B"])
    scores = json.loads(capsys.readouterr().out)
    assert set(scores["datasets"]) == {"B"} and scores["datasets"]["B"]["num_images"] == 2
    assert cv2.imwrite("input.png", np.full((25, 37, 3), 127, np.uint8))
    cli_main(["predict", "--input", "input.png", "--output", "out.png", "--weights", str(path), "--device", "cpu", "--tile-size", "16"])
    assert cv2.imread("out.png").shape == (50, 74, 3)
