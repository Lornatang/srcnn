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
import hashlib
import random
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from srcnn import train
from srcnn.engine.runtime import TrainingContext
from srcnn.engine.trainer import Trainer
from srcnn.models.networks import SRCNN
from srcnn.utils import files
from srcnn.utils.checkpoint import convert_legacy_checkpoint, load_checkpoint, load_weights, save_weights

CPU = TrainingContext(torch.device("cpu"))


def test_weights_round_trip_and_reject_wrong_role(tmp_path):
    """Round-trip standalone weights and reject a mismatched role."""
    model = SRCNN(4, 8, 4).eval()
    path = Path(tmp_path, "net.pt")
    save_weights(path, model)
    assert set(torch.load(path, weights_only=True)) == {"kind", "architecture", "parameters"}
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint(path, {}, {}, rank=0)
    loaded = load_weights(path)
    inputs = torch.rand(1, 1, 16, 16)
    torch.testing.assert_close(model(inputs), loaded(inputs))
    assert loaded.architecture == model.architecture
    assert not loaded.training
    with pytest.raises(ValueError, match="generator"):
        load_weights(path, "discriminator")


def test_legacy_checkpoint_conversion_preserves_predictions(tmp_path):
    """Convert a legacy state_dict checkpoint without changing predictions."""
    model = SRCNN(2, 4, 2).eval()
    legacy = Path(tmp_path, "legacy.pth.tar")
    torch.save({"epoch": 3, "state_dict": {"module." + key: value for key, value in model.state_dict().items()}}, legacy)
    converted = convert_legacy_checkpoint(legacy, Path(tmp_path, "converted.pt"), scale=2, channels=4, mapping_channels=2)
    loaded = load_weights(converted)
    inputs = torch.rand(1, 1, 10, 12)
    torch.testing.assert_close(model(inputs), loaded(inputs))
    missing = Path(tmp_path, "missing-state.pt")
    torch.save({"epoch": 1}, missing)
    with pytest.raises(ValueError, match="legacy"):
        convert_legacy_checkpoint(missing, Path(tmp_path, "bad.pt"))


def test_checkpoint_freezes_state_before_async_write(tmp_path, sample_config):
    """Freeze checkpoint state before the background writer runs."""
    trainer = Trainer(sample_config, CPU)
    lr, gt = torch.rand(1, 3, 6, 6), torch.rand(1, 3, 12, 12)
    trainer.train_batch(lr, gt)
    weights = trainer.generator.reconstruction.weight.detach().clone()
    path = Path(tmp_path, "last.pt")
    executor = Mock()
    metrics = {"mean": {"psnr": 31.0, "ssim": 0.8}, "datasets": {}}
    future = trainer._save_epoch_checkpoint(tmp_path, metrics, executor)
    assert future is executor.submit.return_value and not path.exists()

    sample = random.random(), torch.rand(2)
    trainer.train_batch(lr, gt)
    assert trainer.progress.step == 2
    write, *args = executor.submit.call_args.args
    write(*args)

    restored = Trainer(sample_config, CPU, resume=path)
    weight = restored.generator.reconstruction.weight
    torch.testing.assert_close(weight, weights)
    assert restored.progress.generator_updates == 1
    assert restored.optimizer_steps[restored.generator_optimizer] == 1
    assert restored.progress.step == restored.progress.epoch == len(restored.records.rows) == 1
    assert restored.progress.best_psnr == restored.records.rows[0]["psnr"] == 31.0
    assert random.random() == sample[0]
    torch.testing.assert_close(torch.rand(2), sample[1])


def test_checkpoint_rejects_inconsistent_history(sample_config, tmp_path):
    """Reject mismatched settings, row counts and selection history."""
    path = Path(train(sample_config, output=tmp_path, device="cpu"), "last.pt")
    snapshot = torch.load(path, weights_only=True)
    settings = snapshot["settings"]
    components = Trainer(sample_config, CPU).components
    for change in ({"world_size": 2}, {"device_type": "cuda"}):
        with pytest.raises(ValueError, match="configuration"):
            load_checkpoint(path, components, settings | change, rank=0)

    for change in ({"rows": []}, {"rows": snapshot["rows"] * 2}, {"best": {}}):
        torch.save(snapshot | change, path)
        with pytest.raises(ValueError, match="configuration"):
            load_checkpoint(path, components, settings, rank=0)


def test_checkpoint_tracks_best_psnr_and_ssim(sample_config, tmp_path):
    """Track best PSNR and SSIM generators independently."""
    trainer = Trainer(sample_config, CPU)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as executor:
        for index, (psnr, ssim) in enumerate([(25.0, 0.8), (27.0, 0.7), (23.0, 0.9)]):
            with torch.no_grad():
                trainer.eval_generator.reconstruction.bias.fill_(float(index))
            trainer._save_epoch_checkpoint(tmp_path, {"mean": {"psnr": psnr, "ssim": ssim}, "datasets": {}}, executor).result()
    for name, value in (("best", 1), ("best_psnr", 1), ("best_ssim", 2)):
        loaded = load_weights(Path(tmp_path, f"{name}.pt"))
        assert loaded.reconstruction.bias.item() == value
    assert Path(tmp_path, "best.pt").read_bytes() == Path(tmp_path, "best_psnr.pt").read_bytes()


def test_download_verifies_converts_and_reuses_weights(tmp_path, monkeypatch):
    """Download a legacy checkpoint, verify it, convert and reuse the cached file."""
    model_name = "srcnn-x2"
    source_name = files.MODEL_FILES[model_name]
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    token = "legacy.pth.tar"
    legacy_model = SRCNN(2)
    torch.save({"state_dict": legacy_model.state_dict()}, release_dir / token)
    digest = hashlib.sha256((release_dir / token).read_bytes()).hexdigest()
    monkeypatch.setattr(files, "DOWNLOAD_URL_TEMPLATE", release_dir.as_uri() + "/{drive_id}")
    monkeypatch.setitem(files.DRIVE_IDS, model_name, token)
    monkeypatch.setitem(files.CHECKSUMS, source_name, digest)
    monkeypatch.chdir(tmp_path)
    target = files.download_weights(model_name)
    assert target == Path("results", "pretrained_models", "srcnn-x2.pt")
    loaded = load_weights(target)
    assert loaded.architecture == legacy_model.architecture
    torch.testing.assert_close(loaded.state_dict(), legacy_model.state_dict())
    (release_dir / token).unlink()
    assert files.download_weights(model_name) == target


def test_download_bad_checksum_keeps_destination_clean(tmp_path, monkeypatch):
    """Reject downloaded bytes whose digest differs from the embedded manifest."""
    model_name = "srcnn-x4"
    source_name = files.MODEL_FILES[model_name]
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    token = "bad.pth.tar"
    (release_dir / token).write_bytes(b"truncated model")
    monkeypatch.setattr(files, "DOWNLOAD_URL_TEMPLATE", release_dir.as_uri() + "/{drive_id}")
    monkeypatch.setitem(files.DRIVE_IDS, model_name, token)
    monkeypatch.setitem(files.CHECKSUMS, source_name, "0" * 64)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="Checksum"):
        files.download_weights(model_name)
    assert not Path("results", "pretrained_models", "srcnn-x4.pt").exists()


def test_download_rejects_unknown_model(tmp_path, monkeypatch):
    """Reject unknown model names before any network request."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="Unknown model"):
        files.download_weights("srcnn-x9")
