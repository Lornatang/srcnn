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
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
from pickle import UnpicklingError
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from srcnn.config import PRETRAINED_DIR

DOWNLOAD_URL_TEMPLATE = "https://drive.google.com/uc?export=download&id={drive_id}"
MODEL_FILES = {
    "srcnn-x2": "srcnn_x2-T91-7d6e0623.pth.tar",
    "srcnn-x3": "srcnn_x3-T91-919a959c.pth.tar",
    "srcnn-x4": "srcnn_x4-T91-7c460643.pth.tar",
}
DRIVE_IDS = {
    "srcnn-x2": "1M5tN7eW4PFHh2yjrFl7Dzee42H_r7kst",
    "srcnn-x3": "1WSVjm4Z04UwW3_N4VkwJRSvLi2Ci-kxc",
    "srcnn-x4": "1EWanStlxbaJSvzBwElK1fhcCntCNaGLh",
}
CHECKSUMS = {
    name: digest
    for digest, name in (line.split() for line in files("srcnn").joinpath("SHA256SUMS").read_text(encoding="utf-8").splitlines() if line.strip())
}


@contextmanager
def stage_output_file(path: Path) -> Iterator[Path]:
    """Stage a file on the target volume, discarding incomplete writes.

    Args:
        path (Path): Final location of the artifact.

    Yields:
        Path: Temporary file path to write and verify before leaving the context.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _valid_cached_weights(path: Path, scale: int) -> bool:
    """Check that an existing standalone weight file builds the expected SRCNN.

    Args:
        path (Path): Candidate standalone weight file.
        scale (int): Expected upscaling factor.

    Returns:
        bool: Whether the file loads strictly with the expected architecture.
    """
    if not path.is_file():
        return False
    from srcnn.utils.checkpoint import load_weights

    try:
        model = load_weights(path)
    except (OSError, RuntimeError, ValueError, EOFError, UnpicklingError):
        return False
    return model.architecture.get("scale") == scale


def download_weights(model: str) -> Path:
    """Fetch a legacy SRCNN checkpoint, verify it and convert it to standalone weights.

    Verified converted files in results/pretrained_models/ are reused without
    contacting the network.

    Args:
        model (str): Model name such as srcnn-x2.

    Returns:
        Path: Path to the verified standalone weight file.

    Raises:
        ValueError: If the model name is unknown or the downloaded file fails verification.
    """
    if model not in MODEL_FILES or model not in DRIVE_IDS:
        raise ValueError(f"Unknown model: {model}")
    source_name = MODEL_FILES[model]
    if source_name not in CHECKSUMS:
        raise ValueError(f"Missing checksum for: {source_name}")
    scale = int(model.rsplit("x", 1)[1])
    target = Path(PRETRAINED_DIR, f"{model}.pt")
    if _valid_cached_weights(target, scale):
        return target

    url = DOWNLOAD_URL_TEMPLATE.format(drive_id=DRIVE_IDS[model])
    expected = CHECKSUMS[source_name]
    source_path: Path | None = None
    try:
        with NamedTemporaryFile(suffix=".pth.tar", delete=False) as handle:
            source_path = Path(handle.name)
        digest = hashlib.sha256()
        request = Request(url, headers={"User-Agent": "srcnn/0.1"})
        with urlopen(request, timeout=90) as response, source_path.open("wb") as output:
            while block := response.read(1024 * 1024):
                digest.update(block)
                output.write(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {source_name}")
        from srcnn.utils.checkpoint import convert_legacy_checkpoint

        return convert_legacy_checkpoint(source_path, target, scale=scale)
    finally:
        if source_path is not None:
            source_path.unlink(missing_ok=True)
