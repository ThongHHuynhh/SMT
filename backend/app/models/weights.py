"""Model files downloaded on first use, pinned by SHA-256.

Both the download and the file kept on disk are checked against pinned hashes,
on every load. A file that does not match is never used: a bad download fails
loading, a changed file on disk is downloaded again. Zip archives are unpacked
to the one ``.onnx`` file they hold.
"""

import hashlib
import io
import threading
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from app.core.files import replace_atomic
from app.core.settings import get_settings

_lock = threading.Lock()


@dataclass(frozen=True, slots=True)
class Weights:
    name: str  # file name on disk (the .onnx name for zip archives)
    url: str
    sha256: str  # of the download (the zip for archives)
    file_sha256: str = ""  # of the file on disk when it differs from the download (archives)

    @property
    def disk_sha256(self) -> str:
        return self.file_sha256 or self.sha256


class WeightsError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(weights: Weights, root: Path | None = None) -> Path:
    """Path to the checked model file, downloading it first if missing or changed."""
    root = root or get_settings().models_dir
    target = root / weights.name
    with _lock:
        if target.exists() and _sha256_file(target) == weights.disk_sha256:
            return target
        root.mkdir(parents=True, exist_ok=True)
        try:
            request = urllib.request.Request(weights.url, headers={"User-Agent": "vi"})
            with urllib.request.urlopen(request, timeout=600) as response:
                data = response.read()
        except OSError as exc:
            raise WeightsError(f"cannot download {weights.url}: {exc}") from exc
        digest = hashlib.sha256(data).hexdigest()
        if digest != weights.sha256:
            raise WeightsError(f"{weights.url} has sha256 {digest}, expected {weights.sha256}")
        if weights.url.endswith(".zip"):
            data = _onnx_from_zip(data, weights.url)
            digest = hashlib.sha256(data).hexdigest()
            if digest != weights.disk_sha256:
                raise WeightsError(f"{weights.url}: unpacked model has sha256 {digest}, "
                                   f"expected {weights.disk_sha256}")
        replace_atomic(target, data)
        return target


def _onnx_from_zip(data: bytes, url: str) -> bytes:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = [m for m in archive.namelist() if m.endswith(".onnx")]
        if len(members) != 1:
            raise WeightsError(f"{url} holds {len(members)} .onnx files, expected 1")
        return archive.read(members[0])
