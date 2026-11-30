"""Crash-safe file writes."""

import os
import tempfile
import time
from pathlib import Path


def write_temp(directory: Path, name: str, data: str | bytes) -> Path:
    """Write ``data`` to a fsynced temp file in ``directory`` and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data.encode("utf-8") if isinstance(data, str) else data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return Path(tmp)


def create_exclusive(path: Path, data: str | bytes) -> bool:
    """Write ``path`` complete or not at all. False if it already exists."""
    tmp = write_temp(path.parent, path.name, data)
    try:
        os.link(tmp, path)
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)


def replace_atomic(path: Path, data: str | bytes, attempts: int = 5) -> None:
    """Atomic replace. Retries briefly on Windows, where a reader holding the file blocks it."""
    tmp = write_temp(path.parent, path.name, data)
    try:
        for attempt in range(attempts):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == attempts - 1:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)
