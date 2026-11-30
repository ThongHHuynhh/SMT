"""Names that become file names: letters, digits, - and _, and never a Windows device name."""

import re

_NAME = re.compile(r"[A-Za-z0-9_\-]{1,64}")
_WINDOWS_DEVICES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
                    *(f"lpt{i}" for i in range(1, 10))}


def is_safe_name(name: str) -> bool:
    return bool(_NAME.fullmatch(name)) and name.lower() not in _WINDOWS_DEVICES


def check_safe_name(name: str) -> str:
    """Pydantic validator form: returns the name or raises ValueError."""
    if not is_safe_name(name):
        raise ValueError("use 1-64 letters, digits, - or _ (not a reserved device name)")
    return name
