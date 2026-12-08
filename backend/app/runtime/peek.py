"""Looking at what flows through a wire: a short JSON-safe summary of any port value, and the
picture it carries (if any), for the editor's node cards, Probe nodes and the Viewer."""

import dataclasses
import math
from collections.abc import Mapping
from enum import Enum
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel

from app.platform.types import Clip

PREVIEW_SIDE = 320
VIEWER_SIDE = 1280
JPEG_QUALITY = 80


@dataclasses.dataclass(frozen=True, slots=True)
class Budget:
    depth: int = 3
    items: int = 5
    text: int = 200


CARD = Budget()
PROBE = Budget(depth=6, items=20, text=2000)


def summarize(value: Any, budget: Budget = CARD, depth: int = 0) -> Any:
    """A JSON-safe view of ``value``: numbers, text, lists and dicts, arrays as their shape,
    long lists as their length and first items, deep nesting cut with "…"."""
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return value if len(value) <= budget.text else value[:budget.text] + "…"
    if isinstance(value, Enum):
        return summarize(value.value, budget, depth)
    if isinstance(value, np.ndarray):
        return {"array": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return summarize(value.item(), budget, depth)
    if depth >= budget.depth:
        return "…"
    if isinstance(value, Clip):
        h, w = value.frames.shape[1:3]
        return {"type": "Clip", "camera": value.camera_id, "frames": len(value),
                "size": [int(w), int(h)], "from": round(value.t_start, 3),
                "to": round(value.t_end, 3), "region": [round(v, 4) for v in value.region],
                "session": value.session}
    if isinstance(value, BaseModel):
        return summarize(value.model_dump(mode="json"), budget, depth)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        out: dict[str, Any] = {"type": type(value).__name__}
        for f in dataclasses.fields(value):
            item = getattr(value, f.name)
            if item is None or item == () or item == {}:
                continue
            out[f.name] = summarize(item, budget, depth + 1)
        return out
    if isinstance(value, Mapping):
        keys = list(value)[:budget.items]
        out = {str(k): summarize(value[k], budget, depth + 1) for k in keys}
        if len(value) > budget.items:
            out["…"] = f"{len(value) - budget.items} more"
        return out
    if isinstance(value, list | tuple | set | frozenset):
        items = list(value)
        shown = [summarize(v, budget, depth + 1) for v in items[:budget.items]]
        return shown if len(items) <= budget.items else {"len": len(items), "first": shown}
    text = repr(value)
    return text if len(text) <= budget.text else text[:budget.text] + "…"


def picture_of(value: Any, depth: int = 0) -> np.ndarray | None:
    """The picture a value carries: a clip's newest frame, a crop or frame's image, the newest
    evidence image, or the first such picture in a list or batch."""
    if depth > 3 or value is None:
        return None
    if isinstance(value, Clip):
        return value.frames[-1]
    if isinstance(value, np.ndarray):
        return value if value.ndim == 3 and value.dtype == np.uint8 else None
    image = getattr(value, "image", None)
    if isinstance(image, np.ndarray):
        return image
    images = getattr(value, "images", None)
    if isinstance(images, tuple) and images and isinstance(images[-1], np.ndarray):
        return images[-1]
    items = getattr(value, "items", None)
    if isinstance(items, tuple):
        value = items
    if isinstance(value, list | tuple):
        for item in value[:5]:
            found = picture_of(item, depth + 1)
            if found is not None:
                return found
    return None


def jpeg(image: np.ndarray, max_side: int) -> bytes | None:
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return data.tobytes() if ok else None
