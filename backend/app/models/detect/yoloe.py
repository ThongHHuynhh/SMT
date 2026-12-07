"""YOLOE (Ultralytics): real-time open-vocabulary detector, object names in, boxes out.

Weights and the MobileCLIP 2 text encoder come from the Ultralytics assets release,
downloaded on first use into the models folder and pinned by SHA-256 (``weights.fetch``),
and handed to Ultralytics as full paths. Ultralytics is always kept offline, never installs
packages and sends no usage events: ``YOLO_OFFLINE`` / ``YOLO_AUTOINSTALL`` are set before
its import, and its flags are switched off again after the import in case something loaded
it earlier with other settings. The text encoder is only loaded to turn new object names into
prompt embeddings and freed afterwards, so it holds no GPU memory between changes.

Licence: AGPL-3.0 (code and weights). Fine for internal use; a closed commercial product
needs an Ultralytics enterprise licence.
"""

import os
import threading
from typing import Any

import numpy as np

from app.models.detect import ModelUnavailable, clamp_box
from app.models.weights import Weights, fetch
from app.platform.types import Detection

_RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
YOLOE_WEIGHTS = {
    "yoloe-26s": Weights("yoloe-26s-seg.pt", _RELEASE + "yoloe-26s-seg.pt",
                         "48f24206bc8680d60cbbfa296b0140da849669b9515058b72f5a945142df0654"),
    "yoloe-26m": Weights("yoloe-26m-seg.pt", _RELEASE + "yoloe-26m-seg.pt",
                         "585f5ec9028fd358035da8d860c27c56be285a795cba2076fba536a4391c2c83"),
}
# Text encoders by the checkpoint's ``text_model`` name.
TEXT_ENCODERS = {
    "mobileclip2:b": Weights("mobileclip2_b.ts", _RELEASE + "mobileclip2_b.ts",
                             "35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f"),
}


def _ultralytics() -> tuple[Any, Any, Any]:
    os.environ["YOLO_OFFLINE"] = "true"  # read once, when Ultralytics is first imported
    os.environ["YOLO_AUTOINSTALL"] = "false"
    try:
        import torch
        from ultralytics import YOLOE
        from ultralytics.nn.text_model import MobileCLIPTS
        from ultralytics.utils import checks, events
    except ImportError as exc:
        raise ModelUnavailable("YOLOE needs torch, ultralytics and clip: run "
                               "`uv sync --extra ml --extra yoloe`") from exc
    lock_down(checks, events)
    return torch, YOLOE, MobileCLIPTS


def lock_down(checks: Any, events: Any) -> None:
    """Switch off Ultralytics' package installs, online checks and usage events, also when
    it was imported before with them on (its flags are read at import time)."""
    checks.AUTOINSTALL = False
    checks.ONLINE = False
    events.ONLINE = False
    collector = getattr(events, "events", None)
    if collector is not None:
        collector.enabled = False


class YoloeDetector:
    """One YOLOE checkpoint on one device. Not thread safe: the block wraps it in a lock."""

    def __init__(self, name: str, *, device: str = "auto", image_size: int = 640) -> None:
        if name not in YOLOE_WEIGHTS:
            raise ValueError(f"unknown YOLOE model {name!r}")
        torch, yoloe_cls, self._text_cls = _ultralytics()
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ModelUnavailable("device 'cuda' requested but no CUDA GPU is available")
        weights = YOLOE_WEIGHTS[name]
        self._model = yoloe_cls(str(fetch(weights)))
        self._model.to(device)
        text_model = getattr(self._model.model, "text_model", None)
        if text_model not in TEXT_ENCODERS:
            raise ModelUnavailable(f"{name}: unsupported text encoder {text_model!r}")
        self._text_weights = TEXT_ENCODERS[text_model]
        self._torch, self.device, self.image_size = torch, device, image_size
        self._classes: tuple[str, ...] | None = None
        self.model_id = f"{name}@{weights.sha256[:8]}/{image_size}"

    def _set_classes(self, prompts: list[str]) -> None:
        if tuple(prompts) == self._classes:
            return
        inner = self._model.model
        param_device = next(inner.parameters()).device
        inner.clip_model = self._text_cls(param_device, weight=str(fetch(self._text_weights)))
        try:
            embeddings = inner.get_text_pe(list(prompts), cache_clip_model=True)
            self._model.set_classes(list(prompts), embeddings)
        finally:
            inner.clip_model = None  # the text encoder is only needed for new names
            if self.device == "cuda":
                self._torch.cuda.empty_cache()
        self._classes = tuple(prompts)

    def detect(self, image: np.ndarray, prompts: list[str], threshold: float) -> list[Detection]:
        """``image``: H x W x 3 uint8 BGR (what Ultralytics expects for arrays)."""
        self._set_classes(prompts)
        result = self._model.predict(image, conf=threshold, imgsz=self.image_size,
                                     device=self.device, verbose=False)[0]
        height, width = image.shape[:2]
        boxes = result.boxes
        found: list[Detection] = []
        for xyxy, cls, score in zip(boxes.xyxy.tolist(), boxes.cls.tolist(),
                                    boxes.conf.tolist(), strict=True):
            index = int(cls)
            box = clamp_box(xyxy, width, height)
            if box is None or not 0 <= index < len(prompts):
                continue
            found.append(Detection(prompts[index], float(score), box))
        return found


_lock = threading.Lock()  # one YOLOE load at a time (two blocks asking at once)


def load_yoloe(name: str, device: str, image_size: int) -> YoloeDetector:
    with _lock:
        return YoloeDetector(name, device=device, image_size=image_size)
