"""RTMW whole-body pose (OpenMMLab, Apache-2.0 code) through rtmlib and ONNX Runtime.

A YOLOX person detector finds people; RTMW then gives 133 points per person, of
which the body (17) and both hands (21 each) are kept. GPU when available.
Needs ``uv sync --extra pose``; GPU also needs the ``ml`` extra, whose torch
install provides the CUDA 12 and cuDNN libraries ONNX Runtime loads.
"""

import threading
from typing import Literal

import numpy as np

from app.models.pose import WHOLEBODY_BODY, WHOLEBODY_LEFT_HAND, WHOLEBODY_RIGHT_HAND
from app.models.weights import Weights, fetch
from app.platform.types import Person

_MMPOSE = "https://download.openmmlab.com/mmpose/v1/projects"
YOLOX_TINY = Weights("yolox_tiny_humanart_6f3252f9.onnx",
                     f"{_MMPOSE}/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
                     "36e09ca555916253fa1b5d51bec01e48e98e1f0af966c51ce3e844d8c8fc4cfc",
                     "ceb11c07298f95c50d7c5abeb906d03340c85f23aa79e3e66966e7fb6c307250")
YOLOX_M = Weights("yolox_m_humanart_c2c7a14a.onnx",
                  f"{_MMPOSE}/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
                  "a000224fd8ba283202bc62d4a5fcdfe353adb9f468777dbac1ea2ada2093adde",
                  "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23")
RTMW_L_256 = Weights(
    "rtmw_dw_l_m_256x192_20231122.onnx",
    f"{_MMPOSE}/rtmw/onnx_sdk/rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip",
    "a6d08a575c9d8b8da7ce6c13e1c7341047fca35594a6d35de04b739eba51139c",
    "68db326c5c6f3273456f803eae0faf5440478369f2c3ee67258d2f36512e8d76")
RTMW_X_256 = Weights(
    "rtmw_dw_x_l_256x192_20231122.onnx",
    f"{_MMPOSE}/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip",
    "1e3e77558dfc199129bfff1c583e51b4ee190914de6ae30688243c20163c148c",
    "9a9bc17c13ff0a1e37507f45a037a21bc410cd08374b0e664c57d0080843aa58")
RTMW_X_384 = Weights(
    "rtmw_dw_x_l_384x288_20231122.onnx",
    f"{_MMPOSE}/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip",
    "a87e1af41a0a067776dba7d46e1c21c8f6e9f18e247e0e606718dd1f31e96ffd",
    "bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054")
Mode = Literal["lightweight", "balanced", "performance"]
# mode -> (detector, detector input size, pose model, pose input size as width, height)
MODES: dict[str, tuple[Weights, tuple[int, int], Weights, tuple[int, int]]] = {
    "lightweight": (YOLOX_TINY, (416, 416), RTMW_L_256, (192, 256)),
    "balanced": (YOLOX_M, (640, 640), RTMW_X_256, (192, 256)),
    "performance": (YOLOX_M, (640, 640), RTMW_X_384, (288, 384)),
}
Device = Literal["auto", "cuda", "cpu"]


def _cuda_available() -> bool:
    try:
        import torch  # loads the CUDA 12 / cuDNN DLLs ONNX Runtime needs
    except ImportError:
        return False
    import onnxruntime as ort

    return bool(torch.cuda.is_available()) and \
        "CUDAExecutionProvider" in ort.get_available_providers()


class Rtmw:
    def __init__(self, *, mode: Mode, device: Device, min_confidence: float) -> None:
        from rtmlib import YOLOX, RTMPose

        use_cuda = device == "cuda" or (device == "auto" and _cuda_available())
        if device == "cuda" and not _cuda_available():
            raise RuntimeError("RTMW: CUDA requested but not available to ONNX Runtime "
                               "(needs an NVIDIA GPU and `uv sync --extra ml --extra pose`)")
        det_weights, det_size, pose_weights, pose_size = MODES[mode]
        det_path, pose_path = str(fetch(det_weights)), str(fetch(pose_weights))

        def load(ort_device: str) -> tuple[YOLOX, RTMPose]:
            return (YOLOX(det_path, model_input_size=det_size, backend="onnxruntime",
                          device=ort_device),
                    RTMPose(pose_path, model_input_size=pose_size, backend="onnxruntime",
                            device=ort_device))

        self.device = "cuda" if use_cuda else "cpu"
        try:
            self._detector, self._pose = load(self.device)
            on_gpu = all(s.get_providers()[0] == "CUDAExecutionProvider"
                         for s in (self._detector.session, self._pose.session))
            failure = None if on_gpu or not use_cuda else "ONNX Runtime fell back to the CPU"
        except Exception as exc:  # e.g. a CUDA library failed to load
            if not use_cuda:
                raise
            failure = str(exc)
        if failure is not None:
            if device == "cuda":
                raise RuntimeError(f"RTMW: could not start CUDA: {failure}")
            self.device = "cpu"  # auto: the CPU still works, only slower
            self._detector, self._pose = load(self.device)
        self._lock = threading.Lock()
        self.min_confidence = min_confidence
        self.model_id = (f"rtmw-{mode}@{pose_weights.sha256[:8]}+{det_weights.sha256[:8]}"
                         f"/min={min_confidence}")

    def estimate(self, image: np.ndarray) -> list[Person]:
        height, width = image.shape[:2]
        with self._lock:
            boxes = self._detector(image)
            if len(boxes) == 0:
                return []  # rtmlib would otherwise pose the whole image as one person
            keypoints, scores = self._pose(image, bboxes=boxes)
        points = np.concatenate([keypoints / (width, height), scores[..., None]], axis=-1)
        points = points.astype(np.float32)
        np.clip(points[..., 2], 0.0, 1.0, out=points[..., 2])  # RTMW scores can pass 1
        return [Person(self._part(p[WHOLEBODY_BODY]), self._part(p[WHOLEBODY_LEFT_HAND]),
                       self._part(p[WHOLEBODY_RIGHT_HAND])) for p in points]

    def _part(self, points: np.ndarray) -> np.ndarray | None:
        """None when the part is not seen: no point reaches ``min_confidence``."""
        return points if float(points[:, 2].max()) >= self.min_confidence else None
