"""Vision-language models: an image and a question in, a short text answer out.

Two ways to run Qwen3-VL 2B (Apache-2.0), both behind ``VisionModel``:

- in this process through transformers (pinned Hugging Face revision; GPU memory stays
  taken while the model is loaded), and
- through an OpenAI-compatible server on this machine (Ollama by default), which loads the
  model on demand and frees it when idle. The server address is the operator's
  ``VI_VLM_URL`` setting, never a graph setting, so a graph cannot send frames elsewhere.

A missing package, server or model is an error that says what to do; nothing answers in
the model's place.
"""

import base64
import time
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np

from app.models.detect import ModelUnavailable, to_rgb
from app.platform.priority import PriorityLock

QWEN3_VL_2B = ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203")
OLLAMA_QWEN3_VL_2B = "qwen3-vl:2b"
MAX_NEW_TOKENS = 24  # answers are a word or a short phrase


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    model_id: str
    latency_s: float
    truncated: bool = False  # generation stopped at the token limit


class VisionModel(Protocol):
    @property
    def model_id(self) -> str: ...

    def ask(self, image: np.ndarray, question: str, timeout_s: float,
            more: tuple[np.ndarray, ...] = (), max_tokens: int = MAX_NEW_TOKENS) -> Reply:
        """``image`` (and ``more``, later frames of the same moment, sent in order):
        H x W x 3 uint8 BGR. ``max_tokens`` bounds the answer (structured answers need
        more than the default word or two)."""
        ...


class TransformersQwen:
    """Qwen3-VL in this process. One question at a time per loaded model; a waiting Live
    question goes before a waiting editor question (``PriorityLock``)."""

    def __init__(self, *, device: str = "auto") -> None:
        try:
            import torch
            import transformers
        except ImportError as exc:
            raise ModelUnavailable("Qwen3-VL needs torch and transformers: run "
                                   "`uv sync --extra ml`") from exc
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ModelUnavailable("device 'cuda' requested but no CUDA GPU is available")
        repo, revision = QWEN3_VL_2B
        self._processor = transformers.AutoProcessor.from_pretrained(repo, revision=revision)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model: Any = transformers.Qwen3VLForConditionalGeneration.from_pretrained(
            repo, revision=revision, dtype=dtype, use_safetensors=True)
        self._model = model.to(device).eval()
        self._torch, self.device = torch, device
        self._lock = PriorityLock()
        self.model_id = f"qwen3-vl-2b@{revision[:8]}"

    def ask(self, image: np.ndarray, question: str, timeout_s: float,
            more: tuple[np.ndarray, ...] = (), max_tokens: int = MAX_NEW_TOKENS) -> Reply:
        """``timeout_s`` is enforced by the async node that calls this, not here."""
        pictures = [{"type": "image", "image": to_rgb(i)} for i in (image, *more)]
        messages = [{"role": "user", "content": [*pictures, {"type": "text", "text": question}]}]
        with self._lock.hold():
            started = time.monotonic()
            inputs = self._processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                return_tensors="pt").to(self.device)
            with self._torch.inference_mode():
                generated = self._model.generate(**inputs, max_new_tokens=max_tokens,
                                                 do_sample=False)
            new_tokens = generated[:, inputs["input_ids"].shape[1]:]
            text = self._processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
            truncated = int(new_tokens.shape[1]) >= max_tokens
            return Reply(text.strip(), self.model_id, time.monotonic() - started, truncated)


class ServerVision:
    """A vision model behind an OpenAI-compatible ``/chat/completions`` endpoint."""

    def __init__(self, *, base_url: str, model: str, transport: Any = None) -> None:
        self.base_url, self.model, self.transport = base_url, model, transport
        self.model_id = f"{model}@server"

    def ask(self, image: np.ndarray, question: str, timeout_s: float,
            more: tuple[np.ndarray, ...] = (), max_tokens: int = MAX_NEW_TOKENS) -> Reply:
        from app.assist.providers import Message, OpenAICompatible, ProviderError

        jpegs = []
        for picture in (image, *more):
            ok, jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise ValueError("could not encode the crop as JPEG")
            jpegs.append(jpeg.tobytes())
        provider = OpenAICompatible("local", base_url=self.base_url, model=self.model,
                                    api_key=None, timeout_s=max(timeout_s / 2, 1.0),
                                    transport=self.transport)
        try:
            done = provider.complete("", [Message("user", question, images=tuple(jpegs))],
                                     json_mode=False, max_tokens=max_tokens)
        except ProviderError as exc:
            if "cut off" in str(exc):  # finish_reason "length": a truncated answer
                return Reply("", f"{self.model}@server", 0.0, truncated=True)
            raise ModelUnavailable(str(exc)) from exc
        return Reply(done.text.strip(), f"{done.model}@server", done.elapsed_s)


def jpeg_data_url(data: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
