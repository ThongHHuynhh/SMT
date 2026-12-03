"""The three detector candidates for G5b, through Hugging Face transformers.

| Model | Licence (model card) | Scores |
|---|---|---|
| OWLv2 base ensemble (Google) | Apache-2.0 | yes |
| Grounding DINO tiny (IDEA Research) | Apache-2.0 | yes |
| Florence-2 base (Microsoft; florence-community conversion) | MIT | none |
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

from app.models.detect import ModelUnavailable, clamp_box, load, to_rgb
from app.platform.types import Detection

OWLV2 = ("google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d")
GROUNDING_DINO = ("IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71")
FLORENCE2 = ("florence-community/Florence-2-base", "00921df66db728a9ceb750f5eca43e5c203a2051")


def _transformers(name: str) -> Any:
    try:
        import transformers
    except ImportError as exc:
        raise ModelUnavailable(f"{name} needs torch and transformers: run "
                               "`uv sync --extra ml`") from exc
    return transformers


OWLV2_MAX_TOKENS = 16  # CLIP text positions of the OWLv2 checkpoint, start and end included
GROUNDING_DINO_MAX_TOKENS = 256


def prompt_spans(lengths: list[int]) -> list[tuple[int, int]]:
    """Token positions of each prompt in Grounding DINO's text ``[CLS] a . b . [SEP]``,
    from each prompt's own token count."""
    spans, start = [], 1
    for n in lengths:
        spans.append((start, start + n))
        start += n + 1
    return spans


def boxes_from(pixel_boxes: list[Sequence[float]], label: str, score: float | None,
               width: int, height: int) -> list[Detection]:
    found = []
    for pixels in pixel_boxes:
        box = clamp_box(pixels, width, height)
        if box is not None:
            found.append(Detection(label, score, box))
    return found


def polygon_box(polygon: Any) -> list[float] | None:
    """Enclosing pixel box of a Florence polygon (a flat or nested list of x, y numbers)."""
    flat: list[float] = []
    stack = [polygon]
    while stack:
        item = stack.pop()
        if isinstance(item, list | tuple):
            stack.extend(reversed(item))
        else:
            flat.append(float(item))
    if len(flat) < 4 or len(flat) % 2:
        return None
    xs, ys = flat[0::2], flat[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


class Owlv2Detector:
    def __init__(self, *, device: str = "auto") -> None:
        tf = _transformers("OWLv2")
        self._model, self._processor, self.device, self._torch = load(
            *OWLV2, device, tf.Owlv2ForObjectDetection, tf.Owlv2Processor, "OWLv2")
        self.model_id = f"owlv2-base-ensemble@{OWLV2[1][:8]}"

    def detect(self, image: np.ndarray, prompts: list[str], threshold: float) -> list[Detection]:
        for prompt in prompts:
            if len(self._processor.tokenizer(prompt).input_ids) > OWLV2_MAX_TOKENS:
                raise ValueError(f"object name {prompt!r} is too long for OWLv2 (at most "
                                 f"{OWLV2_MAX_TOKENS} tokens, about 10 words)")
        h, w = image.shape[:2]
        side = max(h, w)  # OWLv2 pads the image to a square at the bottom and right
        inputs = self._processor(text=[prompts], images=to_rgb(image),
                                 return_tensors="pt").to(self.device)
        with self._torch.inference_mode():
            outputs = self._model(**inputs)
        result = self._processor.post_process_grounded_object_detection(
            outputs, threshold=threshold, target_sizes=[(side, side)], text_labels=[prompts])[0]
        found = []
        for box, score, label in zip(result["boxes"], result["scores"], result["labels"],
                                     strict=True):
            found += boxes_from([box.tolist()], prompts[int(label)], float(score), w, h)
        return found


class GroundingDinoDetector:
    def __init__(self, *, device: str = "auto") -> None:
        tf = _transformers("Grounding DINO")
        self._model, self._processor, self.device, self._torch = load(
            *GROUNDING_DINO, device, tf.AutoModelForZeroShotObjectDetection,
            tf.AutoProcessor, "Grounding DINO")
        self.model_id = f"grounding-dino-tiny@{GROUNDING_DINO[1][:8]}"

    def detect(self, image: np.ndarray, prompts: list[str], threshold: float) -> list[Detection]:
        """Each box goes to the prompt whose own tokens score highest for it, so prompts
        sharing a word ("red cup", "blue cup") are told apart by the model, not guessed."""
        h, w = image.shape[:2]
        names = [p.strip().lower().rstrip(".") for p in prompts]
        tokenizer = self._processor.tokenizer
        lengths = [len(tokenizer(n, add_special_tokens=False).input_ids) for n in names]
        if not all(lengths):
            raise ValueError("an object name has no words Grounding DINO can read")
        if sum(lengths) + len(lengths) + 2 > GROUNDING_DINO_MAX_TOKENS:
            raise ValueError(f"object names are too long for Grounding DINO together (at most "
                             f"{GROUNDING_DINO_MAX_TOKENS} tokens): use fewer or shorter names")
        text = " ".join(f"{n}." for n in names)  # "a. b."
        inputs = self._processor(images=to_rgb(image), text=text,
                                 return_tensors="pt").to(self.device)
        if inputs.input_ids.shape[1] != sum(lengths) + len(lengths) + 2:
            raise RuntimeError("Grounding DINO: the text tokens do not line up with the names")
        torch = self._torch
        with torch.inference_mode():
            outputs = self._model(**inputs)
            token_scores = outputs.logits[0].sigmoid()  # queries x text positions
            per_prompt = torch.stack([token_scores[:, a:b].max(dim=1).values
                                      for a, b in prompt_spans(lengths)], dim=1)
            scores, best = per_prompt.max(dim=1)
            keep = scores >= threshold
            cx, cy, bw, bh = outputs.pred_boxes[0][keep].float().unbind(-1)  # shares
            pixels = torch.stack([(cx - bw / 2) * w, (cy - bh / 2) * h,
                                  (cx + bw / 2) * w, (cy + bh / 2) * h], dim=-1).tolist()
            kept = list(zip(scores[keep].tolist(), best[keep].tolist(), strict=True))
        found = []
        for box, (score, index) in zip(pixels, kept, strict=True):
            found += boxes_from([box], prompts[index], float(score), w, h)
        return found


class Florence2Detector:
    TASK = "<OPEN_VOCABULARY_DETECTION>"

    def __init__(self, *, device: str = "auto") -> None:
        tf = _transformers("Florence-2")
        self._model, self._processor, self.device, self._torch = load(
            *FLORENCE2, device, tf.Florence2ForConditionalGeneration, tf.AutoProcessor,
            "Florence-2")
        self.model_id = f"florence2-base@{FLORENCE2[1][:8]}"

    def detect(self, image: np.ndarray, prompts: list[str], threshold: float) -> list[Detection]:
        """One pass per prompt. Florence-2 gives no scores, so ``threshold`` is unused."""
        h, w = image.shape[:2]
        picture = to_rgb(image)
        found: list[Detection] = []
        for prompt in prompts:
            inputs = self._processor(text=self.TASK + prompt, images=picture,
                                     return_tensors="pt").to(self.device)
            with self._torch.inference_mode():
                generated = self._model.generate(**inputs, max_new_tokens=256, num_beams=3,
                                                 do_sample=False)
            text = self._processor.batch_decode(generated, skip_special_tokens=False)[0]
            parsed = self._processor.post_process_generation(text, task=self.TASK,
                                                             image_size=(w, h))[self.TASK]
            found += florence_boxes(parsed, prompt, w, h)
        return found


def florence_boxes(parsed: dict[str, Any], prompt: str, width: int, height: int
                   ) -> list[Detection]:
    """Boxes from Florence's parsed reply: its boxes, and the enclosing box of each polygon
    (the parser returns an object as a polygon when the model wrote it that way)."""
    pixel_boxes: list[Sequence[float]] = [list(b) for b in parsed.get("bboxes", [])]
    for polygon in parsed.get("polygons", []):
        box = polygon_box(polygon)
        if box is not None:
            pixel_boxes.append(box)
    return boxes_from(pixel_boxes, prompt, None, width, height)
