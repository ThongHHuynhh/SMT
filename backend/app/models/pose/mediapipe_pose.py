"""Google MediaPipe hand and pose landmarkers (Apache-2.0), on the CPU.

Hands: 21 points each, from the hand landmarker. Body: optional, from the pose
landmarker (33 points, mapped to the COCO 17). Hands are attached to bodies by
wrist position. Needs ``uv sync --extra pose``.
"""

import atexit
import threading
from typing import Literal

import numpy as np

from app.models.pose import MEDIAPIPE_TO_BODY, assign_hands
from app.models.weights import Weights, fetch
from app.platform.types import Person

_BASE = "https://storage.googleapis.com/mediapipe-models"
HAND = Weights("mediapipe_hand_landmarker_v1.task",
               f"{_BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
               "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1")
BODY = {
    "lite": Weights(
        "mediapipe_pose_landmarker_lite_v1.task",
        f"{_BASE}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"),
    "full": Weights(
        "mediapipe_pose_landmarker_full_v1.task",
        f"{_BASE}/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
        "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"),
    "heavy": Weights(
        "mediapipe_pose_landmarker_heavy_v1.task",
        f"{_BASE}/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
        "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b"),
}
BodyModel = Literal["off", "lite", "full", "heavy"]


class MediaPipePose:
    def __init__(self, *, hands: int, people: int, body: BodyModel,
                 min_confidence: float) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        self._lock = threading.Lock()  # a landmarker must not run on two threads at once
        self._hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(fetch(HAND))),
            running_mode=vision.RunningMode.IMAGE, num_hands=hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence))
        self._body = None
        if body != "off":
            self._body = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(fetch(BODY[body]))),
                running_mode=vision.RunningMode.IMAGE, num_poses=people,
                min_pose_detection_confidence=min_confidence,
                min_pose_presence_confidence=min_confidence))
        self.model_id = (f"mediapipe-hands@{HAND.sha256[:8]}/n={hands}"
                         f"/body={body}@{BODY[body].sha256[:8] if body != 'off' else '-'}"
                         f"/people={people}/min={min_confidence}")
        # MediaPipe closes through a thread pool that Python shuts down before plain
        # atexit hooks run, so close earlier, with the thread-shutdown hooks.
        register = getattr(threading, "_register_atexit", atexit.register)
        register(self.close)

    def estimate(self, image: np.ndarray) -> list[Person]:
        import mediapipe as mp

        rgb = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=np.ascontiguousarray(image[:, :, ::-1]))
        with self._lock:
            hand_result = self._hands.detect(rgb)
            body_result = self._body.detect(rgb) if self._body is not None else None
        hands = []
        for landmarks, handedness in zip(hand_result.hand_landmarks, hand_result.handedness,
                                         strict=True):
            # No per-point score for hands: every point gets the hand's presence score.
            score = handedness[0].score
            points = np.array([(p.x, p.y, score) for p in landmarks], np.float32)
            hands.append((points, handedness[0].category_name.lower()))
        bodies = []
        for landmarks in body_result.pose_landmarks if body_result is not None else []:
            points = np.array([(landmarks[i].x, landmarks[i].y, landmarks[i].visibility or 0.0)
                               for i in MEDIAPIPE_TO_BODY], np.float32)
            bodies.append(points)
        people = assign_hands(bodies, hands)
        for person in people:
            for part in (person.body, person.left_hand, person.right_hand):
                if part is not None:
                    np.clip(part[:, 2], 0.0, 1.0, out=part[:, 2])
        return people

    def close(self) -> None:
        with self._lock:
            for landmarker in (self._hands, self._body):
                if landmarker is not None:
                    landmarker.close()
            self._hands = self._body = None  # type: ignore[assignment]
