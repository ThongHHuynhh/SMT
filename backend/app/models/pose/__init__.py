"""Pose models: one image in, the people in it out, in the shared keypoint layout
(``BODY_POINTS`` and ``HAND_POINTS`` in ``app.platform.types``).

Every model implements ``PoseEstimator``, with x and y as shares of the image it
was given. Nodes map them onto the camera frame.
"""

from typing import Protocol

import numpy as np

from app.platform.types import Person, Region

# MediaPipe Pose has 33 landmarks; these are the COCO 17 in BODY_POINTS order.
MEDIAPIPE_TO_BODY = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
# COCO-WholeBody (133 points, used by RTMW): body 0-16, left hand 91-111, right hand 112-132.
WHOLEBODY_BODY = slice(0, 17)
WHOLEBODY_LEFT_HAND = slice(91, 112)
WHOLEBODY_RIGHT_HAND = slice(112, 133)
LEFT_WRIST, RIGHT_WRIST = 9, 10  # in BODY_POINTS


class PoseEstimator(Protocol):
    @property
    def model_id(self) -> str:
        """Identifies the model files and every setting that changes the keypoints."""
        ...

    def estimate(self, image: np.ndarray) -> list[Person]:
        """``image``: H x W x 3 uint8 BGR."""
        ...


def to_camera(points: np.ndarray | None, region: Region) -> np.ndarray | None:
    """Map (x, y, conf) rows from shares of a cropped image to shares of the camera frame."""
    if points is None:
        return None
    rx, ry, rw, rh = region
    out = points.astype(np.float32, copy=True)
    out[:, 0] = rx + rw * out[:, 0]
    out[:, 1] = ry + rh * out[:, 1]
    return out


def person_to_camera(person: Person, region: Region) -> Person:
    return Person(to_camera(person.body, region), to_camera(person.left_hand, region),
                  to_camera(person.right_hand, region))


def assign_hands(bodies: list[np.ndarray], hands: list[tuple[np.ndarray, str]],
                 max_distance: float = 0.1) -> list[Person]:
    """Attach separately detected hands to bodies.

    ``hands``: (21 x 3 points, "left" or "right" as the model labelled it). A hand
    joins the body whose wrist of the same side is nearest to the hand's wrist,
    within ``max_distance`` (share of the image). Each body side takes one hand,
    closest pairs first. A hand that joins no body becomes a person of its own, so
    a hand is never dropped and never attached to the wrong arm.
    """
    pairs = []
    for h, (hand, side) in enumerate(hands):
        wrist_index = LEFT_WRIST if side == "left" else RIGHT_WRIST
        for b, body in enumerate(bodies):
            distance = float(np.hypot(*(hand[0, :2] - body[wrist_index, :2])))
            if distance <= max_distance:
                pairs.append((distance, h, b))
    taken_hands: set[int] = set()
    slots: dict[tuple[int, str], np.ndarray] = {}
    for _, h, b in sorted(pairs):
        side = hands[h][1]
        if h in taken_hands or (b, side) in slots:
            continue
        taken_hands.add(h)
        slots[(b, side)] = hands[h][0]
    people = [Person(body, slots.get((b, "left")), slots.get((b, "right")))
              for b, body in enumerate(bodies)]
    for h, (hand, side) in enumerate(hands):
        if h not in taken_hands:
            people.append(Person(None, hand, None) if side == "left" else Person(None, None, hand))
    return people
