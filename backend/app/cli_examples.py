"""``vi examples``: build example sets for Match examples (``logic.match_examples``).

    vi examples add --set glasses --label model-a --image a1.jpg a2.jpg
    vi examples add --set glasses --label model-b --video desk.mp4 --ts 12.5 --box 0.4 0.6 0.6 0.8
    vi examples list

``--box`` is x0 y0 x1 y1 as shares of the video frame (as the Run page shows boxes).
"""

import argparse
import json
from typing import Any

import cv2

from app.cli_detect import _video_path
from app.core.settings import Settings
from app.learning.examples import add_picture, list_sets


def _crop_from_video(args: argparse.Namespace, settings: Settings) -> Any:
    x0, y0, x1, y1 = args.box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("--box is x0 y0 x1 y1 with 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    cap = cv2.VideoCapture(str(_video_path(args.video, settings)))
    cap.set(cv2.CAP_PROP_POS_MSEC, args.ts * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise ValueError(f"no frame at {args.ts:.2f} s")
    h, w = frame.shape[:2]
    return frame[round(y0 * h):round(y1 * h), round(x0 * w):round(x1 * w)]


def cmd_add(args: argparse.Namespace, settings: Settings) -> int:
    root = settings.data_dir / "examples"
    images = []
    if args.video:
        if args.ts is None or args.box is None:
            raise ValueError("--video needs --ts and --box")
        images.append(_crop_from_video(args, settings))
    for path in args.image or []:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot read picture {path}")
        images.append(image)
    if not images:
        raise ValueError("give --image files or --video with --ts and --box")
    for image in images:
        print(add_picture(root, args.set, args.label, image))
    return 0


def cmd_list(args: argparse.Namespace, settings: Settings) -> int:
    print(json.dumps(list_sets(settings.data_dir / "examples"), indent=2))
    return 0


def add_example_commands(sub: Any) -> None:
    examples = sub.add_parser("examples", help="example pictures for Match examples")
    actions = examples.add_subparsers(dest="action", required=True)
    add = actions.add_parser("add", help="add pictures of one item to a set")
    add.add_argument("--set", required=True)
    add.add_argument("--label", required=True, help="the item's name, e.g. model-a")
    add.add_argument("--image", nargs="+", help="cropped picture files")
    add.add_argument("--video", help="video file or library video id to crop from")
    add.add_argument("--ts", type=float, help="seconds into the video")
    add.add_argument("--box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                     help="crop as shares of the frame")
    add.set_defaults(func=cmd_add)
    show = actions.add_parser("list", help="sets, labels and picture counts")
    show.set_defaults(func=cmd_list)
