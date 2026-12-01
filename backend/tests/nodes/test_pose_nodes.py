import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from nodes.test_video_nodes import run

import app.nodes  # noqa: F401 - registers built-in nodes
from app.core.settings import get_settings
from app.models.pose import assign_hands, person_to_camera
from app.models.weights import Weights, WeightsError, fetch
from app.nodes.pose import TrackState, _track, due_frames
from app.platform.context import ExecutionMode, NodeContext, Services
from app.platform.graph import compile_graph, parse_graph
from app.platform.registry import default_registry
from app.platform.types import BODY_POINTS, HAND_POINTS, Clip, Person, PoseFrame, Poses
from app.runtime.jobs import summarize

REPO = Path(__file__).resolve().parents[3]


def hand_at(x: float, y: float) -> np.ndarray:
    points = np.zeros((len(HAND_POINTS), 3), np.float32)
    points[:] = (x, y, 0.9)
    return points


def body_with_wrists(left: tuple[float, float], right: tuple[float, float]) -> np.ndarray:
    points = np.full((len(BODY_POINTS), 3), (0.5, 0.5, 0.9), np.float32)
    points[BODY_POINTS.index("left_wrist"), :2] = left
    points[BODY_POINTS.index("right_wrist"), :2] = right
    return points


class OneHandAtCentre:
    """Test double: reports the frames it saw and one left hand at the image centre."""

    model_id = "test-centre"

    def __init__(self) -> None:
        self.seen: list[int] = []

    def estimate(self, image: np.ndarray) -> list[Person]:
        self.seen.append(int(image[0, 0, 0]))
        return [Person(left_hand=hand_at(0.5, 0.5))]


def numbered_clip(first: int, count: int, fps: float = 30.0, region=(0.0, 0.0, 1.0, 1.0)) -> Clip:
    frames = np.zeros((count, 4, 4, 3), np.uint8)
    frames[:, 0, 0, 0] = np.arange(first, first + count)  # frame number in pixel 0
    return Clip("cam0", frames, np.arange(first, first + count) / fps, region)


def ctx_with(state: TrackState) -> NodeContext:
    return NodeContext("pose", 0.0, ExecutionMode.PREVIEW, Services(), state)


def test_due_frames_keeps_spacing_and_never_repeats():
    ts = np.arange(0, 30) / 30  # 1 s at 30 fps

    first = due_frames(ts, None, fps=10)
    assert first == list(range(0, 30, 3))  # 0.1 s apart despite float frame times
    assert due_frames(ts, float(ts[first[-1]]), fps=10) == []  # same window again: nothing


def test_overlapping_windows_are_tracked_once_at_the_set_rate():
    state, estimator = TrackState(), OneHandAtCentre()
    for start in (0, 15, 30):  # 1 s windows every 0.5 s
        _track(ctx_with(state), numbered_clip(start, 30), estimator, fps=10)

    assert estimator.seen == list(range(0, 60, 3))


def test_a_restarted_source_is_tracked_again():
    state, estimator = TrackState(), OneHandAtCentre()
    _track(ctx_with(state), numbered_clip(30, 30), estimator, fps=10)
    estimator.seen.clear()

    out = _track(ctx_with(state), numbered_clip(0, 30), estimator, fps=10)

    assert estimator.seen == list(range(0, 30, 3))
    assert len(out["pose"].frames) == 10


def test_keypoints_are_mapped_back_through_crops():
    frames = np.zeros((1, 100, 200, 3), np.uint8)
    clip = Clip("cam0", frames, np.zeros(1))
    first, _ = run("preprocess.roi_crop", {"clip": clip},
                   {"x": 0.5, "y": 0.0, "width": 0.5, "height": 0.5})
    second, _ = run("preprocess.roi_crop", {"clip": first["clip"]},
                    {"x": 0.5, "y": 0.5, "width": 0.5, "height": 0.5})
    assert second["clip"].region == pytest.approx((0.75, 0.25, 0.25, 0.25))

    out = _track(ctx_with(TrackState()), second["clip"], OneHandAtCentre(), fps=10)

    hand = out["pose"].frames[0].people[0].left_hand
    assert hand[0, :2] == pytest.approx((0.875, 0.375))  # centre of the crop, in camera shares
    assert person_to_camera(Person(), (0.1, 0.1, 0.5, 0.5)) == Person()


def test_hands_join_the_nearest_wrist_of_the_same_side():
    near_left = (0.30, 0.50)
    bodies = [body_with_wrists(left=near_left, right=(0.10, 0.50)),
              body_with_wrists(left=(0.90, 0.50), right=(0.70, 0.50))]
    hands = [(hand_at(0.31, 0.50), "left"), (hand_at(0.71, 0.50), "right"),
             (hand_at(0.32, 0.50), "left")]  # a second left hand near body 0: no free slot

    people = assign_hands(bodies, hands)

    assert people[0].left_hand is hands[0][0] and people[0].right_hand is None
    assert people[1].right_hand is hands[1][0] and people[1].left_hand is None
    assert len(people) == 3 and people[2].body is None and people[2].left_hand is hands[2][0]


def test_far_hands_are_kept_as_their_own_person():
    body = body_with_wrists((0.1, 0.1), (0.2, 0.1))
    people = assign_hands([body], [(hand_at(0.9, 0.9), "right")])

    assert people[0].right_hand is None
    assert people[1].right_hand is not None and people[1].body is None


def test_pose_summary_holds_every_frame_for_the_overlay():
    out = _track(ctx_with(TrackState()), numbered_clip(0, 6), OneHandAtCentre(), fps=10)
    summary = summarize(out["pose"])

    assert isinstance(out["pose"], Poses)
    assert summary["model"] == "test-centre"
    assert [f["ts"] for f in summary["frames"]] == [0.0, 0.1]
    person = summary["frames"][0]["people"][0]
    assert person["body"] is None and person["right_hand"] is None
    assert person["left_hand"][0] == [0.5, 0.5, 0.9]
    json.dumps(summary)  # stored as JSON in the run file


def test_weights_are_checked_before_use(tmp_path):
    onnx = b"model bytes"
    archive = tmp_path / "w.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("dir/model.onnx", onnx)
    import hashlib
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    root = tmp_path / "models"

    with pytest.raises(WeightsError, match="sha256"):
        fetch(Weights("m.onnx", archive.as_uri(), "0" * 64), root)
    assert not (root / "m.onnx").exists()

    path = fetch(Weights("m.onnx", archive.as_uri(), digest,
                         file_sha256=hashlib.sha256(onnx).hexdigest()), root)
    assert path.read_bytes() == onnx


@pytest.mark.parametrize("name", ["pose-mediapipe", "pose-rtmw", "zones-hands"])
def test_example_pose_graphs_compile(name):
    graph = parse_graph(json.loads((REPO / "configs/graphs" / f"{name}.json").read_text("utf-8")))
    assert not compile_graph(graph, default_registry).warnings


def _weights_present(*names: str) -> bool:
    return all((get_settings().models_dir / n).exists() for n in names)


@pytest.mark.skipif("not __import__('importlib').util.find_spec('mediapipe')",
                    reason="needs the pose extra")
def test_mediapipe_finds_nobody_in_an_empty_frame():
    from app.models.pose.mediapipe_pose import BODY, HAND, MediaPipePose
    if not _weights_present(HAND.name, BODY["full"].name):
        pytest.skip("MediaPipe models not downloaded")
    model = MediaPipePose(hands=2, people=1, body="full", min_confidence=0.5)
    assert model.estimate(np.zeros((240, 320, 3), np.uint8)) == []


@pytest.mark.skipif("not __import__('importlib').util.find_spec('rtmlib')",
                    reason="needs the pose extra")
def test_rtmw_finds_nobody_in_an_empty_frame():
    from app.models.pose.rtmw import MODES, Rtmw
    det, _, pose, _ = MODES["balanced"]  # the example graph downloads these
    if not _weights_present(det.name, pose.name):
        pytest.skip("RTMW models not downloaded")
    model = Rtmw(mode="balanced", device="cpu", min_confidence=0.3)
    assert model.estimate(np.zeros((240, 320, 3), np.uint8)) == []  # not a made-up person


def test_a_restart_just_after_the_last_tracked_frame_is_seen():
    """The last tracked frame (0.90) can be older than the window end (0.99); a restarted
    source ending at 0.95 must still be tracked."""
    state, estimator = TrackState(), OneHandAtCentre()
    window = Clip("cam0", np.zeros((100, 4, 4, 3), np.uint8), np.arange(100) / 100.0)
    _track(ctx_with(state), window, estimator, fps=10)
    assert state.last_ts == pytest.approx(0.9)

    restarted = Clip("cam0", np.zeros((96, 4, 4, 3), np.uint8), np.arange(96) / 100.0)
    out = _track(ctx_with(state), restarted, estimator, fps=10)

    assert len(out["pose"].frames) == 10


def test_the_fps_cap_holds_for_a_slightly_faster_source():
    ts = np.arange(310) / 31.0  # 10 s at 31 fps, capped at 30
    assert len(due_frames(ts, None, fps=30)) <= 30 * 10  # was all 310 with a loose tolerance


def test_non_finite_keypoints_are_stored_as_valid_json():
    hand = hand_at(0.5, 0.5)
    hand[3] = (np.nan, np.inf, 0.9)
    summary = summarize(Poses("cam0", "m", (PoseFrame(0.0, (Person(left_hand=hand),)),)))

    point = summary["frames"][0]["people"][0]["left_hand"][3]
    assert point == [0.0, 0.0, 0.0]
    json.dumps(summary, allow_nan=False)


def test_a_changed_model_file_on_disk_is_downloaded_again(tmp_path):
    import hashlib
    source = tmp_path / "m.task"
    source.write_bytes(b"good model")
    weights = Weights("m.task", source.as_uri(), hashlib.sha256(b"good model").hexdigest())
    root = tmp_path / "models"
    fetch(weights, root)
    (root / "m.task").write_bytes(b"tampered")

    assert fetch(weights, root).read_bytes() == b"good model"


def test_an_unpacked_model_must_match_its_pin(tmp_path):
    import hashlib
    archive = tmp_path / "w.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("model.onnx", b"other model")
    weights = Weights("m.onnx", archive.as_uri(), hashlib.sha256(archive.read_bytes()).hexdigest(),
                      file_sha256=hashlib.sha256(b"model bytes").hexdigest())

    with pytest.raises(WeightsError, match="unpacked"):
        fetch(weights, tmp_path / "models")


def test_long_pose_runs_are_refused_before_they_start():
    from app.runtime.jobs import MAX_POSE_FRAMES, pose_frames
    graph = parse_graph(json.loads((REPO / "configs/graphs/pose-rtmw.json").read_text("utf-8")))
    compiled = compile_graph(graph, default_registry)

    assert pose_frames(compiled, duration_s=60, video_fps=30) == 600  # capped by fps=10
    assert pose_frames(compiled, duration_s=60, video_fps=5) == 300  # capped by the video
    assert pose_frames(compiled, duration_s=3600, video_fps=30) > MAX_POSE_FRAMES


@pytest.mark.skipif("not __import__('importlib').util.find_spec('rtmlib')",
                    reason="needs the pose extra")
@pytest.mark.parametrize("device", ["auto", "cuda"])
def test_rtmw_falls_back_to_cpu_only_when_auto(monkeypatch, tmp_path, device):
    import rtmlib

    from app.models.pose import rtmw

    class Session:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    class Model:
        def __init__(self, path, *, model_input_size, backend, device):
            if device == "cuda":
                raise RuntimeError("cudnn64_9.dll not found")
            self.session = Session()

    monkeypatch.setattr(rtmw, "fetch", lambda weights: tmp_path / weights.name)
    monkeypatch.setattr(rtmw, "_cuda_available", lambda: True)
    monkeypatch.setattr(rtmlib, "YOLOX", Model)
    monkeypatch.setattr(rtmlib, "RTMPose", Model)

    if device == "cuda":
        with pytest.raises(RuntimeError, match="could not start CUDA: cudnn64_9"):
            rtmw.Rtmw(mode="lightweight", device=device, min_confidence=0.3)
    else:
        assert rtmw.Rtmw(mode="lightweight", device=device, min_confidence=0.3).device == "cpu"
