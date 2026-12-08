"""What a graph needs from its cameras: which cameras it reads, how much history, and which
cameras play a library video or picture (Video / image nodes)."""

from app.platform.graph import CompiledGraph

WINDOW_NODE = "input.window"
MEDIA_NODE = "input.media"
WINDOW_NODES = (WINDOW_NODE, MEDIA_NODE)  # both read a window of one camera's frames


class GraphInputError(ValueError):
    pass


def _windows(compiled: CompiledGraph) -> list:
    return [node for node in compiled.nodes
            if node.spec.type in WINDOW_NODES and hasattr(node.params, "camera_id")]


def window_camera(compiled: CompiledGraph) -> str:
    """The one camera the graph's window nodes read (``cam0`` when there is none)."""
    cameras = {str(node.params.camera_id) for node in _windows(compiled)}
    if len(cameras) > 1:
        raise GraphInputError(f"a video replay feeds one camera, but the graph reads "
                              f"{sorted(cameras)}")
    return cameras.pop() if cameras else "cam0"


def window_seconds(compiled: CompiledGraph, default: float = 2.0) -> float:
    """The longest window any node asks for."""
    seconds = [float(node.params.seconds) for node in _windows(compiled)
               if hasattr(node.params, "seconds")]
    return max(seconds) if seconds else default


def window_cameras(compiled: CompiledGraph) -> list[str]:
    """Every camera the graph's window nodes read, in graph order (``cam0`` when none)."""
    cameras = [str(node.params.camera_id) for node in _windows(compiled)]
    return list(dict.fromkeys(cameras)) or ["cam0"]


def media_cameras(compiled: CompiledGraph) -> dict[str, str]:
    """Camera id -> library video id, for cameras a Video / image node plays."""
    out: dict[str, str] = {}
    for node in compiled.nodes:
        if node.spec.type != MEDIA_NODE:
            continue
        camera = str(getattr(node.params, "camera_id", "cam0"))
        video = str(getattr(node.params, "video", ""))
        if out.get(camera, video) != video:
            raise GraphInputError(f"camera {camera} plays two different videos "
                                  f"({out[camera]} and {video})")
        out[camera] = video
    return out
