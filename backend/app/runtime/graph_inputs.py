"""What a graph needs from a video replay: which camera it reads and how much history."""

from app.platform.graph import CompiledGraph

WINDOW_NODE = "input.window"


class GraphInputError(ValueError):
    pass


def window_camera(compiled: CompiledGraph) -> str:
    """The one camera the graph's window nodes read (``cam0`` when there is none)."""
    cameras = {str(node.params.camera_id) for node in compiled.nodes
               if node.spec.type == WINDOW_NODE and hasattr(node.params, "camera_id")}
    if len(cameras) > 1:
        raise GraphInputError(f"a video replay feeds one camera, but the graph reads "
                              f"{sorted(cameras)}")
    return cameras.pop() if cameras else "cam0"


def window_seconds(compiled: CompiledGraph, default: float = 2.0) -> float:
    """The longest window any node asks for."""
    seconds = [float(node.params.seconds) for node in compiled.nodes
               if node.spec.type == WINDOW_NODE and hasattr(node.params, "seconds")]
    return max(seconds) if seconds else default


def window_cameras(compiled: CompiledGraph) -> list[str]:
    """Every camera the graph's window nodes read, in graph order (``cam0`` when none)."""
    cameras = [str(node.params.camera_id) for node in compiled.nodes
               if node.spec.type == WINDOW_NODE and hasattr(node.params, "camera_id")]
    return list(dict.fromkeys(cameras)) or ["cam0"]
