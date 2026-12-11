"""Repository paths for the supported editable installation."""
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSETS_ROOT = Path(
    os.environ.get("TELEOP_ASSETS_ROOT", PROJECT_ROOT / "assets")
).expanduser()
ROBOTS_ROOT = Path(
    os.environ.get(
        "TELEOP_ROBOTS_ROOT",
        ASSETS_ROOT / "robots" / "from_teleopbench",
    )
).expanduser()
L21_ROOT = Path(
    os.environ.get("TELEOP_L21_ROOT", ASSETS_ROOT / "robots" / "l21")
).expanduser()
DEFAULT_CHECKPOINT_ROOT = PROJECT_ROOT / "outputs" / "hand_retargeting" / "checkpoint"
DEFAULT_OUTPUT_H5 = PROJECT_ROOT / "outputs" / "hand_retargeting" / "twohand_angles.h5"
DEFAULT_REALTIME_SNAPSHOT = PROJECT_ROOT / "outputs" / "hand_retargeting" / "mediapipe_realtime.png"
DEFAULT_REALTIME_CHECKPOINT = DEFAULT_CHECKPOINT_ROOT / "models/twohand_h5/linker/palm_local_v2/model_best.pth"
DEFAULT_WORLD_REALTIME_CHECKPOINT = DEFAULT_CHECKPOINT_ROOT / "models/twohand_h5/linker/world_palm_local_v1/model_best.pth"
DEFAULT_MEDIAPIPE_ASSET = Path(
    os.environ.get(
        "TELEOP_HAND_MODEL",
        PROJECT_ROOT / "datasets" / "hand_landmarker.task",
    )
).expanduser()
DEFAULT_POSE_ASSET = Path(
    os.environ.get(
        "TELEOP_POSE_MODEL",
        PROJECT_ROOT / "datasets" / "pose_landmarker_lite.task",
    )
).expanduser()
DEFAULT_WORLD_CAPTURE_DIR = Path(
    os.environ.get(
        "TELEOP_CAPTURE_DIR",
        PROJECT_ROOT / "outputs" / "hand_body_capture",
    )
).expanduser()
DEFAULT_INPUT_H5 = PROJECT_ROOT / "input" / "visual_hand_data_20260912_112108.h5"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoint/models/twohand_h5/linker/coord_aligned_100ep/model_best.pth"
DEFAULT_WARMSTART_CHECKPOINT = None

DEFAULT_TRON2A_URDF = Path(
    os.environ.get(
        "TELEOP_TRON2A_URDF",
        ASSETS_ROOT
        / "robots"
        / "tron2a"
        / "robot.urdf",
    )
).expanduser()
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def realtime_checkpoint(landmark_space):
    if landmark_space == "world":
        return DEFAULT_WORLD_REALTIME_CHECKPOINT
    if landmark_space == "normalized":
        return DEFAULT_REALTIME_CHECKPOINT
    raise ValueError(f"Unsupported landmark space: {landmark_space!r}")

DEFAULT_HAND_MODEL_ROOT = PROJECT_ROOT / "outputs" / "hand_retargeting" / "models"

def training_run_directory(root, hand_model, side, input_profile, run_name):
    """An explicit target/profile run; never search for an implicit latest model."""
    import re
    for value in (hand_model, side, input_profile, run_name):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
            raise ValueError(f"Invalid model path component: {value!r}")
    if side not in ("left", "right", "shared"):
        raise ValueError(f"Invalid target side: {side!r}")
    return Path(root) / hand_model / side / "nn" / input_profile / run_name
