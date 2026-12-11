"""Task, input and runtime capability catalog used by the web API."""
from __future__ import annotations

import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path

from runtime_config import PROJECT_ROOT, RUNS_ROOT, RuntimeConfig, WEBSITE_ROOT


DATA_ROOT = WEBSITE_ROOT / "data"


def _read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_tasks() -> list[dict]:
    tasks = _read_json(DATA_ROOT / "tasks.json")
    if not isinstance(tasks, list) or len(tasks) != 30:
        raise ValueError("tasks.json must contain exactly 30 tasks")
    ids = [item.get("id") for item in tasks]
    slugs = [item.get("slug") for item in tasks]
    if ids != list(range(1, 31)):
        raise ValueError("Task ids must be the contiguous range 1..30")
    if len(set(slugs)) != 30:
        raise ValueError("Task slugs must be unique")
    return tasks


def load_robots() -> list[dict]:
    robots = _read_json(DATA_ROOT / "robots.json")
    ids = {item.get("id") for item in robots}
    if ids != {"h1_2", "gr1_t2", "g1"}:
        raise ValueError("robots.json must define h1_2, gr1_t2 and g1")
    return robots


def load_results() -> dict:
    return _read_json(DATA_ROOT / "results.json")


def file_id(path: Path) -> str:
    return hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:16]


def _recording_item(path: Path, *, mode: str, label: str | None = None) -> dict:
    stat = path.stat()
    return {
        "id": file_id(path),
        "mode": mode,
        "label": label or path.name,
        "filename": path.name,
        "size": stat.st_size,
        "modified": int(stat.st_mtime),
        "path": str(path.resolve()),
    }


def _scan_files(directories: list[Path], patterns: tuple[str, ...]) -> list[Path]:
    found: dict[Path, None] = {}
    for directory in directories:
        if not directory.is_dir():
            continue
        for pattern in patterns:
            for path in directory.rglob(pattern):
                if path.is_file():
                    found[path.resolve()] = None
    return sorted(found, key=lambda item: item.stat().st_mtime, reverse=True)


def _visionpro_directories(config: RuntimeConfig) -> list[Path]:
    directories = [
        PROJECT_ROOT / "datasets" / "raw",
        UPLOAD_ROOT_FOR("visionpro"),
    ]
    if config.local_project_root is not None:
        directories.extend(
            [
                config.local_project_root / "datasets" / "raw",
                config.local_project_root / "outputs" / "vr_live",
            ]
        )
    return directories


def _mediapipe_directories() -> list[Path]:
    return [
        PROJECT_ROOT / "datasets" / "replay",
        PROJECT_ROOT / "outputs" / "replay",
        UPLOAD_ROOT_FOR("mediapipe"),
    ]


def _ffg_directories(config: RuntimeConfig) -> list[Path]:
    directories = [UPLOAD_ROOT_FOR("ffg")]
    if config.gloves_root is not None:
        directories.append(config.gloves_root / "outputs" / "sessions")
    return directories


def UPLOAD_ROOT_FOR(mode: str) -> Path:
    return RUNS_ROOT / "uploads" / mode


def _scan_calibrations(config: RuntimeConfig, side: str) -> list[dict]:
    directories = []
    if config.gloves_root is not None:
        directories.append(config.gloves_root / "outputs" / "calibration")
    directories.append(UPLOAD_ROOT_FOR("calibration"))
    paths = _scan_files(directories, (f"*ffg_{side}_calibration_*.json",))
    return [_recording_item(path, mode="calibration") for path in paths]


def _mapping_files(robot: str, side: str) -> list[dict]:
    directory = PROJECT_ROOT / "gloves" / "configs"
    paths = _scan_files([directory], (f"ffg_{robot}_{side}_mapping*.json",))
    return [_recording_item(path, mode="hand_mapping") for path in paths]


def _ta_maps(robot: str) -> list[dict]:
    directory = PROJECT_ROOT / "configs" / "lta"
    paths = _scan_files([directory], (f"{robot}*.json",))
    return [_recording_item(path, mode="ta_mapping") for path in paths]


@lru_cache(maxsize=8)
def _probe_modules(python: str, modules: tuple[str, ...]) -> dict[str, bool]:
    script = (
        "import importlib.util,json,sys;"
        "print(json.dumps({m: bool(importlib.util.find_spec(m)) for m in sys.argv[1:]}))"
    )
    try:
        result = subprocess.run(
            [python, "-c", script, *modules],
            capture_output=True,
            text=True,
            timeout=8,
            check=True,
        )
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {name: False for name in modules}


def capabilities(config: RuntimeConfig) -> dict:
    probe = _probe_modules(
        str(config.teleop_python),
        ("pybullet", "torch", "pinocchio", "mediapipe", "avp_stream", "serial", "can"),
    )
    assets_ready = bool(
        config.assets_root
        and (config.assets_root / "robots" / "from_teleopbench").is_dir()
    )
    mediapipe_reason = []
    if not assets_ready:
        mediapipe_reason.append("robot assets not found")
    if not probe.get("pybullet"):
        mediapipe_reason.append("PyBullet unavailable in selected Python")
    if not probe.get("mediapipe"):
        mediapipe_reason.append("MediaPipe unavailable")
    if config.hand_model is None:
        mediapipe_reason.append("hand_landmarker.task missing")
    if config.pose_model is None:
        mediapipe_reason.append("pose_landmarker_lite.task missing")
    visionpro_reason = []
    if not assets_ready:
        visionpro_reason.append("robot assets not found")
    if not probe.get("avp_stream"):
        visionpro_reason.append("avp_stream unavailable")
    ffg_reason = []
    if not assets_ready:
        ffg_reason.append("robot assets not found")
    if not config.gloves_root:
        ffg_reason.append("gloves project not found")
    if not probe.get("serial"):
        ffg_reason.append("pyserial unavailable for live FFG")
    return {
        "runtime": config.public(),
        "checks": probe,
        "ready": {
            "mediapipe_live": not mediapipe_reason,
            "visionpro_live": not visionpro_reason,
            "ffg_live": not ffg_reason,
        },
        "reasons": {
            "mediapipe_live": mediapipe_reason,
            "visionpro_live": visionpro_reason,
            "ffg_live": ffg_reason,
        },
    }


def inputs(config: RuntimeConfig) -> dict:
    capability = capabilities(config)
    visionpro = [
        _recording_item(path, mode="visionpro")
        for path in _scan_files(
            _visionpro_directories(config),
            ("*visionpro*.h5", "*vr_live_*.h5"),
        )
    ]
    mediapipe = [
        _recording_item(path, mode="mediapipe")
        for path in _scan_files(_mediapipe_directories(), ("*.npz",))
    ]
    ffg = [
        _recording_item(path, mode="ffg")
        for path in _scan_files(_ffg_directories(config), ("*ffg_*.h5",))
    ]
    ta_recordings = [
        _recording_item(path, mode="ta")
        for path in _scan_files([UPLOAD_ROOT_FOR("ta")], ("*.jsonl",))
    ]
    return {
        "capabilities": capability,
        "modes": [
            {
                "id": "mediapipe",
                "label": "MediaPipe",
                "description": "单目 RGB + MediaPipe Pose/Hands",
                "live": capability["ready"]["mediapipe_live"],
                "reasons": capability["reasons"]["mediapipe_live"],
                "recordings": mediapipe,
            },
            {
                "id": "visionpro",
                "label": "Vision Pro",
                "description": "Apple Vision Pro 手腕与手部追踪",
                "live": capability["ready"]["visionpro_live"],
                "reasons": capability["reasons"]["visionpro_live"],
                "recordings": visionpro,
            },
            {
                "id": "ffg",
                "label": "FFG + LTA",
                "description": "Linker FFG 数据手套与上肢外骨骼",
                "live": capability["ready"]["ffg_live"],
                "reasons": capability["reasons"]["ffg_live"],
                "recordings": ffg,
                "ta_recordings": ta_recordings,
                "calibrations": {
                    "left": _scan_calibrations(config, "left"),
                    "right": _scan_calibrations(config, "right"),
                },
                "hand_mappings": {
                    robot: {
                        "left": _mapping_files(robot, "left"),
                        "right": _mapping_files(robot, "right"),
                    }
                    for robot in ("h1_2", "gr1_t2", "g1")
                },
                "ta_mappings": {
                    robot: _ta_maps(robot) for robot in ("h1_2", "gr1_t2", "g1")
                },
            },
        ],
    }


def resolve_catalog_paths(config: RuntimeConfig, mode: str, item_id: str | None) -> Path | None:
    if item_id is None:
        return None
    for item in inputs(config)["modes"]:
        if item["id"] != mode:
            continue
        candidates = list(item.get("recordings", []))
        candidates.extend(item.get("ta_recordings", []))
        for records in item.get("calibrations", {}).values():
            candidates.extend(records)
        for robot in item.get("hand_mappings", {}).values():
            for records in robot.values():
                candidates.extend(records)
        for records in item.get("ta_mappings", {}).values():
            candidates.extend(records)
        for candidate in candidates:
            if candidate["id"] == item_id:
                return Path(candidate["path"])
    raise ValueError(f"Unknown {mode} input id: {item_id}")
