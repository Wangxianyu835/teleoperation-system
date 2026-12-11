"""Runtime discovery for the local benchmark web application."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


WEBSITE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = WEBSITE_ROOT.parent
RUNS_ROOT = WEBSITE_ROOT / "runs"
UPLOADS_ROOT = RUNS_ROOT / "uploads"


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser().resolve() if value else None


def _first_file(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.is_file():
            return path.resolve()
    return None


def _first_dir(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.is_dir():
            return path.resolve()
    return None


@dataclass(frozen=True)
class RuntimeConfig:
    teleop_python: Path
    assets_root: Path | None
    local_project_root: Path | None
    gloves_root: Path | None
    hand_model: Path | None
    pose_model: Path | None

    @classmethod
    def discover(
        cls,
        *,
        teleop_python: str | Path | None = None,
        assets_root: str | Path | None = None,
    ) -> "RuntimeConfig":
        home = Path.home()
        local_project = _first_dir(
            [
                home / "PycharmProjects" / "PythonProject2",
                home / "Documents" / "Codex" / "PythonProject2",
            ]
        )
        python = Path(teleop_python).expanduser().resolve() if teleop_python else None
        if python is None:
            python_candidates = [
                PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
                Path(sys.executable),
            ]
            if _env_path("TELEOP_PYTHON"):
                python_candidates.insert(0, _env_path("TELEOP_PYTHON"))
            if local_project:
                python_candidates.insert(
                    0, local_project / ".venv" / "Scripts" / "python.exe"
                )
            python = _first_file(python_candidates)
        assets = Path(assets_root).expanduser().resolve() if assets_root else None
        if assets is None:
            asset_candidates = [PROJECT_ROOT / "assets"]
            if _env_path("TELEOP_ASSETS_ROOT"):
                asset_candidates.insert(0, _env_path("TELEOP_ASSETS_ROOT"))
            if local_project:
                asset_candidates.insert(0, local_project / "assets")
            assets = _first_dir(asset_candidates)
        glove_candidates = [
            home / "PycharmProjects" / "gloves",
            PROJECT_ROOT / "gloves",
        ]
        if _env_path("TELEOP_GLOVES_ROOT"):
            glove_candidates.insert(0, _env_path("TELEOP_GLOVES_ROOT"))
        gloves = _first_dir(glove_candidates)
        hand_candidates = [PROJECT_ROOT / "datasets" / "hand_landmarker.task"]
        pose_candidates = [PROJECT_ROOT / "datasets" / "pose_landmarker_lite.task"]
        if _env_path("TELEOP_HAND_MODEL"):
            hand_candidates.insert(0, _env_path("TELEOP_HAND_MODEL"))
        if _env_path("TELEOP_POSE_MODEL"):
            pose_candidates.insert(0, _env_path("TELEOP_POSE_MODEL"))
        if local_project:
            hand_candidates.insert(
                0, local_project / "datasets" / "hand_landmarker.task"
            )
            pose_candidates.insert(
                0, local_project / "datasets" / "pose_landmarker_lite.task"
            )
        hand_model = _first_file(hand_candidates)
        pose_model = _first_file(pose_candidates)
        return cls(
            teleop_python=python or Path(sys.executable),
            assets_root=assets,
            local_project_root=local_project,
            gloves_root=gloves,
            hand_model=hand_model,
            pose_model=pose_model,
        )

    def child_environment(self) -> dict[str, str]:
        env = os.environ.copy()
        paths = [PROJECT_ROOT / "src"]
        if (PROJECT_ROOT / "gloves" / "src").is_dir():
            paths.append(PROJECT_ROOT / "gloves" / "src")
        if self.gloves_root is not None and (self.gloves_root / "src").is_dir():
            paths.append(self.gloves_root / "src")
        env["PYTHONPATH"] = os.pathsep.join(
            [str(path) for path in paths] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        )
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        if self.assets_root is not None:
            env["TELEOP_ASSETS_ROOT"] = str(self.assets_root)
            env["TELEOP_ROBOTS_ROOT"] = str(
                self.assets_root / "robots" / "from_teleopbench"
            )
            env["TELEOP_L21_ROOT"] = str(self.assets_root / "robots" / "l21")
        if self.hand_model is not None:
            env["TELEOP_HAND_MODEL"] = str(self.hand_model)
        if self.pose_model is not None:
            env["TELEOP_POSE_MODEL"] = str(self.pose_model)
        return env

    def public(self) -> dict:
        return {
            "teleop_python": str(self.teleop_python),
            "assets_root": None if self.assets_root is None else str(self.assets_root),
            "local_project_root": (
                None if self.local_project_root is None else str(self.local_project_root)
            ),
            "gloves_root": None if self.gloves_root is None else str(self.gloves_root),
            "hand_model": None if self.hand_model is None else str(self.hand_model),
            "pose_model": None if self.pose_model is None else str(self.pose_model),
        }
