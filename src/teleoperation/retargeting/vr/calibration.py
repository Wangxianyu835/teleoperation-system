"""Persistent calibration between Vision Pro and robot palm frames."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def rotation_angle_deg(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    relative = Rotation.from_matrix(left @ right.T)
    return float(np.rad2deg(relative.magnitude()))


def _mean_rotation(matrices):
    rotations = [
        Rotation.from_matrix(np.asarray(matrix, dtype=np.float64))
        for matrix in matrices
    ]
    return Rotation.from_quat(
        [rotation.as_quat() for rotation in rotations],
    ).mean().as_matrix()


@dataclass(frozen=True)
class PalmCalibration:
    robot_type: str
    side: str
    source_to_robot: np.ndarray
    wrist_to_palm: np.ndarray
    source_neutral: np.ndarray
    robot_neutral: np.ndarray
    samples: int

    def target_palm_rotation(self, source_rotation):
        return self.source_to_robot @ np.asarray(
            source_rotation, dtype=np.float64,
        )

    def target_wrist_rotation(self, source_rotation):
        return self.target_palm_rotation(source_rotation) @ self.wrist_to_palm.T

    def to_dict(self):
        return {
            "format": "vr_palm_calibration_v2",
            "robot_type": self.robot_type,
            "side": self.side,
            "samples": self.samples,
            "source_to_robot": self.source_to_robot.tolist(),
            "wrist_to_palm": self.wrist_to_palm.tolist(),
            "source_neutral": self.source_neutral.tolist(),
            "robot_neutral": self.robot_neutral.tolist(),
        }

    @classmethod
    def from_dict(cls, value):
        if value.get("format") != "vr_palm_calibration_v2":
            raise ValueError("unsupported palm calibration format")
        return cls(
            robot_type=str(value["robot_type"]),
            side=str(value["side"]),
            source_to_robot=np.asarray(value["source_to_robot"], dtype=np.float64),
            wrist_to_palm=np.asarray(value["wrist_to_palm"], dtype=np.float64),
            source_neutral=np.asarray(value["source_neutral"], dtype=np.float64),
            robot_neutral=np.asarray(value["robot_neutral"], dtype=np.float64),
            samples=int(value["samples"]),
        )


def calibration_from_samples(
    robot_type: str,
    side: str,
    source_rotations,
    robot_rotations,
    wrist_rotations,
):
    if not source_rotations or len(source_rotations) != len(robot_rotations):
        raise ValueError("source and robot calibration samples must be nonempty")
    source = _mean_rotation(source_rotations)
    robot = _mean_rotation(robot_rotations)
    wrist = _mean_rotation(wrist_rotations)
    return PalmCalibration(
        robot_type=str(robot_type),
        side=str(side),
        source_to_robot=robot @ source.T,
        wrist_to_palm=wrist.T @ robot,
        source_neutral=source,
        robot_neutral=robot,
        samples=len(source_rotations),
    )


def save_calibrations(path: Path, calibrations):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "format": "vr_palm_calibration_set_v1",
        "calibrations": {
            side: calibration.to_dict()
            for side, calibration in sorted(calibrations.items())
        },
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def load_calibrations(path: Path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != "vr_palm_calibration_set_v1":
        raise ValueError("unsupported palm calibration set")
    return {
        side: PalmCalibration.from_dict(value)
        for side, value in payload.get("calibrations", {}).items()
    }
