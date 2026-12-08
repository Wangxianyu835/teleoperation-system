"""Palm-pose-driven arm control backed by a measured H1-2 calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from teleoperation.retargeting.vr import (
    PalmCalibration,
    load_calibrations,
    robot_palm_frame,
    source_palm_frame,
)
from teleoperation.retargeting.vr.calibration import rotation_angle_deg
from teleoperation.simulation.wrist_control import WristSceneController


def latest_calibration(robot_type: str, root="outputs/vr_calibration"):
    root = Path(root)
    if not root.is_dir():
        return None
    for directory in sorted(
        (path for path in root.iterdir() if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    ):
        files = sorted(
            directory.glob("*_calibration*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for path in files:
            try:
                calibrations = load_calibrations(path)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if robot_type in {
                calibration.robot_type
                for calibration in calibrations.values()
            }:
                return path, calibrations
    return None


def _scaled_relative(calibration: PalmCalibration, source_rotation, gain):
    target = calibration.target_palm_rotation(source_rotation)
    relative = Rotation.from_matrix(
        target @ calibration.robot_neutral.T,
    )
    if gain <= 0:
        return calibration.robot_neutral.copy()
    scaled = Rotation.from_rotvec(relative.as_rotvec() * gain)
    return scaled.as_matrix() @ calibration.robot_neutral


def _rotation_between_vectors(source, target):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source /= max(float(np.linalg.norm(source)), 1e-12)
    target /= max(float(np.linalg.norm(target)), 1e-12)
    cross = np.cross(source, target)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if sine <= 1e-9:
        if cosine >= 0:
            return Rotation.identity()
        axis = np.cross(source, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) <= 1e-9:
            axis = np.cross(source, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return Rotation.from_rotvec(axis * np.pi)
    return Rotation.from_rotvec(
        cross / sine * float(np.arctan2(sine, cosine))
    )


class VrPalmSceneController:
    """Track wrist position plus a calibrated absolute palm orientation."""

    def __init__(
        self,
        scene,
        driver,
        calibrations,
        *,
        orientation_gain=0.5,
        arm_max_displacement_m=0.30,
        arm_displacement_gain=0.55,
        allow_position_fallback=True,
        max_orientation_step_deg=20.0,
    ):
        self.scene = scene
        self.driver = driver
        self.calibrations = dict(calibrations)
        self.position = WristSceneController(
            driver,
            align_arms=True,
            arm_max_displacement_m=arm_max_displacement_m,
            arm_displacement_gain=arm_displacement_gain,
            wrist_rotation_gain=0.0,
        )
        self.orientation_gain = float(orientation_gain)
        self.allow_position_fallback = bool(allow_position_fallback)
        self.max_orientation_step_deg = float(max_orientation_step_deg)
        if not np.isfinite(self.orientation_gain) or self.orientation_gain < 0:
            raise ValueError("orientation_gain must be finite and nonnegative")
        if (not np.isfinite(self.max_orientation_step_deg)
                or self.max_orientation_step_deg < 0):
            raise ValueError(
                "max_orientation_step_deg must be finite and nonnegative"
            )
        self.target_history = {}
        self.latest = {}
        self.palm_errors = {side: [] for side in ("left", "right")}
        self.palm_normal_errors = {side: [] for side in ("left", "right")}

    @property
    def trackers(self):
        return self.position.trackers

    def update(self, frame, dt):
        if frame is None:
            return {}
        self.position.update(frame.wrists, dt)
        if not all(tracker.neutral is not None
                   for tracker in self.position.trackers.values()):
            return {}
        adapter = self.driver.ik[frame_source_robot(self.calibrations)]
        body = self.scene.robots[0]["body"]
        reports = {}
        for side, calibration in self.calibrations.items():
            tracker = self.position.trackers.get(side)
            if (tracker is None or tracker.status not in ("tracking", "aligned")):
                # Never turn a held or reacquiring wrist packet into a new
                # palm target. Keep the last accepted pose for this side.
                continue
            wrist = frame.wrists.get(side)
            if wrist is None or not wrist.orientation_valid:
                continue
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat(wrist.orientation_xyzw).as_matrix()
            matrix[:3, 3] = wrist.position
            palm = source_palm_frame(
                matrix, frame.hands.get(side),
                frame.metadata.get(side + "_forearm_transforms"),
                side, frame.timestamp,
            )
            if not palm.valid:
                continue
            target_palm = _scaled_relative(
                calibration, palm.world_rotation, self.orientation_gain,
            )
            previous = self.target_history.get(side)
            if previous is not None and self.max_orientation_step_deg > 0:
                change = Rotation.from_matrix(target_palm @ previous.T)
                angle = change.magnitude()
                maximum = np.deg2rad(self.max_orientation_step_deg)
                if angle > maximum:
                    target_palm = (
                        Rotation.from_rotvec(
                            change.as_rotvec() * (maximum / angle)
                        ).as_matrix() @ previous
                    )
            self.target_history[side] = target_palm
            target_wrist = target_palm @ calibration.wrist_to_palm.T
            target_position = tuple(
                self.position.anchors[(calibration.robot_type, side)][0]
                + self.position.trackers[side].displacement
            )
            oriented = {
                calibration.robot_type: tuple(
                    Rotation.from_matrix(target_wrist).as_quat(),
                )
            }
            side_reports = self.driver.solve_each(
                side,
                {calibration.robot_type: target_position},
                source="base",
                orientation=oriented,
                allow_position_fallback=self.allow_position_fallback,
            )
            self.driver.apply_solutions(side, side_reports)
            reports[side] = side_reports
            robot = robot_palm_frame(
                self.scene.p, body, self.scene.cid,
                calibration.robot_type, side, adapter.ee[side][0],
            )
            error = rotation_angle_deg(target_palm, robot.palm_rotation)
            normal_error = float(np.rad2deg(np.arccos(np.clip(
                np.dot(target_palm[:, 1], robot.normal), -1.0, 1.0,
            ))))
            self.palm_errors[side].append(error)
            self.palm_normal_errors[side].append(normal_error)
            self.latest[side] = {
                "target_palm_rotation": target_palm.tolist(),
                "target_palm_normal": target_palm[:, 1].tolist(),
                "actual_palm_normal": robot.normal.tolist(),
                "palm_error_deg": error,
                "palm_normal_error_deg": normal_error,
                "position_error_mm": (
                    adapter.residual_mm(side)
                    if side in adapter.last_target_world else None
                ),
            }
        return reports

    def summary(self):
        return {
            "orientation_gain": self.orientation_gain,
            "allow_position_fallback": self.allow_position_fallback,
            "max_orientation_step_deg": self.max_orientation_step_deg,
            "calibrated_sides": sorted(self.calibrations),
            "latest": self.latest,
            "palm_error_deg": {
                side: {
                    "mean": float(np.mean(values)),
                    "p95": float(np.percentile(values, 95)),
                    "max": float(np.max(values)),
                }
                for side, values in self.palm_errors.items() if values
            },
            "palm_normal_error_deg": {
                side: {
                    "mean": float(np.mean(values)),
                    "p95": float(np.percentile(values, 95)),
                    "max": float(np.max(values)),
                }
                for side, values in self.palm_normal_errors.items() if values
            },
        }


def frame_source_robot(calibrations):
    return next(iter(calibrations.values())).robot_type
