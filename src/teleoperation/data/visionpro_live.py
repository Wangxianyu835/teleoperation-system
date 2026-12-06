"""Incremental Vision Pro raw capture used by the VR-only live entry."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class VisionProLiveWriter:
    """Save raw transforms and retargeted L21 angles to one appendable H5."""

    def __init__(self, path: str | Path, *, timestamp_unit: str = "unix_seconds"):
        import h5py

        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = h5py.File(self.path, "w")
        self.file.attrs.update({
            "source": "visionpro",
            "source_landmark_space": "visionpro_world_meters",
            "wrist_reference_frame": "visionpro_sdk_zup",
            "wrist_local_frame": "visionpro_wrist",
            "length_unit": "m",
            "units": "m",
            "timestamp_unit": str(timestamp_unit),
            "missing_hand_policy": "zeros",
            "transform_shape": "4x4_row_major_translation_in_column_3",
            "dataset_format_version": "visionpro_hand_arm_capture_v1",
            "recorder": "teleoperation.applications.vr_geometric_control",
            "derived_alignment_status": "unaligned_pending_team_confirmation",
            "derived_landmark_space": "visionpro_world_meters",
            "derived_origin": "wrist",
            "hand_taxonomy": "project_hand25",
            "hand_joint_count": 25,
            "arm_source_note": "visionpro_forearm_only_no_shoulder_no_elbow",
            "forearm_transform_order": "forearmWrist,forearmArm",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        self._sets = {
            "frame_ids": self.file.create_dataset(
                "frame_ids", (0,), maxshape=(None,), dtype=np.int64, chunks=(1024,)),
            "timestamps": self.file.create_dataset(
                "timestamps", (0,), maxshape=(None,), dtype=np.float64, chunks=(1024,)),
            "unix_ms": self.file.create_dataset(
                "unix_ms", (0,), maxshape=(None,), dtype=np.int64, chunks=(1024,)),
            "head_transform": self.file.create_dataset(
                "head_transform", (0, 4, 4), maxshape=(None, 4, 4),
                dtype=np.float32, chunks=(1, 4, 4), compression="lzf"),
            "head_valid": self.file.create_dataset(
                "head_valid", (0,), maxshape=(None,), dtype=bool, chunks=(1024,)),
        }
        for side in ("left", "right"):
            self._sets[f"{side}_hand_transforms"] = self.file.create_dataset(
                f"{side}_hand_transforms", (0, 25, 4, 4), maxshape=(None, 25, 4, 4),
                dtype=np.float32, chunks=(1, 25, 4, 4), compression="lzf")
            self._sets[f"{side}_wrist_transform"] = self.file.create_dataset(
                f"{side}_wrist_transform", (0, 4, 4), maxshape=(None, 4, 4),
                dtype=np.float32, chunks=(1, 4, 4), compression="lzf")
            self._sets[f"{side}_forearm_transforms"] = self.file.create_dataset(
                f"{side}_forearm_transforms", (0, 2, 4, 4), maxshape=(None, 2, 4, 4),
                dtype=np.float32, chunks=(1, 2, 4, 4), compression="lzf")
            self._sets[f"{side}_forearm_valid"] = self.file.create_dataset(
                f"{side}_forearm_valid", (0,), maxshape=(None,), dtype=bool,
                chunks=(1024,))
            self._sets[f"{side}_hand_keypoints"] = self.file.create_dataset(
                f"{side}_hand_keypoints", (0, 25, 3), maxshape=(None, 25, 3),
                dtype=np.float32, chunks=(1, 25, 3), compression="lzf")
            self._sets[f"{side}_pinch_distance"] = self.file.create_dataset(
                f"{side}_pinch_distance", (0,), maxshape=(None,), dtype=np.float32,
                chunks=(1024,), compression="lzf")
            self._sets[f"{side}_l21_angles"] = self.file.create_dataset(
                f"{side}_l21_angles", (0, 18), maxshape=(None, 18),
                dtype=np.float32, chunks=(1, 18), compression="lzf")
            self._sets[f"{side}_valid"] = self.file.create_dataset(
                f"{side}_valid", (0,), maxshape=(None,), dtype=bool, chunks=(1024,))
            self._sets[f"{side}_wrist_valid"] = self.file.create_dataset(
                f"{side}_wrist_valid", (0,), maxshape=(None,), dtype=bool, chunks=(1024,))
        self.frames = 0
        self.started = datetime.now(timezone.utc)

    def append(self, frame_id: int, raw, angles: dict) -> None:
        stamp = float(raw.timestamp)
        index = self.frames
        for name in self._sets:
            self._sets[name].resize(index + 1, axis=0)
        self._sets["frame_ids"][index] = int(frame_id)
        self._sets["timestamps"][index] = stamp
        self._sets["unix_ms"][index] = int(round(stamp * 1000.0))
        head = raw.metadata.get("head_transform")
        head_valid = bool(
            head is not None and np.shape(head) == (4, 4)
            and np.isfinite(head).all()
            and np.allclose(np.asarray(head)[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5)
        )
        self._sets["head_transform"][index] = (
            np.asarray(head, dtype=np.float32)
            if head_valid
            else np.zeros((4, 4), dtype=np.float32)
        )
        self._sets["head_valid"][index] = head_valid
        for side in ("left", "right"):
            hand = raw.hands.get(side)
            array = None if hand is None else np.asarray(hand, dtype=np.float32)
            valid = bool(
                array is not None
                and array.shape == (25, 4, 4)
                and np.isfinite(array).all()
                and np.allclose(array[:, 3], [0.0, 0.0, 0.0, 1.0], atol=1e-5)
            )
            if valid:
                translations = array[:, :3, 3]
                spread = float(np.max(np.linalg.norm(
                    translations - translations[0], axis=1,
                )))
                valid = spread > 1e-4
            self._sets[f"{side}_hand_transforms"][index] = (
                array
                if valid else np.zeros((25, 4, 4), dtype=np.float32)
            )
            self._sets[f"{side}_valid"][index] = bool(valid)
            if valid:
                from teleoperation.retargeting.hand.topology import (
                    ensure_hand25,
                    visionpro_fingers_to_points,
                )
                points = ensure_hand25(visionpro_fingers_to_points(array, side))
            else:
                points = np.zeros((25, 3), dtype=np.float32)
            self._sets[f"{side}_hand_keypoints"][index] = points
            forearm = raw.metadata.get(side + "_forearm_transforms")
            forearm_valid = bool(
                forearm is not None and np.shape(forearm) == (2, 4, 4)
                and np.isfinite(forearm).all()
            )
            self._sets[f"{side}_forearm_transforms"][index] = (
                np.asarray(forearm, dtype=np.float32)
                if forearm_valid
                else np.zeros((2, 4, 4), dtype=np.float32)
            )
            self._sets[f"{side}_forearm_valid"][index] = forearm_valid
            pinch = raw.metadata.get(side + "_pinch_distance")
            self._sets[f"{side}_pinch_distance"][index] = (
                np.float32(pinch)
                if pinch is not None and np.isfinite(float(pinch))
                else np.float32(np.nan)
            )
            wrist = (raw.wrists or {}).get(side)
            matrix = np.eye(4, dtype=np.float32)
            wrist_valid = bool(
                wrist is not None and wrist.orientation_valid
                and wrist.position is not None and wrist.orientation_xyzw is not None
            )
            if wrist_valid:
                matrix[:3, :3] = Rotation.from_quat(
                    np.asarray(wrist.orientation_xyzw, dtype=float)
                ).as_matrix()
                matrix[:3, 3] = np.asarray(wrist.position, dtype=np.float32)
            self._sets[f"{side}_wrist_transform"][index] = matrix
            self._sets[f"{side}_wrist_valid"][index] = wrist_valid
            value = angles.get(side)
            self._sets[f"{side}_l21_angles"][index] = (
                np.asarray(value, dtype=np.float32)
                if value is not None else np.full(18, np.nan, dtype=np.float32)
            )
        self.frames += 1

    def close(self) -> None:
        if self.file is None:
            return
        self.file.attrs.update({
            "recording_status": "closed",
            "recorded_frames": int(self.frames),
            "recording_started_at": self.started.isoformat(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        self.file.flush()
        self.file.close()
        self.file = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
