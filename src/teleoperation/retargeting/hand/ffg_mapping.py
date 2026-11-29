"""Calibrated Linker FFG angles to L21 independent joint targets."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from ffg_capture.api import FFGSample
from ffg_capture.calibration import load_calibration
from ffg_capture.frames import CHANNEL_NAMES, FFGChannelLayout, canonical_channel_names
from teleoperation.contracts.hand_control import HandJointResult
from teleoperation.robots.hand_spec import HandSpec


LOGGER = logging.getLogger(__name__)
MIN_CALIBRATION_SPAN_RAD = 0.05


def _wrap_radians(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class FFGJointMapper:
    """Load explicit channel bindings and apply the open-to-fist calibration."""

    def __init__(self, spec: HandSpec, calibration_path: Path | dict, mapping_path: Path):
        if spec.hand_model != "l21":
            raise ValueError("FFG mapping requires an L21 specification")
        calibration = (calibration_path if isinstance(calibration_path, dict)
                       else load_calibration(calibration_path))
        if calibration.get("schema_version") not in ("ffg_raw_calibration_v1", "ffg_raw_calibration_v2"):
            raise ValueError("Unsupported FFG calibration schema")
        device = calibration.get("device")
        if (not isinstance(device, dict) or device.get("side") != spec.side
                or calibration.get("unit") != "rad"):
            raise ValueError(f"Calibration must describe {spec.side} FFG radians")
        canonical_channel_names(calibration.get("channel_names"),
                                calibration.get("layout_id", FFGChannelLayout().layout_id))

        saved_anchors = calibration.get("anchors")
        if not isinstance(saved_anchors, dict):
            raise ValueError("Calibration requires a pose anchor object")
        anchors = {}
        for pose in ("open", "fist"):
            anchor = saved_anchors.get(pose)
            if not isinstance(anchor, dict) or anchor.get("stable") is not True:
                raise ValueError(f"Calibration requires a stable, finite {pose!r} anchor")
            angles = np.asarray(anchor.get("positions_rad"), dtype=np.float64)
            if angles.shape != (len(CHANNEL_NAMES),) or not np.isfinite(angles).all():
                raise ValueError(f"Calibration requires a stable, finite {pose!r} anchor")
            anchors[pose] = angles

        with Path(mapping_path).open(encoding="utf-8") as stream:
            profile = json.load(stream)
        if (not isinstance(profile, dict) or profile.get("schema_version") != "ffg_l21_mapping_v1"
                or profile.get("side") != spec.side or profile.get("hand_model") != spec.hand_model
                or profile.get("layout_id") != FFGChannelLayout().layout_id):
            raise ValueError(f"Mapping profile must describe the {spec.side} L21 and the FFG channel layout")
        bindings = profile.get("bindings")
        if not isinstance(bindings, list) or not bindings:
            raise ValueError("Mapping profile requires at least one channel binding")

        self.spec = spec
        self.reference = spec.q_reference
        self.lower, self.upper = spec.bounds.T
        channels, joints, channel_indices, joint_indices, target_angles = [], [], [], [], []
        optional_channels = set()
        for binding in bindings:
            if not isinstance(binding, dict):
                raise ValueError("Each FFG mapping binding must be an object")
            channel, joint = binding.get("channel"), binding.get("joint")
            if channel not in CHANNEL_NAMES or channel in channels:
                raise ValueError(f"Unknown or repeated FFG channel: {channel!r}")
            if joint not in spec.independent_joint_names or joint in joints:
                raise ValueError(f"Unknown or repeated L21 joint: {joint!r}")
            allow_small_span = binding.get("hold_reference_on_small_span", False)
            if not isinstance(allow_small_span, bool):
                raise ValueError(f"hold_reference_on_small_span for {channel!r} must be boolean")
            if allow_small_span:
                optional_channels.add(channel)
            target = binding.get("fist_target_rad")
            joint_index = spec.independent_joint_names.index(joint)
            if (type(target) not in (int, float) or not np.isfinite(target)
                    or not self.lower[joint_index] <= target <= self.upper[joint_index]
                    or target == self.reference[joint_index]):
                raise ValueError(f"Fist target for {joint!r} must differ from reference and fit URDF limits")
            channels.append(channel)
            joints.append(joint)
            channel_indices.append(CHANNEL_NAMES.index(channel))
            joint_indices.append(joint_index)
            target_angles.append(target)

        open_angles = anchors["open"][channel_indices]
        spans = _wrap_radians(anchors["fist"][channel_indices] - open_angles)
        active = np.abs(spans) >= MIN_CALIBRATION_SPAN_RAD
        for channel, joint, enabled in zip(channels, joints, active):
            if enabled:
                continue
            if channel not in optional_channels:
                raise ValueError(f"FFG calibration span for {channel!r} is below 0.05 rad")
            LOGGER.warning("FFG calibration span for %s is below %.2f rad; holding %s at reference",
                           channel, MIN_CALIBRATION_SPAN_RAD, joint)
        if not np.any(active):
            raise ValueError("FFG mapping has no bindings with usable calibration spans")

        self.channels = tuple(channel for channel, enabled in zip(channels, active) if enabled)
        self.joints = tuple(joint for joint, enabled in zip(joints, active) if enabled)
        self.channel_indices = np.asarray(channel_indices, dtype=np.intp)[active]
        self.joint_indices = np.asarray(joint_indices, dtype=np.intp)[active]
        self._open = open_angles[active]
        self._span = spans[active]
        self._travel = np.asarray(target_angles)[active] - self.reference[self.joint_indices]

    def map(self, sample: FFGSample) -> tuple[HandJointResult, np.ndarray | None]:
        """Return the target and the unclipped flexion fraction for each binding."""
        if sample.side != self.spec.side:
            raise ValueError(f"Expected a {self.spec.side} FFG sample, got {sample.side!r}")
        timestamp = sample.host_time_ns / 1_000_000_000
        if not sample.valid or sample.status != "tracking":
            return HandJointResult(
                *self.spec.key, self.spec.spec_hash, self.spec.independent_joint_names,
                None, timestamp, valid=False, error=f"Invalid FFG sample ({sample.status})",
            ), None

        fraction = _wrap_radians(sample.positions_rad[self.channel_indices] - self._open) / self._span
        positions = self.reference.copy()
        positions[self.joint_indices] += np.clip(fraction, 0.0, 1.0) * self._travel
        positions = np.clip(positions, self.lower, self.upper)
        return HandJointResult(
            *self.spec.key, self.spec.spec_hash, self.spec.independent_joint_names,
            positions, timestamp,
        ), fraction
