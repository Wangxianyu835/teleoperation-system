"""Convert calibrated Linker FFG channels to independent hand joint targets."""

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
OPPOSITION_FINGERS = ("index_pip", "middle_pip", "index_mcp_pitch", "middle_mcp_pitch")
L21_THUMB_GRASP_JOINTS = ("thumb_cmc_yaw", "thumb_cmc_pitch", "thumb_mcp", "thumb_ip")
MAP_DIR = Path(__file__).resolve().parents[4] / "gloves" / "configs"


def make_mapper(spec, calibration, profile=None):
    if calibration is None:
        raise ValueError(f"No calibration for {spec.side} FFG")
    return FFGJointMapper(
        spec, calibration, profile or MAP_DIR / f"ffg_{spec.hand_model}_{spec.side}_mapping.example.json",
    )


def _wrap_radians(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _opposition_joints(spec):
    roles = ("thumb_cmc_yaw", *OPPOSITION_FINGERS)
    if spec.hand_model == "l21":
        return roles
    from teleoperation.robots.native_hand import NATIVE_MAP, PREFIX

    if spec.hand_model not in NATIVE_MAP:
        raise ValueError(f"No FFG thumb opposition joints for {spec.hand_model}")
    table = NATIVE_MAP[spec.hand_model]
    return tuple(table[role].format(P=PREFIX[spec.hand_model][spec.side]) for role in roles)


class FFGCalibration:
    """Normalize an FFG sample once, in the recorded channel order."""

    def __init__(self, side: str, calibration_path: Path | dict):
        calibration = (calibration_path if isinstance(calibration_path, dict)
                       else load_calibration(calibration_path))
        if calibration.get("schema_version") not in ("ffg_raw_calibration_v1", "ffg_raw_calibration_v2"):
            raise ValueError("Unsupported FFG calibration schema")
        device = calibration.get("device")
        if (not isinstance(device, dict) or device.get("side") != side
                or calibration.get("unit") != "rad"):
            raise ValueError(f"Calibration must describe {side} FFG radians")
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

        self.side = side
        self._open = anchors["open"]
        self._span = _wrap_radians(anchors["fist"] - self._open)
        self.usable = np.abs(self._span) >= MIN_CALIBRATION_SPAN_RAD
        self._opose = saved_anchors.get("opose")

    def opose_fraction(self, channel_index: int) -> float | None:
        anchor = self._opose
        if not self.usable[channel_index] or not isinstance(anchor, dict) or anchor.get("stable") is not True:
            return None
        try:
            angles = np.asarray(anchor.get("positions_rad"), dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if angles.shape != self._open.shape or not np.isfinite(angles[channel_index]):
            return None
        delta = _wrap_radians(angles[channel_index] - self._open[channel_index])
        progress = delta / self._span[channel_index]
        if abs(delta) < MIN_CALIBRATION_SPAN_RAD or not 0 < progress <= 1:
            return None
        return float(progress)

    def normalize(self, sample: FFGSample) -> np.ndarray | None:
        """Return unclipped fractions, with NaN for channels lacking a usable span."""
        if sample.side != self.side:
            raise ValueError(f"Expected a {self.side} FFG sample, got {sample.side!r}")
        if not sample.valid or sample.status != "tracking":
            return None
        delta = _wrap_radians(sample.positions_rad - self._open)
        return np.divide(delta, self._span, out=np.full_like(delta, np.nan), where=self.usable)


class FFGJointMapper:
    """Apply explicit channel bindings and per-joint target angles."""

    def __init__(self, spec: HandSpec, calibration_path: Path | dict | FFGCalibration, mapping_path: Path):
        self.calibration = (calibration_path if isinstance(calibration_path, FFGCalibration)
                            else FFGCalibration(spec.side, calibration_path))
        if self.calibration.side != spec.side:
            raise ValueError(f"Calibration must describe {spec.side} FFG radians")

        with Path(mapping_path).open(encoding="utf-8") as stream:
            profile = json.load(stream)
        schema = "ffg_l21_mapping_v1" if spec.hand_model == "l21" else "ffg_native_mapping_v1"
        if (not isinstance(profile, dict) or profile.get("schema_version") != schema
                or profile.get("side") != spec.side or profile.get("hand_model") != spec.hand_model
                or profile.get("layout_id") != FFGChannelLayout().layout_id):
            raise ValueError(f"Mapping profile must describe {spec.hand_model}/{spec.side} and the FFG channel layout")
        bindings = profile.get("bindings")
        if not isinstance(bindings, list) or not bindings:
            raise ValueError("Mapping profile requires at least one channel binding")

        self.spec = spec
        self.reference = spec.q_reference
        self.lower, self.upper = spec.bounds.T
        channels, joints, channel_indices, joint_indices = [], [], [], []
        open_angles, travel = [], []
        seen_channels, seen_joints = set(), set()
        self._thumb_yaw_flexion = None
        self._thumb_yaw_opose = None
        self._opose_targets = []
        for binding in bindings:
            if not isinstance(binding, dict):
                raise ValueError("Each FFG mapping binding must be an object")
            channel, joint = binding.get("channel"), binding.get("joint")
            if channel not in CHANNEL_NAMES or channel in seen_channels:
                raise ValueError(f"Unknown or repeated FFG channel: {channel!r}")
            if joint not in spec.independent_joint_names or joint in seen_joints:
                raise ValueError(f"Unknown or repeated independent {spec.hand_model} joint: {joint!r}")
            seen_channels.add(channel)
            seen_joints.add(joint)
            allow_small_span = binding.get("hold_reference_on_small_span", False)
            if not isinstance(allow_small_span, bool):
                raise ValueError(f"hold_reference_on_small_span for {channel!r} must be boolean")
            target = binding.get("fist_target_rad")
            joint_index = spec.independent_joint_names.index(joint)
            start = binding.get("open_target_rad", float(self.reference[joint_index]))
            if (type(start) not in (int, float) or not np.isfinite(start)
                    or not self.lower[joint_index] <= start <= self.upper[joint_index]):
                raise ValueError(f"Open target for {joint!r} must fit URDF limits")
            if (type(target) not in (int, float) or not np.isfinite(target)
                    or not self.lower[joint_index] <= target <= self.upper[joint_index]
                    or target == start):
                raise ValueError(f"Fist target for {joint!r} must differ from the open target and fit URDF limits")
            channel_index = CHANNEL_NAMES.index(channel)
            if not self.calibration.usable[channel_index]:
                if not allow_small_span:
                    raise ValueError(f"FFG calibration span for {channel!r} is below {MIN_CALIBRATION_SPAN_RAD:.2f} rad")
                LOGGER.warning("FFG calibration span for %s is below %.2f rad; holding %s at reference",
                               channel, MIN_CALIBRATION_SPAN_RAD, joint)
                continue
            if "flexed_fingers_target_rad" in binding:
                flexed_target = binding["flexed_fingers_target_rad"]
                yaw, *fingers = _opposition_joints(spec)
                if (joint != yaw or any(name not in spec.joint_names for name in fingers)
                        or type(flexed_target) not in (int, float) or not np.isfinite(flexed_target)
                        or not 0 <= (flexed_target - start) / (target - start) < 1):
                    raise ValueError("Flexed-fingers target requires thumb yaw and reduced travel in the same direction")
                self._thumb_yaw_flexion = (joint_index, start, (flexed_target - start) / (target - start))
                self._opposition_fingers = fingers
                extended_opose = binding.get("extended_fingers_use_opose", False)
                flexed_opose = binding.get("flexed_fingers_use_opose", False)
                if not isinstance(extended_opose, bool) or not isinstance(flexed_opose, bool):
                    raise ValueError("Thumb O-pose switches must be boolean")
                if extended_opose or flexed_opose:
                    opose_fraction = self.calibration.opose_fraction(channel_index)
                    if opose_fraction is None:
                        LOGGER.warning("No usable O-pose for %s; using the open-to-fist span", channel)
                    else:
                        self._thumb_yaw_opose = (len(joints),
                                                opose_fraction if extended_opose else 1.0,
                                                opose_fraction if flexed_opose else 1.0)
            if "opose_target_rad" in binding:
                opose_target = binding["opose_target_rad"]
                if (type(opose_target) not in (int, float) or not np.isfinite(opose_target)
                        or not min(start, target) <= opose_target <= max(start, target)):
                    raise ValueError(f"O-pose target for {joint!r} must lie between open and fist targets")
                opose_fraction = self.calibration.opose_fraction(channel_index)
                if opose_fraction is not None and opose_fraction < 1.0:
                    self._opose_targets.append((len(joints), joint_index, opose_fraction,
                                                (start, opose_target, target)))
            channels.append(channel)
            joints.append(joint)
            channel_indices.append(channel_index)
            joint_indices.append(joint_index)
            open_angles.append(start)
            travel.append(target - start)

        if not channels:
            raise ValueError("FFG mapping has no bindings with usable calibration spans")

        self.channels = tuple(channels)
        self.joints = tuple(joints)
        self.channel_indices = np.asarray(channel_indices, dtype=np.intp)
        self.joint_indices = np.asarray(joint_indices, dtype=np.intp)
        self._open_targets = np.asarray(open_angles)
        self._travel = np.asarray(travel)
        self._index_pinch = None
        if "index_pinch_thumb_rad" in profile:
            pinch_channels = ("thumb_rotation_side_1", "thumb_flex_2", "index_root_flex",
                              "middle_root_flex", "ring_root_flex", "pinky_root_flex")
            if spec.hand_model != "gr1_t2":
                raise ValueError("Index pinch thumb targets require a GR1-T2 mapping")
            targets = np.asarray(profile["index_pinch_thumb_rad"], dtype=float)
            prefix = spec.side[0].upper()
            thumb_indices = np.array([spec.independent_joint_names.index(f"{prefix}_thumb_proximal_{axis}_joint")
                                      for axis in ("yaw", "pitch")])
            if (targets.shape != (2,) or not np.isfinite(targets).all()
                    or np.any(targets < self.lower[thumb_indices])
                    or np.any(targets > self.upper[thumb_indices])):
                raise ValueError("Index pinch requires thumb yaw and pitch targets within their joint limits")
            if all(channel in self.channels for channel in pinch_channels):
                self._index_pinch = (tuple(self.channels.index(channel) for channel in pinch_channels),
                                     thumb_indices, targets)
        self._thumb_grasp_targets = None
        if "thumb_grasp_targets_rad" in profile:
            targets = profile["thumb_grasp_targets_rad"]
            if spec.hand_model == "l21":
                joints = L21_THUMB_GRASP_JOINTS
                yaw_joint, pitch_joint = joints[:2]
                self._wrap_finger_channels = ()
            elif spec.hand_model == "gr1_t2":
                prefix = spec.side[0].upper()
                yaw_joint = f"{prefix}_thumb_proximal_yaw_joint"
                pitch_joint = f"{prefix}_thumb_proximal_pitch_joint"
                joints = (yaw_joint, pitch_joint)
                self._wrap_finger_channels = tuple(
                    CHANNEL_NAMES.index(f"{finger}_root_flex") for finger in ("middle", "ring", "pinky"))
            else:
                raise ValueError("Thumb grasp targets require an L21 or GR1-T2 mapping")
            if not isinstance(targets, dict):
                raise ValueError("Thumb grasp targets must be an object keyed by joint name")
            indices = [spec.independent_joint_names.index(name) for name in joints]
            angles = np.asarray([targets.get(name) for name in joints], dtype=float)
            if (angles.shape != (len(joints), 2) or not np.isfinite(angles).all()
                    or np.any(angles < self.lower[indices, None])
                    or np.any(angles > self.upper[indices, None])):
                raise ValueError("Each thumb grasp joint needs two targets within its URDF limits")
            if self._thumb_yaw_flexion is not None and pitch_joint in self.joints:
                active = np.isin(indices, self.joint_indices)
                self._thumb_grasp_indices = np.asarray(indices)[active]
                self._thumb_grasp_targets = angles[active]
                self._thumb_pitch_binding = self.joints.index(pitch_joint)
                self._thumb_yaw_binding = self.joints.index(yaw_joint)
        if self._thumb_yaw_flexion is not None:
            # L21 measures flexion from its zero pose. Native hands may use
            # nonzero opening angles and offsets on coupled joints.
            if spec.hand_model == "l21":
                self._opposition_open_pose = dict.fromkeys(self._opposition_fingers, 0.0)
            else:
                open_pose = self.reference.copy()
                open_pose[self.joint_indices] = self._open_targets
                self._opposition_open_pose = spec.expand(open_pose)

    def map(self, sample: FFGSample) -> tuple[HandJointResult, np.ndarray | None]:
        """Return the target and the unclipped flexion fraction for each binding."""
        return self.map_normalized(sample, self.calibration.normalize(sample))

    def map_normalized(self, sample: FFGSample, fractions: np.ndarray | None
                       ) -> tuple[HandJointResult, np.ndarray | None]:
        """Apply this target mapping to a sample normalized by the shared calibration."""
        if sample.side != self.spec.side:
            raise ValueError(f"Expected a {self.spec.side} FFG sample, got {sample.side!r}")
        timestamp = sample.host_time_ns / 1_000_000_000
        if fractions is None or not sample.valid or sample.status != "tracking":
            return HandJointResult(
                *self.spec.key, self.spec.spec_hash, self.spec.independent_joint_names,
                None, timestamp, valid=False, error=f"Invalid FFG sample ({sample.status})",
            ), None

        fraction = fractions[self.channel_indices]
        positions = self.reference.copy()
        positions[self.joint_indices] = self._open_targets + np.clip(fraction, 0.0, 1.0) * self._travel
        for binding_index, joint_index, opose_fraction, targets in self._opose_targets:
            positions[joint_index] = np.interp(fraction[binding_index], (0., opose_fraction, 1.), targets)
        if self._thumb_yaw_flexion is not None:
            yaw_index, open_yaw, flexed_scale = self._thumb_yaw_flexion
            named = self.spec.expand(positions)
            # Expand mimic joints and account for mirrored or negative joint axes.
            index_pip, middle_pip, index_mcp, middle_mcp = (
                abs(named[name] - self._opposition_open_pose[name]) for name in self._opposition_fingers
            )
            # The proximal bends contribute less to clearance around the thumb.
            finger_flexion = max(index_pip, middle_pip, 0.4 * index_mcp, 0.4 * middle_mcp)
            finger_curl = np.interp(finger_flexion, (0.16, 0.50), (0.0, 1.0))
            extended_yaw = positions[yaw_index]
            flexed_yaw = open_yaw + flexed_scale * (extended_yaw - open_yaw)
            if self._thumb_yaw_opose is not None:
                binding_index, extended_span, flexed_span = self._thumb_yaw_opose
                progress = fraction[binding_index]
                yaw_travel = self._travel[binding_index]
                extended_yaw = open_yaw + np.clip(progress / extended_span, 0.0, 1.0) * yaw_travel
                flexed_yaw = open_yaw + np.clip(progress / flexed_span, 0.0, 1.0) * yaw_travel * flexed_scale
            positions[yaw_index] = extended_yaw + finger_curl * (flexed_yaw - extended_yaw)
            if self._thumb_grasp_targets is not None:
                thumb_flexion = np.clip(fraction[self._thumb_pitch_binding], 0.0, 1.0)
                thumb_opposition = fraction[self._thumb_yaw_binding]
                wrap = finger_curl
                if self._wrap_finger_channels:
                    # Require at least two of the other fingers to curl for a wrap.
                    flexion = np.nan_to_num(fractions[list(self._wrap_finger_channels)], nan=0.)
                    wrap *= np.interp(np.median(flexion), (0.20, 0.38), (0., 1.))
                # Blend only when the glove commands both thumb flexion and opposition.
                grasp = (wrap
                         * np.interp(thumb_opposition, (0.4, 0.9), (0.0, 1.0))
                         * np.interp(thumb_flexion, (0.25, 0.45), (0.0, 1.0)))
                indices = self._thumb_grasp_indices
                targets = self._thumb_grasp_targets
                if thumb_flexion < 0.49:
                    grasp_pose = targets[:, 0] * (thumb_flexion / 0.49)
                else:
                    grasp_pose = targets[:, 0] + (targets[:, 1] - targets[:, 0]) * (
                        (thumb_flexion - 0.49) / 0.51)
                positions[indices] += grasp * (grasp_pose - positions[indices])
        if self._index_pinch is not None:
            bindings, thumb_indices, targets = self._index_pinch
            yaw, pitch, index, middle, ring, pinky = fraction[list(bindings)]
            # Reorient both thumb axes together when the index and thumb close
            # while the remaining fingers are open. Fade back into the wrap grip.
            strength = (np.interp(yaw, (0.35, 0.8), (0., 1.))
                        * np.interp(pitch, (0.20, 0.48), (0., 1.))
                        * np.interp(index, (0.22, 0.55), (0., 1.))
                        * np.interp(max(middle, ring, pinky), (0.19, 0.45), (1., 0.)))
            positions[thumb_indices] += strength * (targets - positions[thumb_indices])
        positions = np.clip(positions, self.lower, self.upper)
        return HandJointResult(
            *self.spec.key, self.spec.spec_hash, self.spec.independent_joint_names,
            positions, timestamp,
        ), fraction
