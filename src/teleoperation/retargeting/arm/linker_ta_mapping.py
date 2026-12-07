"""Convert calibrated Linker TA master axes to named robot joints."""

import json
from pathlib import Path

import numpy as np

from teleoperation.inputs.linker_ta import TA_NAMES
from teleoperation.robots.control_spec import validate_arm_rest_pose


class LinkerTAArmMapper:
    def __init__(self, spec, path):
        profile = json.loads(Path(path).read_text(encoding="utf-8"))
        if (not isinstance(profile, dict) or profile.get("schema") != "linker_ta_tron2a_v1"
                or profile.get("source") != "linker_ta_v2_ros_joint_states_rad"):
            raise ValueError("Expected a Linker TA v2 ROS radians mapping profile")
        self.axes = {}
        for side, source_names in TA_NAMES.items():
            part = spec.parts[f"{side}_arm"]
            rows = profile.get(side)
            if not isinstance(rows, list) or len(rows) != len(part.joint_names):
                raise ValueError(f"{side} Linker TA mapping requires seven rows")
            if not all(isinstance(row, dict) for row in rows):
                raise ValueError(f"{side} Linker TA mapping rows must be objects")
            by_target = {row.get("target"): row for row in rows}
            if (set(by_target) != set(part.joint_names)
                    or {row.get("source") for row in rows} != set(source_names)):
                raise ValueError(f"{side} Linker TA mapping must bind each named axis once")
            ordered = [by_target[name] for name in part.joint_names]
            names = tuple(row["source"] for row in ordered)
            constants = np.asarray([[row.get(key) for key in ("source_zero_rad", "target_zero_rad", "gain")]
                                    for row in ordered], dtype=float)
            lower, upper = np.asarray(part.limits).T
            if (not np.isfinite(constants).all() or np.any(constants[:, 2] == 0)
                    or np.any(constants[:, 1] < lower) or np.any(constants[:, 1] > upper)):
                raise ValueError(f"{side} Linker TA mapping has invalid gains or zero poses")
            self.axes[side] = names, constants.T, lower, upper

    def map(self, sample, side):
        names, (source_zero, target_zero, gain), lower, upper = self.axes[side]
        source = np.asarray([sample.positions_rad[name] for name in names])
        target = target_zero + gain * (source - source_zero)
        if not np.isfinite(target).all():
            raise ValueError(f"Nonfinite Linker TA target for {side}")
        return np.clip(target, lower, upper)


class NativeLinkerTAArmMapper:
    """Calibrated CAN device angles, with optional bindings during commissioning."""

    def __init__(self, spec, path):
        profile = json.loads(Path(path).read_text(encoding="utf-8"))
        if (not isinstance(profile, dict) or profile.get("schema") != "linker_ta_native_v1"
                or profile.get("source") != "linker_ta_can_device_rad"
                or profile.get("robot") != spec.robot_id):
            raise ValueError(f"{path}: expected a CAN mapping for {spec.robot_id}")
        self.rest_pose_rad = validate_arm_rest_pose(spec, profile.get("rest_pose_rad", {}))
        self.axes = {}
        for side, source_names in TA_NAMES.items():
            part = spec.parts.get(f"{side}_arm")
            rows = profile.get(side, [])
            if part is None:
                continue
            if not isinstance(rows, list):
                raise ValueError(f"{path}: {side} bindings must be a list")
            targets = set()
            sources = set()
            axes = []
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError(f"{path}: expected a named {side} axis binding")
                source, target = row.get("source"), row.get("target")
                if (source not in source_names or target not in part.joint_names
                        or source in sources or target in targets):
                    raise ValueError(f"{path}: invalid or repeated {side} binding {source} -> {target}")
                sources.add(source)
                targets.add(target)
                enabled = row.get("enabled", True)
                if not isinstance(enabled, bool):
                    raise ValueError(f"{path}: enabled must be true or false for {source} -> {target}")
                if not enabled:
                    continue
                index = part.joint_names.index(target)
                lower, upper = part.limits[index]
                zero, gain = row.get("source_zero_rad"), row.get("gain")
                target_zero = row.get("target_zero_rad")
                values = (zero, gain) if target_zero is None else (zero, gain, target_zero)
                if (any(type(value) not in (int, float) or not np.isfinite(value) for value in values)
                        or not -np.pi <= zero <= np.pi or gain == 0
                        or (target_zero is not None and not lower <= target_zero <= upper)):
                    raise ValueError(f"{path}: invalid calibration for {source} -> {target}")
                rest_angle = self.rest_pose_rad.get(side, {}).get(target)
                if rest_angle is not None and target_zero is not None and abs(target_zero - rest_angle) > 1e-9:
                    raise ValueError(f"{path}: target_zero_rad for {target} differs from its rest angle")
                axes.append((index, source, zero, gain, target_zero, lower, upper))
            if axes:
                self.axes[side] = tuple(axes)
        if not self.axes:
            raise ValueError(f"{path}: enable and calibrate at least one selected LTA binding")

    def map(self, sample, side, reference):
        target = reference.copy()
        saturated = 0
        for index, source, zero, gain, target_zero, lower, upper in self.axes[side]:
            delta = (sample.positions_rad[source] - zero + np.pi) % (2 * np.pi) - np.pi
            start = reference[index] if target_zero is None else target_zero
            requested = start + gain * delta
            saturated += int(not lower <= requested <= upper)
            target[index] = np.clip(requested, lower, upper)
        return target, saturated
