"""Convert calibrated Linker TA master axes to named TRON2A joints."""

import json
from pathlib import Path

import numpy as np

from teleoperation.inputs.linker_ta import TA_NAMES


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
