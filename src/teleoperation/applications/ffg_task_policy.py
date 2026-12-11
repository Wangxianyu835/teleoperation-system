"""Drive benchmark tasks from FFG hand samples and optional Linker TA arm samples."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from ffg_capture.replay import load_ffg_session
from teleoperation.inputs.ffg import LiveFFG
from teleoperation.inputs.linker_ta_can import LinkerTACANReplay, LinkerTACANSource
from teleoperation.retargeting.arm.linker_ta_mapping import NativeLinkerTAArmMapper
from teleoperation.retargeting.hand.ffg_mapping import FFGCalibration, FFGJointMapper
from teleoperation.robots.control_spec import load_robot_control_spec


def _action_positions(env) -> np.ndarray:
    import pybullet as p

    return np.asarray(
        [
            p.getJointState(env.robot_id, int(index), physicsClientId=env.client)[0]
            for index in env.action_joint_indices
        ],
        dtype=np.float64,
    )


class TimedFFGReplay:
    """Return the latest recorded FFG sample for each side at simulation time."""

    def __init__(self, paths: dict[str, Path]):
        if not paths:
            raise ValueError("FFG replay requires at least one hand recording")
        self._timeline: dict[str, list[tuple[int, object]]] = {}
        self.origin_ns = None
        self.latest_samples = {}
        maximum_age_ns = 150_000_000
        self.maximum_age_ns = maximum_age_ns
        for side, path in paths.items():
            sessions = load_ffg_session(path)
            if side not in sessions:
                raise ValueError(f"{path} has no {side} FFG stream")
            samples = []
            # Reuse the package reader's schema and calibration checks.
            from ffg_capture.replay import iter_samples

            for sample in iter_samples(sessions[side][0]):
                samples.append((int(sample.host_time_ns), sample))
            samples.sort(key=lambda item: item[0])
            if not samples:
                raise ValueError(f"{path} contains no {side} FFG samples")
            start = samples[0][0]
            self._timeline[side] = [
                (timestamp - start, sample) for timestamp, sample in samples
            ]
        if not self._timeline:
            raise ValueError("FFG replay contains no samples")

    def latest(self, now_ns=None):
        if now_ns is None:
            now_ns = time.monotonic_ns()
        if self.origin_ns is None:
            self.origin_ns = int(now_ns)
        elapsed_ns = int(now_ns) - self.origin_ns
        for side, samples in self._timeline.items():
            while samples and samples[0][0] <= elapsed_ns:
                relative_time, sample = samples.pop(0)
                adjusted_time = int(now_ns) - (elapsed_ns - relative_time)
                self.latest_samples[side] = replace(
                    sample, host_time_ns=max(0, adjusted_time)
                )
        return dict(self.latest_samples)

    def start(self):
        return None

    def close(self):
        return None


class FFGTaskPolicy:
    """Callable policy compatible with ``devtools/task_eval.run_trial``."""

    def __init__(
        self,
        env,
        *,
        source: str,
        left_h5: str | None = None,
        right_h5: str | None = None,
        left_port: str | None = None,
        right_port: str | None = None,
        left_calibration: str | None = None,
        right_calibration: str | None = None,
        left_map: str | None = None,
        right_map: str | None = None,
        ta_mode: str = "off",
        ta_can: tuple[str, str] | None = None,
        ta_replay: str | None = None,
        ta_map: str | None = None,
        rate_hz: float = 30.0,
        substeps: int = 8,
        max_age_ms: float = 150.0,
        arm_max_velocity: float = 1.0,
        hand_max_velocity: float = 2.0,
        camera_view_path: str | None = None,
        **_: object,
    ):
        if source not in {"live", "recording"}:
            raise ValueError("FFG source must be live or recording")
        self.env = env
        self.source_kind = source
        self.rate_hz = float(rate_hz)
        self.substeps = max(1, int(substeps))
        self.max_age_ns = int(max_age_ms * 1_000_000)
        self.arm_max_velocity = float(arm_max_velocity)
        self.hand_max_velocity = float(hand_max_velocity)
        self.stack = ExitStack()
        self.sequence = 0
        self.steps = 0
        self.action = _action_positions(env)
        self.action_names = {name: index for index, name in enumerate(env.action_joint_names)}
        self.spec = load_robot_control_spec(env.robot_type, resource_overrides={"parts": "both", "side": "both"})
        self.hand_specs = self.spec.hand_specs
        self.hand_mappers = {}
        self.arm_mapper = None
        self.stats = {
            "ffg_samples": Counter(),
            "ta_samples": Counter(),
            "rejected": Counter(),
        }
        calibrations = {"left": left_calibration, "right": right_calibration}
        mappings = {"left": left_map, "right": right_map}
        for side in ("left", "right"):
            calibration_path = calibrations[side]
            if calibration_path is None:
                continue
            spec = self.hand_specs[side]
            calibration = FFGCalibration(side, Path(calibration_path))
            mapping_path = mappings[side]
            if mapping_path is None:
                mapping_path = (
                    Path(__file__).resolve().parents[3]
                    / "gloves"
                    / "configs"
                    / f"ffg_{env.robot_type}_{side}_mapping.example.json"
                )
            self.hand_mappers[side] = FFGJointMapper(
                spec, calibration, Path(mapping_path)
            )

        if source == "recording":
            paths = {}
            if left_h5:
                paths["left"] = Path(left_h5)
            if right_h5:
                paths["right"] = Path(right_h5)
            self.ffg = TimedFFGReplay(paths)
        else:
            ports = {
                key: value
                for key, value in (("left", left_port), ("right", right_port))
                if value
            }
            if not ports:
                raise ValueError("Live FFG requires at least one serial port")
            import logging

            self.ffg = LiveFFG(ports, logging.getLogger(__name__))

        self.ta = None
        self.ta_origin_ns = time.monotonic_ns()
        if ta_mode == "live":
            if not ta_can or not ta_map:
                raise ValueError("Live LTA requires CAN interface/channel and mapping")
            self.ta = LinkerTACANSource.from_adapter(
                *ta_can, rate_hz=60, timeout_ms=15
            )
            self.arm_mapper = NativeLinkerTAArmMapper(self.spec, Path(ta_map))
        elif ta_mode == "recording":
            if not ta_replay or not ta_map:
                raise ValueError("LTA replay requires a recording and mapping")
            handle = self.stack.enter_context(Path(ta_replay).open(encoding="utf-8"))
            self.ta = LinkerTACANReplay(handle)
            self.arm_mapper = NativeLinkerTAArmMapper(self.spec, Path(ta_map))
        elif ta_mode != "off":
            raise ValueError("Unsupported LTA mode")

        self.ffg.start()
        if isinstance(self.ta, LinkerTACANSource):
            self.ta.start()
        self.origin_ns = time.monotonic_ns()
        self._closed = False

    def _fill_hand(self, side: str, sample, now_ns: int) -> None:
        mapper = self.hand_mappers.get(side)
        if mapper is None or sample is None:
            self.stats["rejected"][f"{side}:no_mapper_or_sample"] += 1
            return
        if not 0 <= now_ns - sample.host_time_ns <= self.max_age_ns:
            self.stats["rejected"][f"{side}:ffg_stale"] += 1
            return
        result, _ = mapper.map(sample)
        if not result.valid or result.positions is None:
            self.stats["rejected"][f"{side}:ffg_invalid"] += 1
            return
        named = mapper.spec.expand(result.positions)
        self._apply_named(named, max_velocity=self.hand_max_velocity)
        self.stats["ffg_samples"][side] += 1

    def _fill_arm(self, side: str, sample, now_ns: int) -> None:
        if self.arm_mapper is None or sample is None:
            return
        if not 0 <= now_ns - sample.host_time_ns <= self.max_age_ns:
            self.stats["rejected"][f"{side}:ta_stale"] += 1
            return
        part = self.spec.parts[f"{side}_arm"]
        reference = np.asarray(
            [self.action[self.action_names[name]] for name in part.joint_names]
        )
        target, saturated = self.arm_mapper.map(sample, side, reference)
        named = dict(zip(part.joint_names, target))
        self._apply_named(named, max_velocity=self.arm_max_velocity)
        self.stats["ta_samples"][f"{side}_saturated_axes"] += int(saturated)
        self.stats["ta_samples"][side] += 1

    def _apply_named(self, named: dict[str, float], *, max_velocity: float) -> None:
        dt = max(1.0 / self.rate_hz, 1e-4)
        for name, value in named.items():
            index = self.action_names.get(name)
            if index is None:
                continue
            value = float(np.clip(value, -4 * np.pi, 4 * np.pi))
            maximum = max_velocity * dt
            self.action[index] += np.clip(
                value - self.action[index], -maximum, maximum
            )

    def __call__(self, step: int):
        self.steps = int(step) + 1
        if int(step) % self.substeps != 0:
            return self.action
        now_ns = time.monotonic_ns()
        samples = self.ffg.latest()
        for side, sample in samples.items():
            self._fill_hand(side, sample, now_ns)
        if self.ta is not None:
            arm_samples = self.ta.latest(now_ns)
            for side, sample in arm_samples.items():
                self._fill_arm(side, sample, now_ns)
        return self.action

    def apply_action(self, env) -> None:
        env.task.apply_action(
            self.action,
            joint_indices=env.action_joint_indices,
            force=200.0,
        )

    def success_allowed(self, env):
        return True, ""

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if isinstance(self.ta, LinkerTACANSource):
                self.ta.close()
            self.ffg.close()
        finally:
            self.stack.close()

    def report(self) -> dict:
        return {
            "source": self.source_kind,
            "ffg_samples": dict(self.stats["ffg_samples"]),
            "ta_samples": dict(self.stats["ta_samples"]),
            "rejected": dict(self.stats["rejected"]),
            "steps": self.steps,
            "hand_mappers": {
                side: list(mapper.joints) for side, mapper in self.hand_mappers.items()
            },
            "ta_enabled": self.ta is not None,
        }
