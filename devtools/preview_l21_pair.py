"""Inspect both L21 hands at their reference pose and under motor hold."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from teleoperation.robots.control_spec import load_robot_control_spec
from teleoperation.simulation.robot_backends import SimulationGroup
from teleoperation.simulation.robot_part_scene import RobotPartSceneBuilder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Measure one simulated second without a window")
    args = parser.parse_args()
    spec = load_robot_control_spec("tron2a_l21", resource_overrides={"parts": "hands", "side": "both"})
    reference = spec.reference_frame(0, 0.0)
    group = SimulationGroup(gui=not args.headless)
    try:
        backend = RobotPartSceneBuilder().build(spec, group=group, solve_arms=False)
        backend.validate(reference)
        bullet, client = group.scene.p, group.scene.cid
        if not args.headless:
            print("Space: run or pause. R: restore the reference pose. Q: quit.", flush=True)
        paused = not args.headless
        control_hz = 30
        steps_per_tick = round(1 / (control_hz * group.time_step))
        peak_errors = {key: np.zeros_like(part.positions) for key, part in reference.parts.items()}
        ticks = 0

        while group.alive():
            started = time.monotonic()
            if not args.headless:
                keys = bullet.getKeyboardEvents(physicsClientId=client)
                if keys.get(ord("q"), 0) & bullet.KEY_WAS_TRIGGERED:
                    break
                if keys.get(ord(" "), 0) & bullet.KEY_WAS_TRIGGERED:
                    paused = not paused
                if keys.get(ord("r"), 0) & bullet.KEY_WAS_TRIGGERED:
                    for key, part in reference.parts.items():
                        body = backend.part_bodies[key]
                        for name, position in zip(part.joint_names, part.positions):
                            bullet.resetJointState(
                                body, backend.names[body][name], float(position),
                                targetVelocity=0, physicsClientId=client,
                            )
                        peak_errors[key].fill(0)
                    ticks = 0
                    paused = True
            if not paused:
                backend.write(reference)
                if ticks < control_hz:
                    for _ in range(steps_per_tick):
                        group.advance(1)
                        for key, measured in backend.read_state().items():
                            error = np.abs(measured - reference.parts[key].positions)
                            np.maximum(peak_errors[key], error, out=peak_errors[key])
                    ticks += 1
                    if ticks == control_hz:
                        for key, errors in peak_errors.items():
                            index = int(np.argmax(errors))
                            joint = reference.parts[key].joint_names[index]
                            peak = errors[index]
                            print(f"{key} {joint}: {peak:.6f} rad ({np.degrees(peak):.2f} deg)", flush=True)
                        if args.headless:
                            return 0
                else:
                    group.advance(steps_per_tick)
            if not args.headless:
                time.sleep(max(0, started + 1 / control_hz - time.monotonic()))
    finally:
        group.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
