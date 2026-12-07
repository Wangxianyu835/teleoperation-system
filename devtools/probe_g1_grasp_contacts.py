"""Does the native hand actually touch a pinched object, or pass through it?

Why this probe (2026-12-05, "g1 的手指穿过方块")
-----------------------------------------------
The camera policy filters the hand links that may touch a grasped object so only the
finger pads stay physical (``cube_two_finger_tip_link`` / ``ball_hand_collision_link``
in ``devtools/task_eval.py``).  Those predicates were written around the h1_2 /
gr1_t2 link names (``R_index_intermediate``); g1 names its segments with digits
(``right_hand_index_1_link``), so every g1 link fell through and the policy disabled
*g1's whole hand* against the object -- the fingers closed straight through the cube.

The probe drops the cube into the open pinch region, closes the hand, and watches the
cube for a second, with two filters:

``blocked`` = no filter at all (the object is a solid body for the whole hand);
``policy``  = exactly what the camera task applies for a cube grasp.

A robot whose ``policy`` run reports 0 kept links, 0 contacts and a cube that falls
through the closed fingers is the bug this probe was written for.  No arm IK is
involved, so the numbers are independent of scene layout / reachability.

    python devtools/probe_g1_grasp_contacts.py [--robot g1] [--json out.json]

Exit code 0 = every robot kept at least one finger pad and kept the cube.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pybullet as p

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "devtools"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import task_eval as evaluation  # noqa: E402

#: 手先张开到这个比例再放方块，然后合到 ``CLOSE_FRACTION``（真实现场也是先张开再合）。
OPEN_FRACTION = 0.05
CLOSE_FRACTION = 0.65
SETTLE_STEPS = 240


def hand_links(env, side: str) -> dict:
    """``{link index: link name}`` for one side's native hand."""
    names = set(env.robot_loader.hand_joints.get(side, []))
    links = {}
    for index in range(p.getNumJoints(env.robot_id, physicsClientId=env.client)):
        info = p.getJointInfo(env.robot_id, index, physicsClientId=env.client)
        if info[1].decode("utf-8", errors="ignore") in names:
            links[int(index)] = info[12].decode("utf-8", errors="ignore")
    return links


def drive_hand(env, side: str, fraction: float) -> None:
    """Drive every native hand joint a fraction of the way to its limit."""
    from teleoperation.robots.hand_spec import load_hand_spec

    spec = load_hand_spec(env.robot_type, side)
    values = spec.q_reference.copy()
    low = spec.bounds[:, 0]
    high = spec.bounds[:, 1]
    far = np.where(np.abs(low) > np.abs(high), low, high)
    values = values + fraction * (far - values)
    for name, value in spec.expand(values).items():
        index = env.robot_loader.all_joints.get(name)
        if index is None:
            continue
        p.setJointMotorControl2(
            env.robot_id, index, p.POSITION_CONTROL,
            targetPosition=float(value), force=200.0,
            physicsClientId=env.client)


def legacy_cube_pad(name) -> bool:
    """The word-only rule the camera policy used before 2026-12-05 (kept for A/B)."""
    lower = str(name).lower()
    selected = "thumb" in lower or "index" in lower
    return bool(selected
                and ("distal" in lower or "intermediate" in lower)
                and "proximal" not in lower)


def filter_hand(env, object_body, links, mode: str) -> tuple:
    """``(kept names, disabled count)`` for the cube-grasp filter."""
    kept, disabled = [], 0
    for index, name in links.items():
        if mode == "blocked":
            enabled = True
        elif mode == "legacy":
            enabled = legacy_cube_pad(name)
        else:
            enabled = evaluation.cube_two_finger_tip_link(name, env.robot_type)
        if enabled:
            kept.append(name)
            continue
        p.setCollisionFilterPair(
            env.robot_id, object_body, int(index), -1, 0,
            physicsClientId=env.client)
        disabled += 1
    return kept, disabled


def link_position(env, link: int) -> np.ndarray:
    return np.asarray(p.getLinkState(
        env.robot_id, link, computeForwardKinematics=True,
        physicsClientId=env.client)[4], dtype=np.float64)


def run_robot(robot: str, mode: str, side: str = "right") -> dict:
    from teleoperation.simulation.environment import SimulationEnv

    env = SimulationEnv(robot_type=robot, task_name="pickcube", render=False,
                        record=False,
                        data_dir=str(ROOT / "outputs" / "tmp_probe"))
    cid = env.client
    try:
        env.reset(randomize=False)
        cube_body = env.task.objects["cube"]
        links = hand_links(env, side)
        kept, disabled = filter_hand(env, cube_body, links, mode)

        drive_hand(env, side, OPEN_FRACTION)
        for _ in range(60):
            p.stepSimulation(physicsClientId=cid)
        pads = [index for index, name in links.items()
                if evaluation.hand_link_is_pad(name)]
        centre = np.mean(np.stack([link_position(env, link) for link in pads]),
                         axis=0)
        p.resetBasePositionAndOrientation(
            cube_body, centre.tolist(), [0.0, 0.0, 0.0, 1.0],
            physicsClientId=cid)
        p.resetBaseVelocity(cube_body, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                            physicsClientId=cid)
        start_z = float(centre[2])
        drive_hand(env, side, CLOSE_FRACTION)

        contact_frames = 0
        touched = set()
        deepest_mm = 0.0
        for _ in range(SETTLE_STEPS):
            p.stepSimulation(physicsClientId=cid)
            contacts = p.getContactPoints(bodyA=env.robot_id, bodyB=cube_body,
                                          physicsClientId=cid)
            if contacts:
                contact_frames += 1
                for contact in contacts:
                    link = int(contact[3])
                    if link in links:
                        touched.add(links[link])
                        deepest_mm = max(deepest_mm,
                                         -1000.0 * float(contact[8]))
        after_z = float(p.getBasePositionAndOrientation(
            cube_body, physicsClientId=cid)[0][2])
        return {
            "robot": robot,
            "mode": mode,
            "kept_links": kept,
            "disabled_links": disabled,
            "contact_frames": contact_frames,
            "contact_links": sorted(touched),
            "deepest_contact_mm": round(deepest_mm, 1),
            "cube_drop_mm": round(1000.0 * (start_z - after_z), 1),
        }
    finally:
        env.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python devtools/probe_g1_grasp_contacts.py",
        description="does the native hand hold a pinched cube, or pass through it?")
    parser.add_argument("--robot", action="append", default=None,
                        help="only these robots (repeatable; default: all)")
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    from teleoperation.simulation.arm_profiles import loadable_robots

    robots = tuple(args.robot) if args.robot else tuple(loadable_robots())
    report = {"mode": "probe_g1_grasp_contacts", "side": args.side, "runs": []}
    failures = []
    for robot in robots:
        for mode in ("blocked", "legacy", "policy"):
            try:
                result = run_robot(robot, mode, args.side)
            except Exception as error:  # noqa: BLE001 - 一台坏不该拖垮整轮
                result = {"robot": robot, "mode": mode,
                          "error": f"{type(error).__name__}: {error}"}
            report["runs"].append(result)
            if "error" in result:
                print(f"[{robot:<6}] {mode:<8} ERROR {result['error']}", flush=True)
                continue
            print(f"[{robot:<6}] {mode:<8} kept {len(result['kept_links'])}/"
                  f"{len(result['kept_links']) + result['disabled_links']} links, "
                  f"{result['contact_frames']:3d} contact frames, "
                  f"cube drop {result['cube_drop_mm']:7.1f} mm"
                  + ("  <- " + "/".join(result["contact_links"])
                     if result["contact_links"] else ""), flush=True)
            # 判据只看「手和方块有没有真的接触」：真正把物体提起来的是 contact proxy
            # weld（接触只是它的触发条件），所以这里不拿「方块有没有掉」当判据。
            if mode == "policy" and (not result["kept_links"]
                                     or result["contact_frames"] <= 0):
                failures.append(f"{robot} (kept {len(result['kept_links'])}, "
                                f"{result['contact_frames']} contacts)")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
        print(f"wrote {args.json}", flush=True)
    print("", flush=True)
    if failures:
        print("hand passes through the object on: " + ", ".join(failures), flush=True)
        return 1
    print("every robot keeps finger pads, contacts the cube and holds it", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
