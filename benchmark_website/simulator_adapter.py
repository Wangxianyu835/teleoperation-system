#!/usr/bin/env python3
"""Adapter between the website and the existing teleoperation runner.

The website deliberately does not hard-code a CLI that may change. Point
``TELEOP_RUNNER`` at your command, then adapt ``build_argv`` to your flag names.

Examples:
    # inspect the command only
    python simulator_adapter.py --task pickcube --robot h1_2 --input "Vision Pro"

    # actually run once (requires TELEOP_RUNNER)
    TELEOP_RUNNER="python -m teleoperation.applications.robot_session" \
        python simulator_adapter.py --task pickcube --robot h1_2 --input "Vision Pro" --execute
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass


@dataclass
class TrialPlan:
    task: str
    robot: str
    input: str
    command: list[str]
    execute: bool

    def to_dict(self):
        return asdict(self)


def build_argv(task: str, robot: str, input_mode: str) -> list[str]:
    runner = os.environ.get("TELEOP_RUNNER", "").strip()
    if not runner:
        # Safe default for a fresh checkout: print a plan, never touch sim.
        return [
            "python", "-m", "teleoperation.applications.robot_session",
            "--task", task, "--robot", robot, "--input", input_mode,
        ]
    return shlex.split(runner) + [
        "--task", task,
        "--robot", robot,
        "--input", input_mode,
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan / launch one benchmark trial")
    parser.add_argument("--task", required=True, help="task slug, e.g. pickcube")
    parser.add_argument("--robot", required=True, choices=["h1_2", "gr1_t2", "g1"])
    parser.add_argument("--input", required=True, choices=["MediaPipe", "Vision Pro", "FFG + LTA"])
    parser.add_argument("--execute", action="store_true", help="actually run; default is dry-run")
    args = parser.parse_args()

    plan = TrialPlan(args.task, args.robot, args.input, build_argv(args.task, args.robot, args.input), args.execute)
    print("TRIAL PLAN")
    print(f"  task  : {plan.task}")
    print(f"  robot : {plan.robot}")
    print(f"  input : {plan.input}")
    print(f"  cmd   : {' '.join(shlex.quote(part) for part in plan.command)}")

    if not args.execute:
        print("\nDry run. Add --execute (and set TELEOP_RUNNER) to launch.")
        return 0
    if not os.environ.get("TELEOP_RUNNER", "").strip():
        print("\nRefusing to execute without TELEOP_RUNNER; set it to your real entry point.", file=sys.stderr)
        return 2

    print("\nLaunching...")
    return subprocess.call(plan.command)


if __name__ == "__main__":
    raise SystemExit(main())
