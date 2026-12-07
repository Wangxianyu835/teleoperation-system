"""写一份「假的 Vision Pro 录制」用于离线验证 VR 链路（不需要 AVP）。

格式与 ``VisionProReplayInput`` 认的一致（见 ``docs/RETARGETING_PIPELINE.md`` §4.6）：

* attrs ``source=visionpro``、``wrist_reference_frame=visionpro_sdk_zup``
* ``timestamps`` (N,)
* ``{left,right}_hand_transforms`` (N, 25, 4, 4)
* ``{left,right}_wrist_transform`` (N, 4, 4)
* ``head_transform`` (N, 4, 4)

默认生成「右腕沿 +Y 前伸 12 cm、同时抬 6 cm」的轨迹，手指关节按一条直的手掌骨架摆开 ——
只为了让 ``VisionProMetricAdapter`` 拿到合法形状，不追求解剖学正确。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

FINGER_LENGTHS = {"thumb": 0.055, "index": 0.085, "middle": 0.090,
                  "ring": 0.080, "pinky": 0.065}
FINGER_JOINTS = {"thumb": 4, "index": 5, "middle": 5, "ring": 5, "pinky": 5}
FINGER_X = {"thumb": -0.030, "index": -0.012, "middle": 0.0,
            "ring": 0.012, "pinky": 0.026}


def finger_offsets() -> np.ndarray:
    """25 个关节：腕 + 五根手指各 4-5 节，沿 +Y 摊开（只为形状合法）。"""
    points = [np.zeros(3)]                      # 0 = 腕
    for name, count in FINGER_JOINTS.items():
        for step in range(1, count + 1):
            fraction = step / float(count)
            points.append(np.array([
                FINGER_X[name] * (0.4 + 0.6 * fraction),
                FINGER_LENGTHS[name] * fraction,
                0.0]))
    return np.asarray(points, dtype=np.float64)


def build(path: Path, frames: int = 60, fps: float = 30.0,
          origin=(0.20, 0.35, 1.00), forward_m: float = 0.12,
          lift_m: float = 0.06) -> dict:
    import h5py

    offsets = finger_offsets()
    if offsets.shape != (25, 3):
        raise ValueError("finger offsets must be 25 x 3")
    timestamps = np.arange(frames, dtype=np.float64) / float(fps)
    step = np.linspace(0.0, 1.0, frames)[:, None]
    base = np.asarray(origin, dtype=np.float64)
    # Y 前伸、Z 抬高（SDK 是 Z-up）；X 只做 1 cm 的横向摆动让旋转也非零。
    path_points = base + np.concatenate([
        0.01 * np.sin(step * np.pi), forward_m * step, lift_m * step], axis=1)

    def _matrix(position, yaw_deg: float) -> np.ndarray:
        theta = np.deg2rad(yaw_deg)
        rotation = np.array([[np.cos(theta), 0.0, np.sin(theta)],
                             [0.0, 1.0, 0.0],
                             [-np.sin(theta), 0.0, np.cos(theta)]])
        matrix = np.eye(4)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = position
        return matrix

    wrists = np.stack([_matrix(point, 20.0 * float(value[0]))
                       for point, value in zip(path_points, step)])
    hands = np.stack([
        np.stack([_matrix(point + offset, 0.0) for offset in offsets])
        for point in path_points])
    head = np.stack([_matrix(np.asarray([0.0, 0.0, 1.65]), 0.0)] * frames)
    hand_transforms = np.stack([hands, hands.copy()])       # left, right
    wrist_transforms = np.stack([wrists, wrists.copy()])
    valid = np.ones((frames,), dtype=bool)

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs["source"] = "visionpro"
        handle.attrs["wrist_reference_frame"] = "visionpro_sdk_zup"
        handle.attrs["synthetic"] = True
        handle.create_dataset("timestamps", data=timestamps)
        for index, side in enumerate(("left", "right")):
            handle.create_dataset(f"{side}_hand_transforms",
                                  data=hand_transforms[index])
            handle.create_dataset(f"{side}_wrist_transform",
                                  data=wrist_transforms[index])
            handle.create_dataset(f"{side}_valid", data=valid)
        handle.create_dataset("head_transform", data=head)
    return {"path": str(path), "frames": frames,
            "wrist_travel_m": float(np.linalg.norm(path_points[-1, :2]
                                                   - path_points[0, :2]))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="make_fake_vr_h5")
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/tmp_probe/fake_vr.h5"))
    parser.add_argument("--frames", type=int, default=60)
    args = parser.parse_args(argv)
    info = build(args.output, frames=args.frames)
    print(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
