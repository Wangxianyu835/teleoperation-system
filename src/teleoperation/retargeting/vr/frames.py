"""Derived palm frames for Vision Pro input and loaded robot hands."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from teleoperation.retargeting.hand.coordinates import build_palm_basis
from teleoperation.retargeting.hand.topology import visionpro_fingers_to_points
from teleoperation.robots.hand_spec import load_hand_spec


def _matrix4(value):
    if value is None:
        return None
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape == (1, 4, 4):
        matrix = matrix[0]
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return None
    return matrix


def _unit(value):
    array = np.asarray(value, dtype=np.float64)
    length = float(np.linalg.norm(array))
    if not np.isfinite(length) or length <= 1e-9:
        return None
    return array / length


def _rotation_from_xyzw(quaternion):
    """PyBullet returns link quaternions as x, y, z, w."""
    x, y, z, w = (float(value) for value in quaternion)
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


@dataclass(frozen=True)
class PalmFrame:
    side: str
    timestamp: float
    local_rotation: np.ndarray
    world_rotation: np.ndarray
    forearm_direction: np.ndarray | None
    valid: bool = True
    reason: str = ""

    @property
    def normal(self):
        return self.world_rotation[:, 1]

    @property
    def longitudinal(self):
        return self.world_rotation[:, 0]

    @property
    def lateral(self):
        return self.world_rotation[:, 2]

    def to_dict(self):
        return {
            "side": self.side,
            "timestamp": self.timestamp,
            "valid": self.valid,
            "reason": self.reason,
            "local_rotation": self.local_rotation.tolist(),
            "world_rotation": self.world_rotation.tolist(),
            "forearm_direction": (
                None if self.forearm_direction is None
                else self.forearm_direction.tolist()
            ),
        }


@dataclass(frozen=True)
class RobotPalmFrame:
    side: str
    palm_origin: np.ndarray
    palm_rotation: np.ndarray
    wrist_origin: np.ndarray
    wrist_rotation: np.ndarray
    forearm_direction: np.ndarray
    mount_rotation: np.ndarray
    valid: bool = True
    reason: str = ""

    @property
    def normal(self):
        return self.palm_rotation[:, 1]

    def to_dict(self):
        return {
            "side": self.side,
            "valid": self.valid,
            "reason": self.reason,
            "palm_origin": self.palm_origin.tolist(),
            "palm_rotation": self.palm_rotation.tolist(),
            "wrist_origin": self.wrist_origin.tolist(),
            "wrist_rotation": self.wrist_rotation.tolist(),
            "forearm_direction": self.forearm_direction.tolist(),
            "mount_rotation": self.mount_rotation.tolist(),
        }


def source_palm_frame(
    wrist_transform,
    hand_transforms,
    forearm_transforms,
    side: str,
    timestamp: float,
) -> PalmFrame:
    """Build palm orientation from wrist pose and wrist-local hand matrices."""
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    wrist = _matrix4(wrist_transform)
    hands = None if hand_transforms is None else np.asarray(
        hand_transforms, dtype=np.float64,
    )
    forearms = None if forearm_transforms is None else np.asarray(
        forearm_transforms, dtype=np.float64,
    )
    invalid_local = np.eye(3)
    try:
        if wrist is None or not np.allclose(
            wrist[:3, :3].T @ wrist[:3, :3], np.eye(3), atol=2e-3,
        ):
            raise ValueError("missing or invalid wrist transform")
        if hands is None or hands.shape != (25, 4, 4) or not np.isfinite(hands).all():
            raise ValueError("missing or invalid local hand transforms")
        local_points = visionpro_fingers_to_points(hands, side)
        local_rotation = build_palm_basis(local_points, (0, 6, 11))
        world_hands = np.einsum("ij,njk->nik", wrist, hands)
        world_points = visionpro_fingers_to_points(world_hands, side)
        world_rotation = build_palm_basis(world_points, (0, 6, 11))
        forearm_direction = None
        if (forearms is not None and forearms.shape == (2, 4, 4)
                and np.isfinite(forearms).all()):
            world_forearm = wrist @ forearms[1]
            pair = visionpro_fingers_to_points(
                np.stack((wrist, world_forearm)), side,
            )
            forearm_direction = _unit(pair[1] - pair[0])
        return PalmFrame(
            side, float(timestamp), local_rotation, world_rotation,
            forearm_direction,
        )
    except Exception as error:
        return PalmFrame(
            side, float(timestamp), invalid_local, invalid_local,
            None, False, f"{type(error).__name__}: {error}",
        )


def robot_palm_frame(
    pybullet,
    body,
    client,
    robot_type: str,
    side: str,
    wrist_index: int,
    link_map=None,
) -> RobotPalmFrame:
    """Build the displayed robot palm frame from its actual link origins."""
    spec = load_hand_spec(robot_type, side)
    if link_map is None:
        infos = [
            pybullet.getJointInfo(body, index, physicsClientId=client)
            for index in range(pybullet.getNumJoints(body, physicsClientId=client))
        ]
        links = {info[12].decode(): index for index, info in enumerate(infos)}
    else:
        links = dict(link_map)
    missing = [name for name in spec.palm_frames if name not in links]
    if missing:
        raise ValueError(f"{robot_type}/{side} missing palm links: {missing}")

    def origin(name):
        state = pybullet.getLinkState(
            body, links[name], computeForwardKinematics=True,
            physicsClientId=client,
        )
        return np.asarray(state[4], dtype=np.float64)

    palm_origin, index_origin, middle_origin = [
        origin(name) for name in spec.palm_frames
    ]
    points = np.stack((palm_origin, index_origin, middle_origin))
    palm_rotation = build_palm_basis(points, (0, 1, 2))

    wrist_state = pybullet.getLinkState(
        body, int(wrist_index), computeForwardKinematics=True,
        physicsClientId=client,
    )
    wrist_origin = np.asarray(wrist_state[4], dtype=np.float64)
    wrist_rotation = _rotation_from_xyzw(wrist_state[5])
    forearm = _unit(palm_origin - wrist_origin)
    if forearm is None:
        forearm = palm_rotation[:, 0].copy()
    mount = wrist_rotation.T @ palm_rotation
    return RobotPalmFrame(
        side, palm_origin, palm_rotation, wrist_origin, wrist_rotation,
        forearm, mount,
    )
