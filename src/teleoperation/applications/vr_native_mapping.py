"""Map retargeted L21 angles onto the native hands of the three robots."""

from __future__ import annotations

import numpy as np

DIM_NAMES = {
    0: "hand_base_link",
    1: "index_mcp_roll", 2: "index_mcp_pitch", 3: "index_pip",
    4: "middle_mcp_roll", 5: "middle_mcp_pitch", 6: "middle_pip",
    7: "ring_mcp_roll", 8: "ring_mcp_pitch", 9: "ring_pip",
    10: "pinky_mcp_roll", 11: "pinky_mcp_pitch", 12: "pinky_pip",
    13: "thumb_cmc_roll", 14: "thumb_cmc_yaw", 15: "thumb_cmc_pitch",
    16: "thumb_mcp", 17: "thumb_ip",
}

PREFIX = {
    "h1_2": {"left": "L_", "right": "R_"},
    "gr1_t2": {"left": "L_", "right": "R_"},
    "g1": {"left": "left_hand_", "right": "right_hand_"},
}

NATIVE_MAP = {
    "h1_2": {
        "index_mcp_pitch": "{P}index_proximal_joint",
        "index_pip": "{P}index_intermediate_joint",
        "middle_mcp_pitch": "{P}middle_proximal_joint",
        "middle_pip": "{P}middle_intermediate_joint",
        "ring_mcp_pitch": "{P}ring_proximal_joint",
        "ring_pip": "{P}ring_intermediate_joint",
        "pinky_mcp_pitch": "{P}pinky_proximal_joint",
        "pinky_pip": "{P}pinky_intermediate_joint",
        "thumb_cmc_yaw": "{P}thumb_proximal_yaw_joint",
        "thumb_cmc_pitch": "{P}thumb_proximal_pitch_joint",
        "thumb_mcp": "{P}thumb_intermediate_joint",
        "thumb_ip": "{P}thumb_distal_joint",
    },
    "gr1_t2": {
        "index_mcp_pitch": "{P}index_proximal_joint",
        "index_pip": "{P}index_intermediate_joint",
        "middle_mcp_pitch": "{P}middle_proximal_joint",
        "middle_pip": "{P}middle_intermediate_joint",
        "ring_mcp_pitch": "{P}ring_proximal_joint",
        "ring_pip": "{P}ring_intermediate_joint",
        "pinky_mcp_pitch": "{P}pinky_proximal_joint",
        "pinky_pip": "{P}pinky_intermediate_joint",
        "thumb_cmc_yaw": "{P}thumb_proximal_yaw_joint",
        "thumb_cmc_pitch": "{P}thumb_proximal_pitch_joint",
        "thumb_ip": "{P}thumb_distal_joint",
    },
    "g1": {
        "index_mcp_pitch": "{P}index_0_joint",
        "index_pip": "{P}index_1_joint",
        "middle_mcp_pitch": "{P}middle_0_joint",
        "middle_pip": "{P}middle_1_joint",
        "thumb_cmc_yaw": "{P}thumb_0_joint",
        "thumb_cmc_pitch": "{P}thumb_1_joint",
        "thumb_mcp": "{P}thumb_2_joint",
    },
}


def build_mapping(robot_type: str, side: str, joint_ranges: dict) -> list:
    """Return ``(dimension, joint, sign, low, high)`` for supported hand joints."""
    prefix = PREFIX[robot_type][side]

    def sign_of(low: float, high: float) -> float:
        return 1.0 if abs(high) >= abs(low) else -1.0

    mapping = []
    for dimension, semantic in DIM_NAMES.items():
        template = NATIVE_MAP[robot_type].get(semantic)
        if template is None:
            continue
        joint = template.format(P=prefix)
        if joint not in joint_ranges:
            continue
        low, high = joint_ranges[joint]
        mapping.append((dimension, joint, sign_of(low, high), low, high))
    return mapping


def map_angles(angles, mapping, *, limit_mode: str = "clamp"):
    """Map one 18-value retargeted L21 frame to native hand joint targets."""
    values = np.asarray(angles, dtype=np.float64)
    if values.shape != (18,) or not np.isfinite(values).all():
        raise ValueError("Native hand mapping requires a finite 18-value frame")
    if limit_mode not in ("clamp", "rescale"):
        raise ValueError("limit_mode must be clamp or rescale")

    targets = {}
    clipped = 0
    for dimension, joint, sign, low, high in mapping:
        # ``angles`` uses the canonical L21 layout: index 0 is the fixed
        # hand-base placeholder and semantic dimension N is at index N.
        # Subtracting one here shifted every finger command by one joint.
        value = sign * float(values[dimension])
        if value < low or value > high:
            clipped += 1
        targets[joint] = float(np.clip(value, low, high))
    return targets, clipped


def apply_native_hand(pybullet, body, joint_indices, targets, *, force=200.0,
                      physics_client_id=0) -> None:
    for joint, value in targets.items():
        pybullet.setJointMotorControl2(
            body,
            joint_indices[joint],
            pybullet.POSITION_CONTROL,
            targetPosition=float(value),
            force=force,
            physicsClientId=physics_client_id,
        )
