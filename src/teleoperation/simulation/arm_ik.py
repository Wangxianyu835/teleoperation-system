"""Per-robot PyBullet arm IK: drive whichever arm the scene actually loaded.

Our simulation-side replacement for the TRON2A-only path in
``retargeting/arm/ik.py``.  The teammate's module stays untouched (rule 3); the
choice of arm happens *here*, keyed by ``robot_type``:

    profile = profile_for(robot_type)           # simulation/arm_profiles.py
    ik = PyBulletArmIK(body, cid, robot_type)   # this file
    ik.solve("right", target)                   # -> {joint name: angle}
    ik.apply("right", values)                   # -> POSITION_CONTROL that arm

The recipe is the one measured on 2026-10-10 (steady-state wrist residual 10-22 mm
on all three paper robots; see docs/multi-robot-arm.md):

1. the target is given in the robot's **base frame** and converted to world with
   the body's own base pose -- the base sits ``base_z`` metres above the plane, so
   a base-frame target that skips the conversion lands 866 mm low on H1-2;
2. ``calculateInverseKinematics`` runs with the model's own limits/ranges/rest
   poses (rest poses = the current joint angles, so the redundant 7 DoF arm stays
   near where it already is);
3. ``ik_mode`` comes from the profile: ``"pose"`` keeps the orientation constraint
   (h1_2 only), ``"position"`` drops it (gr1_t2 has no wrist link at all, and g1's
   wrist tracks the uncalibrated orientation convention poorly);
4. only that side's arm joints are written; every other joint stays under the
   scene's hold motors (see ``applications/arm_scene_driver.py``), so legs, waist
   and head do not drift.

What this is not: a hand-eye calibration.  The operator-to-robot mapping is the
per-robot tuning in ``arm_profiles.py``.  The orientation convention is not
calibrated either, which is why ``ik_mode="position"`` drops the constraint on the
two robots where the absolute convention did not hold up.  The way out is to stop
using an absolute orientation at all: ``solve(..., orientation_frame="neutral")``
takes the caller's quaternion as a **rotation relative to the build-time wrist
pose** (``self.neutral_orientation``) and composes

    R_target = R_neutral_ee * R_relative          (quaternion_multiply below)

That is the paper's "wrist 4x4 target" with the uncalibrated part factored out:
whatever the operator-to-robot axis convention is, it cancels inside the relative
rotation, and each robot gets its own neutral -- measured 2026-10-12, see
``docs/multi-robot-arm.md`` section 8.
"""

from __future__ import annotations

from dataclasses import replace
from math import acos, degrees, pi, radians

import numpy as np

from teleoperation.simulation.arm_profiles import (
    SIDES,
    ArmProfile,
    profile_for,
    resolve_joint_names,
)
from teleoperation.simulation.hand_mount import (
    find_hand_base_link,
    measure_hand_frame,
    robot_hand_link_indices,
)
from teleoperation.robots.hand_spec import load_hand_spec
from teleoperation.retargeting.arm.wrist_targets import rotation_matrix_to_quaternion

PHYSICS_DT = 1.0 / 240.0
ARM_FORCE = 200.0
IK_ITERATIONS = 200
IK_RESIDUAL_THRESHOLD = 1e-5
#: 手臂链里的定位关键字：肩（上臂起点）与肘。三台的命名都含这两个词（实测 2026-10-12）。
SHOULDER_KEYWORD = "shoulder"
ELBOW_KEYWORD = "elbow"
#: 「腕」关节（名字里含这个词的那些）：``orientation_scope="wrist"`` 里无条件放开它们。
WRIST_KEYWORD = "wrist"
#: ``frame @ G1_PALM_FRAME``: re-label g1's raw fingers/thumb measurement as the
#: fingers / palm-side / palm-axis columns the operator's frame uses.
#:
#: Why it is needed (measured 2026-12-05, ``devtools/probe_hand_absolute_map.py``):
#: ``compute_hand_frame`` builds ``e3 = e1 x e2`` from fingers x thumb, which is the
#: palm axis only while the thumb lies in the palm plane (that is why h1_2 and gr1_t2
#: can use the raw measurement).  g1's (Unitree 3-finger) thumb has both finger joints
#: on axis +Z and its links along +Y -- right ``thumb_2`` at ``y=+65 mm``, left at
#: ``-65 mm`` -- i.e. it sticks out of the palm face, so the raw e3 lands on the
#: finger-spread axis, 90 degrees away from the palm face.
#:
#: Which face is the palm: the palm mesh spans 87 x 42 x 88 mm (thinnest along Y, so
#: the plate's faces are +-Y) and the two fingers -- spread along z, flexing about +Z
#: -- curl toward +Y, which is also the side the thumb comes from.  So +Y is the palm
#: side on the right hand and -Y on the left (the left thumb sits at -Y).
#:
#: This relabelling puts the palm axis in column 3 for the left hand; ``_RIGHT`` below
#: rolls it another 180 degrees because the two sides are mirror images and the bridge's
#: operator frame is asymmetric in the same way (see ``g1_palm_frame``).
G1_PALM_FRAME = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, -1.0, 0.0],
])
#: Right hand: 180-degree roll about the finger axis.
#:
#: The bridge rolls the operator palm frame by 180 degrees about the finger axis before
#: targeting it (``--arm-hand-roll-deg 180``, see docs/multi-robot-arm.md 8.26.4).  That
#: leaves column 3 on the **back of the hand** for the right hand and on the **palm** for
#: the left -- exactly what h1_2 / gr1_t2 measure from their raw fingers x thumb
#: (``f x t`` is the back on a right hand and the palm on a mirror-image left hand).
#: g1's palm axis is -Y on both sides, so the left keeps the plain relabelling and the
#: right needs the extra roll; both then read ``[fingers, +Z side, -Y palm/back axis]``.
G1_PALM_FRAME_RIGHT = G1_PALM_FRAME @ np.diag([1.0, -1.0, -1.0])


def g1_palm_frame(side: str) -> np.ndarray:
    """``G1_PALM_FRAME`` for one side (``_RIGHT`` roll included); see those constants."""
    return G1_PALM_FRAME if side == "left" else G1_PALM_FRAME_RIGHT
#: ``_distal_joints`` 判「只滚不摆」时把单个关节拧开的角度（度），以及判据：
#: 前臂方向变化 <= 这个角度、肘点位移 <= 1 mm，才算「转手不摆臂」。
ROLL_PROBE_DEG = 30.0
ROLL_PROBE_MAX_DEG = 2.0
#: 「肘跟手」（``posture_from_bend``）在加载时量肘关节正方向用的探针角（度）：把该关节拧
#: +PROBE 一次，看「肩-肘-腕夹角」变多少。三台的肘关节正方向约定不一样（h1_2 与 gr1_t2 相反），
#: 所以符号只能量，不能写死 —— 写死就会在某一台上把「跟你一样弯」做成「反着弯」。
ELBOW_POSTURE_PROBE_DEG = 5.0
#: ``|d(夹角)/d(关节角)|`` 低于它就认为这个关节不是肘的弯曲关节：量不到就如实退回历史行为
#: （见 ``_measure_elbow_posture``），而不是把一个斜率为 0 的参考交给 IK。
ELBOW_POSTURE_MIN_SLOPE = 0.2
#: 「夹角」在完全伸直处的值（``elbow_bend_degrees`` 的口径）：零空间参考不许把肘推到
#: 「比伸直还直」的那一侧。实测 g1 加载姿势只剩 7 度余量，往那边推 40 度会让夹角越过 180
#: 折返（178 -> 147），参考就变成「跟位置任务对着干」——正是 ``restPoses`` 的老毛病（§8.16）。
BEND_STRAIGHT_DEG = 180.0
#: 「加载姿势下的肘被弯到了反面」的判据与修法（2026-11-09 现场「GR1-T2 的肘关节角度是反的」）。
#:
#: 根因（实测，``devtools/`` 外部探针，两次都 0 退出）：机器人加载时由队友的
#: ``robots.specification.ARM_NEUTRAL`` 按**关节名**把肘拧到 +1.2 rad（h1_2 与 gr1_t2 的
#: 关节名一样，都是 ``*_elbow_pitch_joint``），而 gr1_t2 这个关节的**正方向是伸直方向**
#: （斜率 -0.999，见下一条常量），于是同一个 +1.2 在它身上把前臂甩到了**背后**：
#:
#: | 加载姿势（基座系） | 前臂方向 x | 肘相对肩-腕连线 x | 弯角 |
#: |---|---|---|---|
#: | h1_2 左 | +0.555 | -0.527 | 155.2 度 |
#: | g1 左 | +0.565 | -0.845 | 172.9 度 |
#: | gr1_t2 左 | **-0.791** | **+0.904** | 111.7 度 |
#:
#: 这一反不只是「看着反」：加载姿势就是 ``restPoses`` 的参考，每帧都在把肘往反侧拽。
#: 修法见 ``_level_elbow_pose``：正方向相反的肘对 0（= 伸直）取反，弯角不变、只换一侧；
#: 验收判据是「弯角差不超过本常量」（实测 gr1_t2 111.65 -> 111.20 度）。
ELBOW_LEVEL_MAX_ERROR_DEG = 5.0
#: 姿态统计里两两点积/距离的取样上限：长会话按步长抽稀，避免 O(n^2) 爆内存。
POSTURE_MAX_FRAMES = 600
#: ``solve(orientation_frame=...)`` 的两种口径。
ORIENTATION_FRAMES = ("absolute", "neutral")
#: 姿态收尾那一遍**谁去吸收朝向误差**（``PyBulletArmIK.orientation_scope``）：
#:
#: ``wrist`` 只让腕关节动，肩/肘钉在位置解上（默认，2026-11-16 现场修法）；
#: ``arm``   整条 7 自由度链一起解 —— 历史行为，A/B 用。
#:
#: 为什么（2026-11-16 现场）：掌面基修好之后腕的朝向第一次真的进了 IK，操作者一转手腕，
#: **大臂和小臂跟着抬/摆**，而同一份代码在 ``--arm-orientation off`` 下臂形很好。原因是
#: PyBullet 的 ``calculateInverseKinematics`` 对朝向只有「限位 + restPoses」两样软约束，
#: 7 个自由度一起分这个朝向误差，肩/肘分到的那部分在画面上就是「机械臂自己动了」——
#: 而真机转腕只用腕关节。把腕以前的关节钉住，朝向就只由 ``WRIST_KEYWORD`` 命中的那几个
#: 关节吸收（h1_2 是 wrist_roll/pitch/yaw）。数字见 ``devtools/probe_wrist_twist.py``。
ORIENTATION_SCOPES = ("wrist", "arm")
#: 求解后端（见 ``paper_arm_ik.py``）：``"pybullet"`` 历史路径，``"paper"`` 论文移植。
IK_SOLVERS = ("pybullet", "paper")
#: 腕关节「贴到限位」的判据（**占本关节行程的比例**，0 = 下限，1 = 上限）：``wrist_usage``
#: 用它标 ``at_limit``。区间取 ``[1 - WRIST_LIMIT_USAGE, WRIST_LIMIT_USAGE]`` 之外为贴限位。
#:
#: 为什么要这一列（2026-11-16，``orientation_scope="wrist"`` 之后）：朝向只由腕兑现，于是
#: 「手转不到我的角度」在画面上只剩两种解释 —— 腕关节顶到了 URDF 限位（物理上限），或者
#: 标定/增益/延迟（软件）。姿态残差 ``orientation_error_deg`` 本身分不开这两种，而这一列能：
#: 命中 ``at_limit`` 的关节就是卡住的那一维，没命中就说明腕还有行程、问题在别处。
#: 实测 h1_2 单次 45 度拧腕的取向残差可达 56.83 度（``devtools/probe_wrist_twist.py``）。
WRIST_LIMIT_USAGE = 0.98
#: 腕链关节每帧最多走多少度（0 = 关）：``PyBulletArmIK.max_wrist_joint_step_deg``。
#:
#: 为什么要它（2026-11-16 现场，三台一起量 ``--wrist-trace`` 的 9264 行）：朝向上限
#: ``arm_realtime.MAX_ORIENTATION_STEP_DEG`` 确实守住了 —— ``|Δori|`` 最大 29.98 度，一帧没超，
#: 但**单个关节**在同一帧能跳 193-238 度，因为腕顶到限位之后求解器换支路、或把残余朝向
#: 交给另一个轴。现场看到的「一直抽」是关节在跳，不是朝向在跳：
#:
#:     gr1_t2 左 ``wrist_roll`` 钉在 -35 度限位上的帧 64.0%、``pitch`` 42.4%，剩下的朝向由
#:             ``yaw``（±170 度，方向不对的那个轴）接走，单帧 ``|Δ|`` 最大 213 度 ——
#:             现场那句「它转的方向和我相反」就是这一行；
#:     h1_2   腕链第一个关节是 ``elbow_roll``（整个小臂 + 手一起转，力臂最大），单帧最大 202 度；
#:     g1     行程最大（``wrist_roll`` ±113 度），单帧最大 238 度。
#:
#: 限的是**腕链**（``self.wrist[side]``，与 ``orientation_scope="wrist"`` 放开的同一组）：肩/肘由
#: 位置任务自己管，这里不碰。口径与朝向上限一致 —— 每帧多少度，与帧率无关（2026-11-16 现场
#: 7.5 fps，20 度/帧 = 150 度/秒，比操作者拧腕快，但跳不动 200 度）。
MAX_WRIST_JOINT_STEP_DEG = 20.0
#: 同时给了腕与肘两个位置目标时，肘任务放在第几遍：
#:
#: ``first``  第一遍就是 IK2（腕 + 肘），第二遍按 ``ik_mode`` 用腕的位姿收尾；
#: ``last``   前两遍只做腕，最后再交一次 IK2 把两个位置目标一起收住。
#:
#: 为什么要这个开关（实测 2026-10-13，``devtools/probe_elbow_task.py``）：``first`` 时第二遍
#: 的「腕姿态」收尾会把 IK2 摆好的肘拉回去（肘误差 185-256 mm、腕残差 107 mm），而 ``last``
#: 结束时两个位置目标同时满足（数字见 docs/multi-robot-arm.md 第 8.10 节）。
ELBOW_PASS_ORDERS = ("first", "last")
#: 肘位置任务的「支路恢复」阈值（**度**，判断量 = 前臂方向误差 + 0.5*上臂方向误差）：
#: 当前解的这两个方向误差超过它，就从加载姿势再解一遍，谁好要谁（0 = 关）。见
#: ``PyBulletArmIK._recover_elbow_branch``。
#:
#: 为什么需要它（2026-10-13 现场反馈「GR1-T2 前臂弯曲方向和我相反」，本机 200 帧回放实测）：
#: PyBullet 的 IK 从**当前**关节角出发，代价里除了位置还有「离 restPoses 多远」；某一帧把肘
#: 送进反向支路（肘在肩-腕连线另一侧）后，那个解离当前姿势更近，于是**每一帧都从那里再解**、
#: 再也出不来 —— gr1_t2 左臂 91% 的帧肘方向误差 > 30 度、29% 的帧前臂与要求方向夹角 > 90 度
#: （最差那一帧要的肘方向 (-0.14, +0.91, -0.39)、走到的却是 (+0.88, +0.31, +0.37)：肘甩到了
#: 腕的前面）。同一份数据 h1_2 右臂只有 5 度误差，所以不是目标错，是这一支路出不去。
#:
#: 判据是**方向**而不是毫米：第一次实现用「肘毫米 + 0.25*腕毫米」评分支路，g1 左臂从
#: 56.98 度降到 16.21 度（腕残差 245.6 -> 96.9 mm），但 gr1_t2 反而更差（前臂误差 72.8 ->
#: 85.5 度、反向前臂帧占比 0.34 -> 0.49）—— 毫米能同时被「肘近 30 mm、腕近 30 mm」满足，
#: 而人看到的是**方向**。改成方向后两个判据同一条，现场反馈的那一项就是判据本身。
ELBOW_RECOVERY_DEG = 25.0

#: 恢复的**滞回**（度）：新支路必须比当前支路好这么多才换。
#: 2026-10-14 现场反馈「H1-2 和 GR1-T2 的整条手臂会抽」：1 度门槛下，两支几乎一样时每帧来回换
#: （200 帧回放：h1_2 左 123 个有效帧里恢复 19 次、g1 左上臂抖动 max 12.6 -> 26.8 度），
#: 肉眼就是整条手臂抽。8 度滞回让「同一支路」稳定下来。
ELBOW_RECOVERY_MARGIN_DEG = 8.0

#: 恢复**尝试过**之后的冷却帧数（成功或被拒都算）：刚换过支路，接下来这么多帧不再尝试。
#: 新支路自己会 warm start 保持住，反复尝试只是每帧多解一遍 IK（200 帧里 h1_2 左 87 次尝试）
#: 并把手臂在两条支路之间来回搬。0 = 关（每帧都可尝试，与 2026-10-13 版行为一致）。
ELBOW_RECOVERY_COOLDOWN_FRAMES = 12


def quaternion_multiply(left, right) -> tuple:
    """``left * right``，PyBullet 口径 ``(x, y, z, w)``：先转 ``right`` 再转 ``left``。

    用来把「相对中性」的姿态目标放回绝对姿态：``R(q_l * q_r) = R(q_l) @ R(q_r)``，
    等价于 PyBullet 的 ``multiplyTransforms([0,0,0], q_l, [0,0,0], q_r)[1]``（实测过）。
    """
    x1, y1, z1, w1 = (float(value) for value in left)
    x2, y2, z2, w2 = (float(value) for value in right)
    return (w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2)


def _unit_difference(end, start):
    """``unit(end - start)``，两点重合（退化）时返回 ``None`` 而不是抛异常。"""
    vector = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    return None if norm < 1e-9 else vector / norm


def _direction_angle_deg(left, right) -> float:
    """两个单位向量的夹角（度）。"""
    dot = float(np.clip(np.dot(np.asarray(left, dtype=np.float64),
                               np.asarray(right, dtype=np.float64)), -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


def _percentile_stats(values) -> dict:
    """``{"median": .., "p90": ..}``；空输入给 ``None``（报告里必须能看出「没量到」）。"""
    if not values:
        return {"median": None, "p90": None}
    array = np.asarray(values, dtype=np.float64)
    return {"median": round(float(np.median(array)), 2),
            "p90": round(float(np.percentile(array, 90)), 2)}


def _spike_stats(values) -> dict:
    """``{"median": .., "p90": .., "max": ..}`` —— 抖动是**尾部事件**。

    2026-10-14 现场反馈「H1-2 和 GR1-T2 整条手臂会抽」：中位数看不出抽，必须把最大那一帧
    留在报告里（``upper_jerk_deg.max`` / ``forearm_jerk_deg.max``），否则只能靠肉眼争。
    """
    if not values:
        return {"median": None, "p90": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {"median": round(float(np.median(array)), 2),
            "p90": round(float(np.percentile(array, 90)), 2),
            "max": round(float(array.max()), 2)}


def movable_joints(p, body, cid):
    """``(indices, infos)`` of every non-fixed joint, in PyBullet order."""
    indices, infos = [], []
    for index in range(p.getNumJoints(body, physicsClientId=cid)):
        info = p.getJointInfo(body, index, physicsClientId=cid)
        if info[2] == p.JOINT_FIXED:
            continue
        indices.append(index)
        infos.append(info)
    return indices, infos


def joint_name(info) -> str:
    """Joint name of a ``getJointInfo`` record (bytes on older PyBullet builds)."""
    name = info[1]
    return name.decode() if isinstance(name, bytes) else str(name)


def link_name(info) -> str:
    """Child link name of a ``getJointInfo`` record."""
    name = info[12]
    return name.decode() if isinstance(name, bytes) else str(name)


def end_effector_index(p, body, side: str, cid, keywords=("wrist", "hand")):
    """``(index, link_name)`` of that side's hand mount (wrist/hand link).

    Naming differs per robot (measured 2026-10-10):
        h1_2   right_wrist_yaw_link      (arms end at the wrist)
        g1     right_wrist_yaw_link      (hand links exist but come later)
        gr1_t2 right_hand_pitch_link     (no wrist links at all)
    So: the last ``{side}_*keyword*`` link, keyword by keyword in the order the
    profile gives (most specific first).
    """
    for keyword in keywords:
        candidates = []
        for index in range(p.getNumJoints(body, physicsClientId=cid)):
            info = p.getJointInfo(body, index, physicsClientId=cid)
            name = link_name(info).lower()
            if name.startswith(side + "_") and keyword in name:
                candidates.append((index, link_name(info)))
        if candidates:
            return max(candidates)
    raise RuntimeError(
        f"no {side} link matching {list(keywords)} found on robot body {body}")




class PyBulletArmIK:
    """IK adapter for one loaded robot body: the arm follows, everything else is held.

    The body belongs to somebody else's client (``ThreeRobotHandScene``), so this
    class never loads URDFs, never sets gravity and never disconnects: it reads the
    base pose, solves IK and writes POSITION_CONTROL on that side's arm joints only.
    All other joints stay under the scene's own hold motors.

    The one thing it does touch is the arm itself: ``solve`` snaps that arm onto its
    first (position-only) solution with ``resetJointState`` so the second pass starts
    warm -- a single cold pass stalls 3-10x further from the target (see ``solve``).
    """

    def __init__(self, body, cid, robot_type=None, sides=SIDES, profile=None,
                 ik_mode=None, arm_force=ARM_FORCE, ik_iterations=IK_ITERATIONS,
                 residual_threshold=IK_RESIDUAL_THRESHOLD,
                 rest_poses: str = "current",
                 elbow_recovery_deg: float = ELBOW_RECOVERY_DEG,
                 elbow_recovery_margin_deg: float = ELBOW_RECOVERY_MARGIN_DEG,
                 elbow_recovery_cooldown: int = ELBOW_RECOVERY_COOLDOWN_FRAMES,
                 lock_others: bool = False,
                 orientation_scope: str = "wrist",
                 max_wrist_joint_step_deg: float = 0.0,
                 # 构造函数默认仍是历史路径：脚本任务（SimulationEnv 里那 30 个）与全部测试
                 # 走的就是它，改默认会让整条流水线跟着变。**实时遥操作**已经在 CLI 层把默认
                 # 切到 "paper"（``realtime_teleop.py --arm-ik-solver``），见 paper_arm_ik.py 文件头。
                 ik_solver: str = "pybullet"):
        import pybullet as p

        if profile is None:
            if robot_type is None:
                raise ValueError("pass robot_type or profile")
            profile = profile_for(robot_type)
        if ik_mode is not None:
            profile = replace(profile, ik_mode=ik_mode)
        if rest_poses not in ("current", "zero", "live"):
            raise ValueError(
                f"rest_poses must be 'current', 'zero' or 'live', got {rest_poses!r}")
        self.p = p
        self.body = body
        self.cid = int(cid)
        self.profile = profile
        self.robot_type = profile.robot_type
        self.ik_mode = profile.ik_mode
        self.rest_poses = rest_poses
        self.sides = tuple(sides)
        for side in self.sides:
            if side not in SIDES:
                raise ValueError(f"side must be one of {SIDES}, got {side!r}")
        self.arm_force = float(arm_force)
        self.ik_iterations = int(ik_iterations)
        self.residual_threshold = float(residual_threshold)
        #: 求解时是否把「非本侧手臂」的关节全部锁在当前角度（见 ``_locked_arguments``）：
        #: False = 交给 PyBullet 对整机求解（历史行为）。
        self.ik_lock_others = bool(lock_others)
        #: 姿态那一遍谁去吸收朝向误差：``"wrist"``（默认）或 ``"arm"``（历史行为）。
        #: 见 ``ORIENTATION_SCOPES`` 与 ``_orientation_arguments``。
        if orientation_scope not in ORIENTATION_SCOPES:
            raise ValueError(
                f"orientation_scope must be one of {ORIENTATION_SCOPES}, "
                f"got {orientation_scope!r}")
        self.orientation_scope = str(orientation_scope)
        #: 腕链关节每帧的步长上限（**度**，0 = 关）。见 ``MAX_WRIST_JOINT_STEP_DEG`` 与
        #: ``_limit_wrist_step``：限的是「解」和「写回去的关节状态」两处，只动腕链。
        self.max_wrist_joint_step_deg = max(0.0, float(max_wrist_joint_step_deg))
        #: 求解后端：``"pybullet"``（``calculateInverseKinematics``，历史路径）或
        #: ``"paper"``（``paper_arm_ik.PaperArmIK``，移植自 TeleOpBench
        #: ``camera_ik_h1_2_media.py``：位置 50 : 姿态 1 + 帧间平滑项 + 热启动 +
        #: 输出加权滑动平均）。见 ``IK_SOLVERS`` 与 ``paper_arm_ik`` 文件头。
        if ik_solver not in IK_SOLVERS:
            raise ValueError(
                f"ik_solver must be one of {IK_SOLVERS}, got {ik_solver!r}")
        self.ik_solver = str(ik_solver)
        #: 每侧最后一次**放行**的腕链角度（链式基准，与 ``arm_realtime._last_orientation``
        #: 同一套写法：拿上一帧放行值当起点，误差不累积）。
        self.last_commanded = {}
        #: 被步长上限削过的关节次数（报告用：这一场有多少帧没一步到位）。
        self.wrist_step_clamped = 0

        # Every non-fixed joint in PyBullet order: the IK solution has one entry per
        # movable joint, so the mapping has to stay name-based (index 0 is a hip).
        self.indices, self.infos = movable_joints(p, body, self.cid)
        self.index_of = {joint_name(info): index
                         for index, info in zip(self.indices, self.infos)}
        self.name_of = {index: joint_name(info)
                        for index, info in zip(self.indices, self.infos)}

        self.arm = {}
        for side in self.sides:
            names = resolve_joint_names(profile, body, self.cid, side)
            missing = [name for name in names if name not in self.index_of]
            if missing:
                raise RuntimeError(
                    f"{self.robot_type}: {side} arm joints are not on the loaded "
                    f"body: {missing}")
            if len(names) != profile.expected_arm_dof:
                raise RuntimeError(
                    f"{self.robot_type}: {side} arm resolved to {len(names)} joints, "
                    f"expected {profile.expected_arm_dof}: {list(names)}")
            self.arm[side] = [(self.index_of[name], name) for name in names]
        self.arm_ids = {side: [index for index, _name in entries]
                        for side, entries in self.arm.items()}
        self.driven = {index for indices in self.arm_ids.values() for index in indices}
        self.ee = {side: end_effector_index(p, body, side, self.cid,
                                            profile.ee_keywords)
                   for side in self.sides}
        #: 「上臂起点（肩）」与「肘」的连杆引用。PyBullet 里子连杆的索引就是关节索引
        #: （实测 2026-10-12：h1_2 的 left_shoulder_pitch_joint 到 left_elbow_pitch_joint
        #: 量出 331 mm，正是整条上臂），所以直接拿关节索引当连杆索引用。
        self.shoulder_link = {side: self._limb_link(side, SHOULDER_KEYWORD)
                              for side in self.sides}
        self.elbow_link = {side: self._limb_link(side, ELBOW_KEYWORD)
                           for side in self.sides}
        #: 「上臂的肩端」= 肘关节的**父连杆原点**（= 肘的父关节转轴）：与肘连杆刚性相连的唯一
        #: 肩端参考点。2026-10-14 实测（devtools/probe_arm_segment_rigidity.py）：把每个臂关节
        #: 单独拧开 ±60/±100 度，|肘 - 这个点| = h1_2 左 185.1 mm / gr1_t2 左 178.7 mm /
        #: g1 左 82.0 mm，最大偏差 **0.00 mm**；而 ``shoulder_link``（名字里第一个含 shoulder
        #: 的关节的连杆 = 上臂 pitch 那一段）会随 shoulder_roll 摆动 48.5-101.7 mm（gr1_t2 左
        #: +101.6 mm = 上臂长的 40%）。方向配方的「肩 + 上臂长*方向」必须用这个刚体点，否则两个
        #: 位置目标在非中性姿势下**几何上同时不可达**，7 自由度链只能折中 —— 现场
        #: 「GR1-T2 前臂还是反」（肘目标残差中位 222 mm、腕 98 mm）的根因。
        self.upper_link = {side: self._rigid_upper_link(side) for side in self.sides}
        #: ``record_posture()`` 每帧采样的姿势（每侧一串 dict），赛后统计肩/肘动没动。
        self.posture = {side: [] for side in self.sides}

        #: 「肘跟手」用的肘关节：``{side: (关节名, d(肩-肘-腕夹角)/d(关节角))}``。
        #: 关节名来自 ``elbow_link``（名字里含 elbow 的那个关节；PyBullet 里子连杆索引就是关节
        #: 索引），斜率由 FK 实测（``_measure_elbow_posture``）。消费方是
        #: ``posture_from_bend`` -> ``solve(posture=...)``，即论文 ``PostureTask`` 等价物。
        self.elbow_posture = {side: self._measure_elbow_posture(side)
                              for side in self.sides}
        #: 加载姿势被弯到**反面**的肘（现在只有 gr1_t2）：``{side: 读数 or None}``，见
        #: ``_level_elbow_pose``。必须在 ``self.limits`` / ``self.hold`` /
        #: ``self.neutral_orientation`` **之前**做 —— 那三项都要按摆正之后的姿势取样，
        #: 而 ``restPoses`` 的参考正是 ``self.limits["rest"]``。
        self.elbow_pose_fix = {side: self._level_elbow_pose(side)
                               for side in self.sides}
        for side, fix in self.elbow_pose_fix.items():
            if fix is not None and fix["applied"]:
                # 摆正之后加载夹角变了零点几度：斜率与基准重新量一遍，别用旧读数。
                self.elbow_posture[side] = self._measure_elbow_posture(side)

        #: ``orientation_scope="wrist"`` 那一遍放开的关节：**只转手、不摆前臂/大臂**的那些
        #: （由 FK 实测，见 ``_distal_joints``）。h1_2 = elbow_roll + wrist_pitch + wrist_yaw；
        #: 空表 = 这台机器人的臂结构测不出来，那时 orientation_scope 退回历史行为。
        self.wrist = {side: self._distal_joints(side) for side in self.sides}

        self.limits = self._joint_limits()
        #: Angle of every movable joint when this adapter was built (drift reference).
        self.hold = {index: float(p.getJointState(body, index,
                                                  physicsClientId=self.cid)[0])
                     for index in self.indices}
        #: Wrist orientation at build time; the default pose target keeps it.
        self.neutral_orientation = {side: self._orientation(side) for side in self.sides}
        #: Native hand-base frame and geometric palm axes, measured at load time.
        #: ``hand_frame_local`` columns are finger direction / palm side / **back of
        #: the hand** in the hand-base frame, i.e. the same convention the bridge's
        #: 180-degree-rolled operator frame uses.  g1's raw finger/thumb measurement is
        #: permuted once by ``G1_PALM_FRAME`` (its thumb points out of the palm face, so
        #: the raw cross product lands on the finger-spread axis instead of the palm
        #: axis).  ``hand_mount`` is the fixed EE -> hand-base rotation.  Because the
        #: permutation is applied to the measurement itself,
        #: ``hand_geometry_base`` and ``hand_target_orientation`` are exact inverses and
        #: the operator frame can be used as-is, exactly like h1_2 / gr1_t2 -- no neutral
        #: pair, no fixed offset to absorb.
        self.hand_base = {}
        self.hand_frame_local = {}
        self.hand_mount = {}
        for side in self.sides:
            index, name = find_hand_base_link(
                self.body, self.robot_type, side, self.cid)
            self.hand_base[side] = (index, name)
            if index is None:
                self.hand_frame_local[side] = None
                self.hand_mount[side] = None
                continue
            state = p.getLinkState(self.body, index, computeForwardKinematics=True,
                                   physicsClientId=self.cid)
            hand_rotation = np.asarray(
                p.getMatrixFromQuaternion(state[5]), dtype=np.float64).reshape(3, 3)
            ee_rotation = np.asarray(
                p.getMatrixFromQuaternion(self.neutral_orientation[side]),
                dtype=np.float64).reshape(3, 3)
            links = robot_hand_link_indices(self.body, side, self.cid)
            self.hand_frame_local[side] = self._measure_reference_hand_frame(
                side, state[4], state[5], links)
            self.hand_mount[side] = ee_rotation.T @ hand_rotation
        #: Position of each movable joint inside a PyBullet IK solution vector.
        self.position_of = {index: position
                            for position, index in enumerate(self.indices)}
        self.last_target_world = {}
        self.last_solve = {}
        self.last_orientation = {}
        self.last_hand_frame_base = {}
        self.last_posture = {}
        #: 这一帧交给「肘位置任务」的世界坐标点（``None`` = 没给，走单目标那条路）。
        self.last_elbow_world = {}
        #: 肘支路恢复（``_recover_elbow_branch``）：阈值（度，0 = 关）与每侧救回来的次数。
        self.elbow_recovery_deg = max(0.0, float(elbow_recovery_deg))
        #: 恢复的滞回（度）与冷却帧数：见模块顶那两个常量的现场原因（2026-10-14「整条手臂抽」）。
        self.elbow_recovery_margin_deg = max(0.0, float(elbow_recovery_margin_deg))
        self.elbow_recovery_cooldown = max(0, int(elbow_recovery_cooldown))
        self.elbow_recovery_wait = {}
        self.elbow_recoveries = {}
        #: 每侧「算出更差 / 手跑掉」被拒的次数（报告用：说明这条路试了多少次、成了几次）。
        self.branch_rejections = {}
        #: 每侧最后一次恢复的前后数字（报告用；没恢复过就没有这个键）。
        self.last_branch_recovery = {}
        #: 这一帧**解**（不含物理）离两个目标点差多少：``_branch_cost`` 在把手臂 teleport 到解上
        #: 之后量的那个数，用来把「求解器没兑现」和「物理追不上」分开（见 ``posture_summary``
        #: 的 ``solution_elbow_mm`` / ``elbow_task_mm`` 这对数）。
        self.last_solution_cost = {}


    # ------------------------------------------------------------------ #
    def _joint_limits(self) -> dict:
        """IK bounds (lower / upper / range / rest) for every movable joint.

        A joint whose URDF limits are missing or reversed (PyBullet reports 0 / -1
        for continuous joints) gets a full turn instead -- same widening the
        validated probe uses.  ``rest_poses="current"`` starts the redundant 7 DoF
        chain from where it already is, which keeps the solution continuous from
        frame to frame; ``"zero"`` reproduces the probe's original rest poses;
        ``"live"`` re-reads the angles on every ``solve`` instead of using this list
        (``_live_rest_poses``) -- this list stays the fallback the other two use.
        """
        p = self.p
        lower, upper, ranges, rest = [], [], [], []
        for index, info in zip(self.indices, self.infos):
            low, high = float(info[8]), float(info[9])
            if not (low == low and high == high) or high <= low:
                low, high = -2.0 * pi, 2.0 * pi
            lower.append(low)
            upper.append(high)
            ranges.append(max(high - low, 1e-6))
            if self.rest_poses == "current":
                rest.append(float(p.getJointState(self.body, index,
                                                  physicsClientId=self.cid)[0]))
            else:
                rest.append(0.0)
        return {"lower": lower, "upper": upper, "range": ranges, "rest": rest}

    def _orientation(self, side: str) -> tuple:
        state = self.p.getLinkState(self.body, self.ee[side][0],
                                    computeForwardKinematics=True,
                                    physicsClientId=self.cid)
        return tuple(float(value) for value in state[5])

    def base_rotation(self) -> np.ndarray:
        """World axes of this robot's base, columns = base x/y/z."""
        _position, orientation = self.p.getBasePositionAndOrientation(
            self.body, physicsClientId=self.cid)
        return np.asarray(
            self.p.getMatrixFromQuaternion(orientation),
            dtype=np.float64).reshape(3, 3)

    def _measure_reference_hand_frame(self, side: str, base_position,
                                      base_orientation, link_indices):
        """Measure palm axes in the canonical open pose, then restore joints.

        ``measure_hand_frame`` derives axes from current finger-link positions.
        Task-scene settling happens before this adapter is built and can leave
        different finger flexion per task, which changes the measured palm
        mount even though the robot and mapping code are identical.  Measure
        the target hand at its canonical ``q_reference`` instead.
        """
        spec = load_hand_spec(self.robot_type, side)
        reference = spec.expand(spec.q_reference)
        saved = {}
        for name, value in reference.items():
            index = self.index_of.get(name)
            if index is None:
                continue
            state = self.p.getJointState(
                self.body, index, physicsClientId=self.cid)
            saved[index] = (float(state[0]), float(state[1]))
            self.p.resetJointState(
                self.body, index, float(value), physicsClientId=self.cid)
        try:
            frame = measure_hand_frame(
                self.body, base_position, base_orientation, self.cid,
                link_indices=link_indices)
            if self.robot_type == "g1" and frame is not None:
                frame = frame @ g1_palm_frame(side)
            return frame
        finally:
            for index, (position, velocity) in saved.items():
                self.p.resetJointState(
                    self.body, index, position, velocity,
                    physicsClientId=self.cid)

    def hand_geometry_base(self, side: str):
        """Current native-hand geometric frame, expressed in the robot base frame."""
        index, _name = self.hand_base.get(side, (None, None))
        local = self.hand_frame_local.get(side)
        if index is None or local is None:
            return None
        state = self.p.getLinkState(self.body, index, computeForwardKinematics=True,
                                    physicsClientId=self.cid)
        hand_rotation = np.asarray(
            self.p.getMatrixFromQuaternion(state[5]), dtype=np.float64).reshape(3, 3)
        return self.base_rotation().T @ hand_rotation @ local

    def hand_frame_error_deg(self, side: str) -> float:
        """Worst angular error between the desired and measured visible hand axes."""
        desired = self.last_hand_frame_base.get(side)
        actual = self.hand_geometry_base(side)
        if desired is None or actual is None:
            return 0.0
        worst = 0.0
        for axis in range(3):
            dot = float(np.clip(desired[:, axis] @ actual[:, axis], -1.0, 1.0))
            worst = max(worst, degrees(acos(dot)))
        return float(worst)

    def hand_target_orientation(self, side: str, frame_base, source: str = "base"):
        """EE-link quaternion that puts the native hand on a desired geometric frame.

        ``frame_base`` uses the same columns as MediaPipe's palm frame:
        ``x`` = finger/forearm direction, ``y`` = palm side (thumb side), ``z`` = palm
        normal.  This is in one robot's base frame. The fixed wrist -> hand-base mount
        and the native hand's own finger-axis convention are removed here, so the IK no
        longer leaves the visible palm at the robot's load-time 90-degree mounting
        offset, and the frame goes in as-is on every robot (see ``G1_PALM_FRAME`` for
        the one permutation that is applied to the *measurement*).
        """
        if source != "base":
            raise ValueError("hand_target_orientation currently accepts source='base'")
        if frame_base is None:
            return None
        if side not in self.sides:
            raise ValueError(f"{side!r} is not a driven side ({list(self.sides)})")
        local = self.hand_frame_local.get(side)
        mount = self.hand_mount.get(side)
        if local is None or mount is None:
            return None
        frame_base = np.asarray(frame_base, dtype=np.float64)
        if frame_base.shape != (3, 3):
            raise ValueError(f"frame_base must be 3x3, got {frame_base.shape}")
        geometry_world = self.base_rotation() @ frame_base
        hand_base_world = geometry_world @ local.T
        ee_world = hand_base_world @ mount.T
        return tuple(float(value) for value in
                     rotation_matrix_to_quaternion(ee_world))

    def hand_frame_at_ee(self, side: str, ee_orientation):
        """Inverse of ``hand_target_orientation``: the palm a given EE pose shows.

        Pure kinematics (no IK, no physics), so ``hand_frame_at_ee(side,
        hand_target_orientation(side, frame)) == frame`` is exactly the contract the
        camera bridge relies on: the operator frame goes in, the same visible palm
        comes out.  A robot whose ``hand_frame_local`` uses a different axis
        convention than the operator frame fails it by that permutation (measured
        2026-12-05 on g1, 90 degrees about the finger axis).
        """
        if side not in self.sides:
            raise ValueError(f"{side!r} is not a driven side ({list(self.sides)})")
        local = self.hand_frame_local.get(side)
        mount = self.hand_mount.get(side)
        if local is None or mount is None or ee_orientation is None:
            return None
        ee_rotation = np.asarray(
            self.p.getMatrixFromQuaternion(tuple(float(v) for v in ee_orientation)),
            dtype=np.float64).reshape(3, 3)
        return self.base_rotation().T @ ee_rotation @ mount @ local

    def _limb_link(self, side: str, keyword: str) -> int:
        """这一侧手臂里名字含 ``keyword`` 的第一个关节索引（= 它的子连杆索引）。

        名字对不上就直接报错：三台（h1_2 / g1 / gr1_t2）的肩与肘关节名都含这两个词，
        所以对不上说明 URDF 换了名字，姿态度量不该悄悄退化成「量别的东西」。
        """
        for index, name in self.arm[side]:
            if keyword in name.lower():
                return int(index)
        raise RuntimeError(
            f"{self.robot_type}/{side}: no arm joint matching {keyword!r} in "
            f"{[name for _index, name in self.arm[side]]}")

    def link_position(self, link_index: int) -> tuple:
        """World position of a link (``link_index`` = the joint that owns it)."""
        state = self.p.getLinkState(self.body, int(link_index),
                                    computeForwardKinematics=True,
                                    physicsClientId=self.cid)
        return tuple(float(value) for value in state[4])

    def _rigid_upper_link(self, side: str) -> int:
        """肘关节的**父连杆**索引 = 上臂的肩端（``link_position`` 直接可用）。

        为什么不用 ``shoulder_link``（名字匹配）：那个是「名字里第一个含 shoulder 的关节」，
        对三台机器人都是上臂 pitch 那一节，它的原点到肘的距离**随 shoulder_roll 变**（实测
        -61.9 / +101.6 / -48.5 mm），不是一根刚体骨头；拿它当方向配方的锚点，肘目标与腕目标
        在非中性姿势下同时不可达。父连杆原点则是肘的父关节转轴，随姿势不变（偏差 0.00 mm）。
        父连杆索引取不到（理论上不会）时退回「名字里**最后**一个含 shoulder 的关节」。
        """
        elbow = int(self.elbow_link[side])
        try:
            parent = int(self.p.getJointInfo(self.body, elbow,
                                             physicsClientId=self.cid)[16])
        except Exception:                                    # noqa: BLE001 - 兜底
            parent = 0
        if parent > 0:
            return parent
        candidates = [index for index, name in self.arm[side]
                      if SHOULDER_KEYWORD in name.lower()]
        return int(candidates[-1]) if candidates else elbow

    def arm_points(self, side: str) -> dict:
        """World ``{shoulder, upper, elbow, wrist}`` of this arm, straight from FK.

        ``shoulder`` = 名字匹配到的第一个肩关节连杆（历史口径，报告与既有测试在用）；
        ``upper`` = 上臂的**肩端**（肘关节父连杆原点，与肘刚性相连，见 ``upper_link``），
        方向配方与方向度量都应当用它。Used by the posture metrics ("did the shoulder and
        elbow take part?"), and by the driver to measure the left/right forearm gap.
        """
        return {"shoulder": self.link_position(self.shoulder_link[side]),
                "upper": self.link_position(self.upper_link[side]),
                "elbow": self.link_position(self.elbow_link[side]),
                "wrist": self.link_position(self.ee[side][0])}

    def _bend_deg(self, side: str) -> float:
        """这一侧手臂在肘处的夹角（度）：**与 ``arm_realtime.elbow_bend_degrees`` 同一个口径**
        （180 = 完全伸直，0 = 完全折起）。

        为什么要跟它一个口径：``posture_from_bend`` 把操作者的肘弯变化量直接交给肘关节，
        两个数必须能用同一把尺量，否则「你弯了 20 度」会被当成另一个东西。
        """
        points = self.arm_points(side)
        upper = (np.asarray(points["elbow"], dtype=np.float64)
                 - np.asarray(points["upper"], dtype=np.float64))
        lower = (np.asarray(points["elbow"], dtype=np.float64)
                 - np.asarray(points["wrist"], dtype=np.float64))
        norms = (float(np.linalg.norm(upper)), float(np.linalg.norm(lower)))
        if not all(np.isfinite(norms)) or min(norms) <= 0.0:
            return float("nan")
        cosine = float(np.dot(upper, lower)) / (norms[0] * norms[1])
        return float(degrees(acos(max(-1.0, min(1.0, cosine)))))

    def _measure_elbow_posture(self, side: str) -> tuple:
        """``(肘关节名, 斜率)``：斜率 = d(肩-肘-腕夹角)/d(该关节角)。

        为什么量而不是写死：三台机器人的肘关节正方向约定不一样（实测 2026-10-14：g1
        ``left_elbow_joint`` +0.99、gr1_t2 ``left_elbow_pitch_joint`` **-1.00**、h1_2
        ``left_elbow_pitch_joint`` 贴着伸直那一侧只有 0.6），写一张表就会在某一台上把
        「肘跟你一样弯」做成「反着弯」——现场 2026-10-13「前臂弯曲方向相反」正是这种长相。

        为什么两侧都拧一次、取较长的那段弦：夹角用的是 ``acos``（180 = 伸直），离伸直不到
        一个探针角时角度会**折返**（实测 g1：关节 0 -> +7 度夹角 173 -> 178，再往后就掉回
        166）。贴着折返点量出来的弦（h1_2 +5 度只有 0.6）既不代表折叠方向、也不代表伸直
        方向，所以两侧各拧 ``ELBOW_POSTURE_PROBE_DEG``，取 |d夹角| 大的那一段当斜率。

        量不到（没有含 elbow 的关节 / 关节是固定件 / |斜率| 小于 ``ELBOW_POSTURE_MIN_SLOPE``）
        时返回 ``(None, 0.0, None)``：``posture_from_bend`` 于是给不出参考，这一侧如实退回
        历史行为，而不是猜一个符号。探针只在加载时各侧做一次，做完原样恢复。
        """
        entries = dict(self.arm[side])
        try:
            index = int(self.elbow_link[side])
        except (KeyError, TypeError):
            return (None, 0.0, None)
        name = entries.get(index)
        if name is None:
            return (None, 0.0, None)
        info = self.p.getJointInfo(self.body, index, physicsClientId=self.cid)
        if int(info[2]) == int(self.p.JOINT_FIXED):
            return (None, 0.0, None)
        base = float(self.p.getJointState(self.body, index,
                                          physicsClientId=self.cid)[0])
        before = self._bend_deg(side)
        chord = 0.0
        for direction in (1.0, -1.0):
            self.p.resetJointState(
                self.body, index,
                base + direction * radians(ELBOW_POSTURE_PROBE_DEG),
                physicsClientId=self.cid)
            after = self._bend_deg(side)
            if np.isfinite(before) and np.isfinite(after):
                candidate = direction * (float(after) - float(before)) / \
                    float(ELBOW_POSTURE_PROBE_DEG)
                if abs(candidate) > abs(chord):
                    chord = candidate
        # 原样恢复：这一步发生在加载之后、任何一帧之前，位置控制的电机目标还没被写过，
        # 所以恢复角度就等于恢复原状（``solve`` 里的 ``_teleport`` 也是这么切姿势的）。
        self.p.resetJointState(self.body, index, base, physicsClientId=self.cid)
        if not np.isfinite(before):
            return (str(name), 0.0, None)
        if abs(chord) < ELBOW_POSTURE_MIN_SLOPE:
            return (str(name), 0.0, float(before))
        return (str(name), chord, float(before))

    def _forearm_unit_base(self, side: str):
        """前臂方向（肘 -> 腕）在**基座系**里的单位向量；量不到返回 ``None``。

        为什么要基座系：三台的摆位在 ``three_robot_scene`` 里是「各自朝 +x 并排」，基座系
        的 x 才是「朝前」这个可比的量（世界系里三台的 x 被 ``LAYOUT_X`` 平移、gr1_t2 的加载
        姿态还带一点旋转，见 ``to_world`` 的说明）。
        """
        points = self.arm_points(side)
        vector = (np.asarray(points["wrist"], dtype=np.float64)
                  - np.asarray(points["elbow"], dtype=np.float64))
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 0.0:
            return None
        _base, orientation = self.p.getBasePositionAndOrientation(
            self.body, physicsClientId=self.cid)
        table = self.p.getMatrixFromQuaternion(orientation)
        rotation = np.asarray(table, dtype=np.float64).reshape(3, 3)
        return rotation.T @ (vector / norm)

    def _level_elbow_pose(self, side: str):
        """把「正方向与另两台相反」的肘摆回同一侧（幂等）；返回读数 dict 或 ``None``。

        为什么要这一步（2026-11-09 现场「GR1-T2 的肘关节角度是反的」）：加载姿势由队友的
        ``ARM_NEUTRAL`` 按**关节名**给 +1.2 rad，而 gr1_t2 的 ``*_elbow_pitch_joint`` 正方向
        是伸直方向（斜率 -0.999）—— 于是同一个数在它身上把前臂甩到了背后（基座系 x=-0.79，
        h1_2/g1 是 +0.56/+0.57），肘也鼓到肩-腕连线**前面**。加载姿势又是 ``restPoses`` 的
        参考，所以这一反每帧都在把肘往反侧拽，不只是看着不对。

        做法：``angle -> -angle``。这些 URDF 的肘在 0 处伸直，所以「取反」= 同一个弯角、另一
        侧；验收判据是弯角几乎不变（``ELBOW_LEVEL_MAX_ERROR_DEG``）。**幂等**：前臂 x 变正之
        后第二次构造 adapter 不会再动它（``slope > 0`` 的机器人本来一个数都不碰）。
        """
        name, slope, bend = self.elbow_posture.get(side) or (None, 0.0, None)
        if not name or not slope or bend is None or float(slope) >= 0.0:
            return None
        fore = self._forearm_unit_base(side)
        if fore is None or float(fore[0]) >= 0.0:
            return None                     # 前臂本来就朝前：这一台没有被弯到反面
        index = int(self.index_of[str(name)])
        info = self.p.getJointInfo(self.body, index, physicsClientId=self.cid)
        low, high = float(info[8]), float(info[9])
        before = float(self.p.getJointState(self.body, index,
                                           physicsClientId=self.cid)[0])
        target = -before
        record = {"joint": str(name), "applied": False,
                  "bend_slope": round(float(slope), 3),
                  "before_rad": round(before, 6), "after_rad": round(target, 6),
                  "before_bend_deg": round(float(bend), 2), "after_bend_deg": None,
                  "forearm_x_base_before": round(float(fore[0]), 3),
                  "forearm_x_base_after": None, "note": None}
        if not (low == low and high == high) or high <= low:
            record["note"] = "no usable joint limits; pose left as loaded"
            return record
        if not (low - 1e-9 <= target <= high + 1e-9):
            record["note"] = (f"mirrored angle {target:+.4f} rad is outside the joint "
                              f"limits ({low:+.3f}, {high:+.3f}); pose left as loaded")
            return record
        self.p.resetJointState(self.body, index, target, physicsClientId=self.cid)
        after_bend = float(self._bend_deg(side))
        after_fore = self._forearm_unit_base(side)
        record["after_bend_deg"] = None if not np.isfinite(after_bend) else round(after_bend, 2)
        if after_fore is not None:
            record["forearm_x_base_after"] = round(float(after_fore[0]), 3)
        if (not np.isfinite(after_bend)
                or abs(after_bend - float(bend)) > ELBOW_LEVEL_MAX_ERROR_DEG):
            # 取反之后弯角变了：说明这一台的 0 位不是伸直位，不敢乱动，原样放回。
            self.p.resetJointState(self.body, index, before, physicsClientId=self.cid)
            record["note"] = ("mirroring would change the bend by more than "
                              f"{ELBOW_LEVEL_MAX_ERROR_DEG:.1f} deg; pose left as loaded")
            return record
        record["applied"] = True
        record["note"] = ("this elbow joint's positive direction is the extension "
                          "direction, so the shared neutral pose bent the forearm "
                          "backwards; angle negated (same bend, other side)")
        return record

    def record_posture(self, side: str) -> dict:
        """Sample this arm once: every arm joint angle plus the three FK points.

        Sampled *before* the next command is written, so what it reads is the pose the
        previous frame settled into -- the same instant the residual is measured at.

        The command that produced this pose is stored with it (``command_elbow`` /
        ``command_wrist``, both in this robot's **base** frame).  A pose alone cannot
        say whether the arm went the way it was asked to: 2026-10-13 现场反馈
        「GR1-T2 前臂弯曲方向和我相反」要的就是「要的方向 vs 走到的方向」这一对比，
        见 ``posture_summary`` 的 ``forearm_dir_error_deg`` / ``forearm_dir_dot``。

        两个命令点**各自**记，不共用条件：``command_wrist`` 从第一次 ``solve`` 起每帧都在，
        ``command_elbow`` 只在 ``--arm-elbow-task`` 打开、且这台量到肘锚点时才在。
        """
        entry = {name: float(self.p.getJointState(self.body, index,
                                                 physicsClientId=self.cid)[0])
                 for index, name in self.arm[side]}
        entry.update(self.arm_points(side))
        # 两个命令点各自记：``command_wrist`` 从第一次 ``solve`` 起每帧都有；
        # ``command_elbow`` 只在 ``--arm-elbow-task`` 打开、且这台量到肘锚点时才存在。
        # 2026-10-14 之前两者共用一个 ``and`` 条件 —— 默认（肘任务关）于是**一个都没记**，
        # ``posture_summary`` 的整个「要的方向 vs 走到的方向」家族静默变成 None，
        # ``--arm-frame-dump`` 的 ``cmd_wrist`` 也全是 NaN：A/B 里看着像「这臂没收到命令」。
        wrist_world = self.last_target_world.get(side)
        if wrist_world is not None:
            entry["command_wrist"] = list(self.to_base(wrist_world))
        elbow_world = self.last_elbow_world.get(side)
        if elbow_world is not None:
            entry["command_elbow"] = list(self.to_base(elbow_world))
        solution_cost = self.last_solution_cost.get(side)
        if solution_cost is not None:
            # 同一帧「解」离目标多远：与下面 posture_summary 里从姿势量到的残差成对使用。
            entry["solution_cost"] = dict(solution_cost)
        self.posture[side].append(entry)
        return entry

    def clear_posture(self) -> None:
        """Drop the recorded posture samples (fresh A/B run)."""
        self.posture = {side: [] for side in self.sides}

    def posture_summary(self, side: str) -> dict:
        """What this arm did over the whole session: shoulder, upper arm, elbow.

        The paper does not constrain the elbow (it says the neutral regulariser plus the
        joint limits let it fall out); the symptom we are chasing is the opposite -- a
        shoulder that does not move and a forearm that folds onto the midline -- so the
        numbers here are chosen to expose exactly that, all of them needing *only* the
        robot (they work on a ``--input-npz`` replay too):

        ``shoulder_range_deg``       per shoulder joint: max - min joint angle (0 = frozen)
        ``shoulder_travel_deg``      the largest of the above (the headline number)
        ``upper_arm_dir_travel_deg`` how wide the upper-arm direction swept (2-point angle)
        ``elbow_span_mm``            how far the elbow travelled (max distance between samples)
        ``elbow_bend_deg``           shoulder-elbow-wrist angle, min/max
        ``upper_dir_error_deg``      asked vs achieved **upper-arm** direction (median / p90)
        ``forearm_dir_error_deg``    asked vs achieved **forearm** direction (median / p90)
        ``forearm_dir_dot``          median dot(achieved, asked) **per base-frame axis**: a
                                     负的某轴就是「这一轴反了」（现场 2026-10-13「前臂弯曲方向
                                     和我相反」的直接证据），X/Y/Z 分开看才知道是哪一根
        ``forearm_opposite_fraction``  夹角 > 90 度的帧占比（1.0 = 整场都在反向）

        ``elbow_task_mm`` / ``wrist_task_mm``   两个位置任务**各自**被兑现了多少（到命令点的距离,
                                      median/p90/max）。方向对不上的时候，靠它区分「求解器没
                                      兑现肘任务」和「目标链本身就指向另一边」——2026-10-14
                                      gr1_t2 仍反向时就是这一问。
        ``upper_jerk_deg`` / ``forearm_jerk_deg``  相邻命令帧之间**走到的**方向变化（度,
                                      median/p90/max）；``elbow_jerk_mm`` 同理（肘点位移,mm）。
                                      「整条手臂会抽」的可量化定义就是这两行的 max。
        ``command_jerk_deg``         相邻命令帧之间**命令自己**转了多少度：把 max 和它对比,
                                      就能分清「臂在抖」还是「输入本来就跳」。

        ``command_frames``           两个命令点都在（方向族算得出来）的帧数
        ``wrist_command_frames``     有**腕**命令点的帧数：命令记录本身有没有工作，看它
        ``command_note``             方向族为空的原因（``--arm-elbow-task`` 关 / 一条命令都没记到）
        """
        from teleoperation.simulation.arm_realtime import elbow_bend_degrees

        frames = self.posture[side]
        empty = {"frames": len(frames), "shoulder_range_deg": {}, "shoulder_travel_deg": 0.0,
                 "upper_arm_dir_travel_deg": 0.0, "elbow_span_mm": 0.0,
                 "elbow_bend_deg": {"min": None, "max": None},
                 "command_frames": 0, "wrist_command_frames": 0, "command_note": None,
                 "upper_dir_error_deg": _percentile_stats([]),
                 "forearm_dir_error_deg": _percentile_stats([]),
                 "elbow_task_mm": _spike_stats([]), "wrist_task_mm": _spike_stats([]),
                 "solution_elbow_mm": _spike_stats([]),
                 "solution_wrist_mm": _spike_stats([]),
                 "upper_jerk_deg": _spike_stats([]), "forearm_jerk_deg": _spike_stats([]),
                 "elbow_jerk_mm": _spike_stats([]), "command_jerk_deg": _spike_stats([]),
                 "upper_struggle_fraction": None, "forearm_dir_dot": {},
                 "forearm_opposite_fraction": None, "worst_frame": None,
                 "worst_jerk_frame": None,
                 "elbow_recoveries": 0, "branch_rejections": 0,
                 "last_branch_recovery": None}
        if len(frames) < 2:
            return empty
        step = max(1, len(frames) // POSTURE_MAX_FRAMES)
        sampled = frames[::step]
        ranges = {}
        for index, name in self.arm[side]:
            if SHOULDER_KEYWORD not in name.lower():
                continue
            values = np.asarray([frame[name] for frame in frames], dtype=np.float64)
            ranges[name] = round(float(np.degrees(values.max() - values.min())), 2)
        shoulders = np.asarray([frame["upper"] for frame in sampled], dtype=np.float64)
        elbows = np.asarray([frame["elbow"] for frame in sampled], dtype=np.float64)
        upper = elbows - shoulders
        norms = np.linalg.norm(upper, axis=1)
        direction_travel = 0.0
        if np.all(norms > 1e-9):
            gram = (upper / norms[:, None]) @ (upper / norms[:, None]).T
            direction_travel = float(np.degrees(np.arccos(np.clip(gram.min(), -1.0, 1.0))))
        span = float(np.linalg.norm(elbows[:, None, :] - elbows[None, :, :], axis=-1).max()) * 1000.0
        # 肘弯曲角也从**刚体**三段量（upper-elbow-wrist）：用名字匹配的肩点会随 shoulder_roll
        # 摆动 48-102 mm，把「锚点错」算进弯曲角里。
        bends = [elbow_bend_degrees(points["upper"], points["elbow"], points["wrist"])
                 for points in sampled]
        bends = [value for value in bends if np.isfinite(value)]
        # 目标 vs 走到的（两段方向，基座系）：方向口径只对「方向」负责，所以这里比对方向而不是
        # 腕点。采样是在写下一帧命令**之前**做的，所以 frame 里的 command_* 正是这一帧姿势
        # 对应的那条命令（见 record_posture）。
        upper_errors, fore_errors, fore_dots, opposite = [], [], [], 0
        struggled = 0
        worst = None
        #: 抽得最狠那一帧的原样向量（2026-10-14「整条手臂会抽」的排障入口）。
        worst_jerk = None
        # 2026-10-14 新增：① 肘任务到底有没有被兑现（``elbow_task_mm`` / ``wrist_task_mm``）；
        # ② 逐帧抖动（``*_jerk_*``，含 max）——「整条手臂会抽」只能靠这两个数追。
        elbow_task, wrist_task = [], []
        solution_elbow, solution_wrist = [], []
        jerk_upper, jerk_fore, jerk_elbow, jerk_command = [], [], [], []
        previous_upper = previous_fore = previous_elbow = previous_wanted = None
        wrist_frames = 0
        command_note = None
        for sampled_index, frame in enumerate(sampled):
            command_elbow = frame.get("command_elbow")
            command_wrist = frame.get("command_wrist")
            # 腕命令点从第一次 solve 起每帧都在（见 record_posture）；肘命令点只有
            # ``--arm-elbow-task`` 打开时才记。缺肘命令**不等于**「这臂没收到命令」：
            # 这里照算 ``wrist_task_mm``，只把方向族跳过，并把原因写进 ``command_note``
            # （在这个修复之前是整段 continue，报告里只剩 None）。
            if command_wrist is None:
                continue
            wrist_frames += 1
            # 与 `_branch_cost` 同一口径：上臂方向用刚体肩端（`upper`）。命令点是从加载时的
            # 肩锚点推出来的，锚点换了之后 must 与记录点一致，否则误差会凭空多出 48-102 mm。
            shoulder = self.to_base(frame["upper"])
            elbow = self.to_base(frame["elbow"])
            wrist = self.to_base(frame["wrist"])
            wrist_task.append(float(np.linalg.norm(np.asarray(wrist, dtype=np.float64)
                                                   - np.asarray(command_wrist,
                                                                dtype=np.float64))) * 1000.0)
            if command_elbow is None:
                command_note = ("elbow command not recorded (--arm-elbow-task off): "
                                "direction metrics need it, wrist_task_mm does not")
                continue
            elbow_task.append(float(np.linalg.norm(np.asarray(elbow, dtype=np.float64)
                                                   - np.asarray(command_elbow,
                                                                dtype=np.float64))) * 1000.0)
            solution_cost = frame.get("solution_cost")
            if solution_cost is not None:
                solution_elbow.append(float(solution_cost["elbow_mm"]))
                solution_wrist.append(float(solution_cost["wrist_mm"]))
            achieved_u = _unit_difference(elbow, shoulder)
            achieved_f = _unit_difference(wrist, elbow)
            wanted_u = _unit_difference(command_elbow, shoulder)
            wanted_f = _unit_difference(command_wrist, command_elbow)
            if achieved_u is None or wanted_u is None:
                continue
            if previous_upper is not None:
                jerk_upper.append(_direction_angle_deg(previous_upper, achieved_u))
            previous_upper = achieved_u
            if previous_elbow is not None:
                jerk_elbow.append(float(np.linalg.norm(np.asarray(elbow, dtype=np.float64)
                                                       - previous_elbow)) * 1000.0)
            previous_elbow = np.asarray(elbow, dtype=np.float64)
            if achieved_f is not None and wanted_f is not None:
                if previous_fore is not None:
                    jerk = _direction_angle_deg(previous_fore, achieved_f)
                    jerk_fore.append(jerk)
                    if worst_jerk is None or jerk > worst_jerk["forearm_jerk_deg"]:
                        # 抽得最狠的那一帧的原样向量：一眼看出是「命令自己跳」还是「臂自己跳」。
                        worst_jerk = {
                            "sampled_frame": int(sampled_index),
                            "forearm_jerk_deg": round(jerk, 2),
                            "command_jerk_deg": (None if previous_wanted is None else
                                                 round(_direction_angle_deg(previous_wanted,
                                                                           wanted_f), 2)),
                            "previous_achieved_fore": [round(float(v), 3) for v in previous_fore],
                            "achieved_fore": [round(float(v), 3) for v in achieved_f],
                            "previous_wanted_fore": (None if previous_wanted is None else
                                                     [round(float(v), 3) for v in previous_wanted]),
                            "wanted_fore": [round(float(v), 3) for v in wanted_f],
                            "command_elbow": [round(float(v), 3) for v in command_elbow],
                            "command_wrist": [round(float(v), 3) for v in command_wrist]}
                previous_fore = achieved_f
                if previous_wanted is not None:
                    # 这一帧命令自己转了多少度：抖动是「臂的问题」还是「输入本来就跳」，靠它分。
                    jerk_command.append(_direction_angle_deg(previous_wanted, wanted_f))
                previous_wanted = wanted_f
            upper_error = _direction_angle_deg(achieved_u, wanted_u)
            upper_errors.append(upper_error)
            if upper_error > 30.0:
                struggled += 1
            if achieved_f is None or wanted_f is None:
                continue
            forearm_error = _direction_angle_deg(achieved_f, wanted_f)
            fore_errors.append(forearm_error)
            fore_dots.append(achieved_f * wanted_f)
            if forearm_error > 90.0:
                opposite += 1
            # 最差那一帧的原样向量：报告里能直接看出「要的是哪边、走到的是哪边」，
            # 不用再猜是符号错了还是根本到不了（2026-10-13 现场反馈的排障入口）。
            if worst is None or forearm_error > worst["forearm_error_deg"]:
                worst = {"sampled_frame": int(sampled_index), "forearm_error_deg": round(forearm_error, 2),
                         "upper_error_deg": round(upper_error, 2),
                         "wanted_fore": [round(float(value), 3) for value in wanted_f],
                         "achieved_fore": [round(float(value), 3) for value in achieved_f],
                         "wanted_upper": [round(float(value), 3) for value in wanted_u],
                         "achieved_upper": [round(float(value), 3) for value in achieved_u],
                         "elbow_target_m": [round(float(value), 3) for value in command_elbow],
                         "wrist_target_m": [round(float(value), 3) for value in command_wrist],
                         "shoulder_m": [round(float(value), 3) for value in shoulder]}
        dots = np.asarray(fore_dots, dtype=np.float64).reshape(-1, 3) if fore_dots else None
        return {"frames": len(frames),
                "shoulder_range_deg": ranges,
                "shoulder_travel_deg": round(max(ranges.values()) if ranges else 0.0, 2),
                "upper_arm_dir_travel_deg": round(direction_travel, 2),
                "elbow_span_mm": round(span, 2),
                "elbow_bend_deg": ({"min": round(min(bends), 1), "max": round(max(bends), 1)}
                                   if bends else {"min": None, "max": None}),
                "command_frames": len(fore_errors),
                "wrist_command_frames": wrist_frames,
                # 方向族没数时写明原因（缺肘命令 / 一条命令都没记到），不留给读者一个裸的 None。
                "command_note": ("no command point recorded for this side"
                                 if wrist_frames == 0 else command_note),
                "elbow_task_mm": _spike_stats(elbow_task),
                "wrist_task_mm": _spike_stats(wrist_task),
                "solution_elbow_mm": _spike_stats(solution_elbow),
                "solution_wrist_mm": _spike_stats(solution_wrist),
                "upper_jerk_deg": _spike_stats(jerk_upper),
                "forearm_jerk_deg": _spike_stats(jerk_fore),
                "elbow_jerk_mm": _spike_stats(jerk_elbow),
                "command_jerk_deg": _spike_stats(jerk_command),
                "upper_dir_error_deg": _percentile_stats(upper_errors),
                "forearm_dir_error_deg": _percentile_stats(fore_errors),
                "upper_struggle_fraction": (None if not upper_errors
                                            else round(struggled / len(upper_errors), 3)),
                "forearm_dir_dot": ({} if dots is None else
                                    {name: round(float(np.median(dots[:, index])), 3)
                                     for index, name in enumerate("XYZ")}),
                "forearm_opposite_fraction": (None if not fore_errors
                                              else round(opposite / len(fore_errors), 3)),
                "worst_frame": worst,
                "worst_jerk_frame": worst_jerk,
                #: 这一侧救回过多少次反向支路（``_recover_elbow_branch``），以及最后一次的前后数字。
                "elbow_recoveries": int(self.elbow_recoveries.get(side, 0)),
                "branch_rejections": int(self.branch_rejections.get(side, 0)),
                "last_branch_recovery": self.last_branch_recovery.get(side)}

    def base_position(self) -> tuple:
        """World position of the loaded body's base."""
        base, _orientation = self.p.getBasePositionAndOrientation(
            self.body, physicsClientId=self.cid)
        return tuple(float(value) for value in base)

    def to_world(self, position) -> tuple:
        """Robot base-frame position -> world (base translation + base rotation).

        The rotation matters: GR1-T2 does not load with an identity base rotation.
        """
        values = tuple(float(value) for value in position)
        if len(values) != 3:
            raise ValueError(f"position must be (x, y, z), got {position!r}")
        _base, orientation = self.p.getBasePositionAndOrientation(
            self.body, physicsClientId=self.cid)
        rotation = self.p.getMatrixFromQuaternion(orientation)
        offset = [rotation[3 * row] * values[0] + rotation[3 * row + 1] * values[1]
                  + rotation[3 * row + 2] * values[2] for row in range(3)]
        base = self.base_position()
        return tuple(base[axis] + offset[axis] for axis in range(3))

    def to_base(self, position) -> tuple:
        """World position -> this robot's base frame (the inverse of ``to_world``).

        Needed because the elbow / wrist anchors a profile works with are base-frame
        points, while ``arm_points`` reports forward-kinematics points in world.
        """
        values = tuple(float(value) for value in position)
        if len(values) != 3:
            raise ValueError(f"position must be (x, y, z), got {position!r}")
        base, orientation = self.p.getBasePositionAndOrientation(
            self.body, physicsClientId=self.cid)
        inverse_position, inverse_orientation = self.p.invertTransform(base, orientation)
        local, _orientation = self.p.multiplyTransforms(
            inverse_position, inverse_orientation, list(values), [0.0, 0.0, 0.0, 1.0])
        return tuple(float(value) for value in local)

    def target_in_world(self, position, source: str = "base") -> tuple:
        """Resolve a target to world coordinates, honouring ``source``.

        ``"base"``     already in the robot's own base frame (per-robot reach);
        ``"operator"`` operator-space metres -> profile scale/offset -> base frame;
        ``"world"``    world coordinates, used as given.
        """
        if source == "world":
            return tuple(float(value) for value in position)
        if source == "operator":
            return self.to_world(self.profile.base_target_from_operator(position))
        if source == "base":
            return self.to_world(position)
        raise ValueError(
            f"source must be 'base', 'operator' or 'world', got {source!r}")


    # ------------------------------------------------------------------ #
    def _live_rest_poses(self) -> list:
        """``restPoses`` = 手臂**现在**的关节角（``rest_poses="live"``）。

        加载姿势对 IK 不只是「起点」：代价里还有「离 ``restPoses`` 多远」，于是每帧都在把
        解往**加载时的直臂下垂**拉。实测 2026-10-14（``devtools/probe_arm_segment_rigidity.py``
        的 ``ik_frame_test``，六个机位两侧）：给一对**精确可达**的目标（机器人自己 FK 出来的
        腕 + 肘），用加载姿势当参考时解完还差 6.6-140.1 mm、手臂被拽动 1.6-35.0 度；换成
        「当前姿势」当参考，同一条命令的残差变成 0.0 mm、拽动 0.00 度。现场同一签名的读数是
        ``elbow_task_mm`` 中位 28-234 mm（命令的肘位根本没兑现）而腕残差只有 13-29 mm。
        用它当参考时，零空间项只抵抗关节**变化**（阻尼），不再指定肘/上臂该在哪。
        """
        return [float(self.p.getJointState(self.body, index,
                                           physicsClientId=self.cid)[0])
                for index in self.indices]

    def _rest_poses(self, posture=None) -> list:
        """Null-space reference for the IK call: the build-time neutral, or a posture.

        PyBullet has no ``PostureTask``, but it does resolve the redundant 7 DoF chain
        by pulling the solution toward ``restPoses`` (the same null-space term
        ``rest_poses="current"`` uses to stay near the load-time neutral).  Handing in
        the *operator's* arm angles therefore turns that term into the paper's posture
        task: the wrist task still decides the position, the null-space term decides
        where the elbow / upper arm sit while doing it.

        ``rest_poses="live"`` is the same term pointed at **where the arm already is**
        (``_live_rest_poses``): it then damps joint change instead of dragging the
        solution back to the load pose.  ``posture`` still wins over both.

        ``posture`` is ``{joint name: angle}`` and may be partial; every name has to be
        a movable joint of this body, so a typo fails here instead of silently leaving
        the elbow where it was.
        """
        if not posture:
            return (self._live_rest_poses() if self.rest_poses == "live"
                    else list(self.limits["rest"]))
        rest = list(self.limits["rest"])
        for name, value in dict(posture).items():
            index = self.index_of.get(str(name))
            if index is None:
                raise ValueError(
                    f"{self.robot_type}: posture joint {name!r} is not a movable joint "
                    f"of the loaded body")
            rest[self.position_of[index]] = float(value)
        return rest

    def posture_from_bend(self, side: str, bend_deg) -> dict:
        """操作者这一帧的肘弯 ``bend_deg`` -> 本机肘关节的零空间参考角（``{关节名: 弧度}``）。

        ``bend_deg`` 是**度**，且与 ``arm_realtime.elbow_bend_degrees`` 同一个口径
        （180 = 完全伸直，0 = 完全折起）；写进关节是弧度 —— 量纲在这里换，别在调用方换。

        论文 ``PostureTask`` 的等价物：PyBullet 没有 posture task，只有 ``restPoses`` 这一个
        零空间代价项（见 ``_rest_poses``）。参考角 = **加载姿势的肘角** + （你的肘弯 - 本机
        加载姿势下的夹角）/ 斜率。

        为什么减的是「**本机**自己加载姿势下的那个夹角」而不是「你中性姿势下的夹角」：位置任务
        命令的形状（``arm_realtime._posture_target`` 的肘 + 腕两点，夹角 = 你的肘弯）与你的
        肘弯是**同一个角**，而本机在加载姿势下自己的夹角是它自己的（实测 g1 172.9 度、
        gr1_t2 111.2 度、h1_2 155.2 度，见 ``describe()["elbow_posture"]``）。拿本机那个当
        基准，参考才与命令同向：你的中性是 138.9 度时 g1 的参考从 172.9 折到那一侧，而不是
        继续往伸直拉；拿你的中性当基准，两台机器人的参考会各自差一个常数，那就又变成「零空间
        项跟位置任务对着干」——2026-10-14 实测，正是这个常数把第一次 A/B 做成了喜忧参半。

        往**折叠**方向不设上限（实测那一侧单调、1:1 上下），往伸直方向封顶在 180 度：夹角在
        伸直处会折返（``acos``），越过它的参考等于让肘去姿势任务的反面。
        """
        name, slope, bend_at_hold = self.elbow_posture.get(side) or (None, 0.0, None)
        if not name or not slope or bend_deg is None or bend_at_hold is None:
            return {}
        bend = float(bend_deg)
        if not np.isfinite(bend):
            return {}
        change = min(bend, BEND_STRAIGHT_DEG) - float(bend_at_hold)
        index = self.index_of[str(name)]
        position = self.position_of[index]
        value = float(self.hold[index]) + radians(change / float(slope))
        low = float(self.limits["lower"][position])
        high = float(self.limits["upper"][position])
        return {str(name): min(max(value, low), high)}


    def _locked_arguments(self, side, arguments) -> dict:
        """Pin every non-arm joint in the IK bounds -> only this side's arm is variable.

        ``--arm-ik-scope arm``（默认）用这里；``--arm-ik-scope body`` 走历史行为。

        PyBullet 的 IK 把**整机**所有可动关节都当变量（``self.indices``：髋、腿、手指、另一条
        手臂……），代价里还有 ``restPoses``，于是「手臂该去的地方」经常只被兑现一部分：实测
        2026-10-14（``devtools/probe_arm_segment_rigidity.py`` 的 ``pose_tracking_test``）拿一条
        **精确可达**的目标姿势（机器人自己 FK 出来的），从 5 度外解过去仍然差 3-69 mm，把迭代数
        从 60 提到 800 反而更差（求解器去迁就别的关节了）。

        这里把非本侧手臂关节的上下限都设成它们**当前**的角度：PyBullet 把上下限当硬约束，变量
        就只剩这条臂，两个位置目标由这 7 个自由度负责。留 1e-6 rad 的缝，避免上下限完全相等被
        当成非法区间。
        """
        free = {index for index, _name in self.arm[side]}
        lower = list(arguments["lowerLimits"])
        upper = list(arguments["upperLimits"])
        for position, index in enumerate(self.indices):
            if index in free:
                continue
            angle = float(self.p.getJointState(self.body, index,
                                               physicsClientId=self.cid)[0])
            lower[position] = angle - 1e-6
            upper[position] = angle + 1e-6
        locked = dict(arguments)
        locked["lowerLimits"], locked["upperLimits"] = lower, upper
        # jointRanges 只影响步长缩放，不参与「能不能到」，保持原样。
        return locked


    def _roll_only(self, side: str, index: int) -> bool:
        """单独拧开这个关节 ``ROLL_PROBE_DEG`` 度时，肘点与前臂方向都不动吗？

        判法就是「滚转」的定义：绕前臂轴转，肘点（关节自身原点）不动、前臂指向不变。
        ``resetJointState`` 绕过限位，量完立刻写回原角度（只在加载时调用）。
        """
        p, cid = self.p, self.cid
        saved = float(p.getJointState(self.body, index, physicsClientId=cid)[0])
        try:
            before = self.arm_points(side)
            p.resetJointState(self.body, index, saved + radians(ROLL_PROBE_DEG),
                              physicsClientId=cid)
            after = self.arm_points(side)
        finally:
            p.resetJointState(self.body, index, saved, physicsClientId=cid)
        elbow_moved = 1000.0 * float(np.linalg.norm(
            np.asarray(after["elbow"], dtype=np.float64)
            - np.asarray(before["elbow"], dtype=np.float64)))
        if elbow_moved > 1.0:
            return False
        start = _unit_difference(before["wrist"], before["elbow"])
        stop = _unit_difference(after["wrist"], after["elbow"])
        if start is None or stop is None:
            return False
        return _direction_angle_deg(start, stop) <= ROLL_PROBE_MAX_DEG

    def _distal_joints(self, side: str) -> list:
        """哪些臂关节「只转手、不摆前臂/大臂」——由 FK 实测（``_roll_only``），不猜名字。

        为什么需要（2026-11-16 现场）：掌面基修好之后 ``--arm-orientation on`` 第一次真的把
        腕的朝向送进 IK，操作者转手腕，机器人的**大臂和小臂跟着抬/摆**。原因是姿态那一遍
        （``orientation_scope="arm"``）整条 7 自由度链一起摊这个误差。真机上「转手」只用
        腕关节 + 前臂滚转，所以姿态那一遍只该放开这些关节。

        判法（每侧只在加载时做一次）：从**第一个肘关节**开始往后逐个试 —— 名字里含
        ``WRIST_KEYWORD`` 的无条件放进来；其余必须过 ``_roll_only``（绕前臂轴、不摆方向）。
        实测 h1_2 = ``elbow_roll`` + ``wrist_pitch`` + ``wrist_yaw``：正是「旋前 + 腕屈/偏」，
        肩与 ``elbow_pitch`` 一个都不在里面。名字里连肘都找不到时返回空表（= 历史行为）。
        """
        joints = list(self.arm[side])
        names = [name for _index, name in joints]
        start = next((position for position, name in enumerate(names)
                      if ELBOW_KEYWORD in name.lower()), None)
        if start is None:
            return []
        distal = []
        for index, name in joints[start:]:
            if WRIST_KEYWORD in name.lower() or self._roll_only(side, index):
                distal.append((index, name))
        return distal

    def _hold(self, side: str, candidate, reference, free) -> list:
        """``candidate`` 里把**不在** ``free`` 的本侧臂关节换成 ``reference`` 的值。

        为什么要这一步（2026-11-16 实测，``devtools/probe_wrist_twist.py``）：PyBullet 的
        ``lowerLimits`` / ``upperLimits`` 是**硬不起来的**约束 —— 把 7 个臂关节全钉在 1e-6 的
        窗口里再解一个 45 度的朝向，返回的解仍然偏离钉住值 4.2-27.1 度（不可达的目标越大偏得
        越多）。所以钉住只是让求解器**靠近**目标姿势，最后必须把不该动的关节抄回去。
        """
        if self.orientation_scope != "wrist" or not self.wrist[side]:
            return candidate
        if self.ik_mode != "pose":
            return candidate
        kept = list(candidate)
        for index, _name in self.arm[side]:
            if index in free:
                continue
            position = self.position_of[index]
            kept[position] = float(reference[position])
        return kept

    def _pin_arguments(self, side: str, arguments, angles, free) -> dict:
        """把本侧臂里**不在** ``free`` 的关节钉在 ``angles``（IK 解向量）上。

        与 ``_locked_arguments`` 同一套手法（上下限各留 1e-6 的缝，PyBullet 当硬约束），
        区别只在于锁的是「本侧手臂里不该动的那几个」而不是「别的关节」。``angles`` 是
        PyBullet 返回的解向量（每个可动关节一项），所以按 ``self.position_of`` 取。
        """
        pinned = {index: float(angles[self.position_of[index]])
                  for index, _name in self.arm[side] if index not in free}
        if not pinned:
            return arguments
        lower = list(arguments["lowerLimits"])
        upper = list(arguments["upperLimits"])
        for index, angle in pinned.items():
            position = self.position_of[index]
            lower[position] = angle - 1e-6
            upper[position] = angle + 1e-6
        out = dict(arguments)
        out["lowerLimits"], out["upperLimits"] = lower, upper
        # jointRanges 只影响步长缩放，不参与「能不能到」，保持原样（同 ``_locked_arguments``）。
        return out

    def _wrist_ids(self, side: str) -> set:
        """``orientation_scope="wrist"`` 放开的那些关节索引（``_distal_joints``）。"""
        return {index for index, _name in self.wrist[side]}

    def _proximal_ids(self, side: str) -> set:
        """本侧臂里除了上面那些以外的关节（肩、肘的摆关节）。"""
        return {index for index, _name in self.arm[side]} - self._wrist_ids(side)

    def _orientation_arguments(self, side: str, arguments, solution) -> dict:
        """姿态那一遍的边界：只放开**腕关节**（``orientation_scope="wrist"``）。

        现场 2026-11-16（``--arm-orientation on`` 第一次真的把腕朝向送进 IK）：操作者转手腕，
        大臂和小臂跟着抬/摆。PyBullet 的 ``calculateInverseKinematics`` 对朝向只有限位 +
        ``restPoses`` 两样软约束，7 个自由度一起摊这个误差 —— 真机转腕只用腕关节，所以这里
        把腕以前的关节（肩、肘）钉在第一遍位置解上，朝向只能由 ``self.wrist[side]`` 吸收。
        腕关节一个都没识别到时返回原边界（= 历史行为，不做半套事）。
        """
        if self.orientation_scope != "wrist" or not self.wrist[side]:
            return arguments
        return self._pin_arguments(side, arguments, solution, self._wrist_ids(side))

    def _elbow_arguments(self, side: str, arguments, solution) -> dict:
        """肘任务放在最后一遍时**反过来**：腕钉住（保住刚解出来的朝向），肩肘去够位置。

        ``elbow_pass="last"`` 的最后一次 ``calculateInverseKinematics2`` 完全不管朝向，
        整条链会重新分一遍误差 —— 刚解出来的腕转角就被摊回肩/肘了（``orientation_scope``
        修好的东西又白费）。把腕钉在姿态那一遍的解上，剩下 4 个自由度照样能兑现肘目标。
        """
        if self.orientation_scope != "wrist" or not self.wrist[side]:
            return arguments
        if self.ik_mode != "pose":
            return arguments
        return self._pin_arguments(side, arguments, solution, self._proximal_ids(side))


    def _ik_call(self, side: str, world, orientation, arguments) -> list:
        """One ``calculateInverseKinematics`` call: world target -> full solution."""
        p = self.p
        if orientation is None:
            solution = p.calculateInverseKinematics(
                self.body, self.ee[side][0], world, **arguments)
        else:
            solution = p.calculateInverseKinematics(
                self.body, self.ee[side][0], world, orientation, **arguments)
        values = [float(value) for value in solution]
        if len(values) != len(self.indices):
            raise RuntimeError(
                f"IK returned {len(values)} values for {len(self.indices)} movable "
                f"joints (robot_type={self.robot_type})")
        return values

    def _ik_call2(self, side: str, world, elbow_world, arguments) -> list:
        """Two position targets in one call: the wrist *and* the elbow.

        This is the paper's ``FrameTask(手腕)`` + 肘部位置任务 的本机等价物：一条 7 自由度
        冗余链只给腕一个位置时，求解器会把整条臂留在原地（实测：只动大臂那一帧机器人纹丝
        不动），把**肘**也作为一个位置目标交进去，肩就必须真的转起来。姿态（orientation）
        只有腕能用，所以这一路是纯位置的；``solve`` 随后还会用腕的姿态做第二遍收尾。
        """
        p = self.p
        if not hasattr(p, "calculateInverseKinematics2"):
            raise RuntimeError(
                "this pybullet build has no calculateInverseKinematics2; the elbow "
                "position task needs it (upgrade pybullet or drop the elbow target)")
        solution = p.calculateInverseKinematics2(
            self.body,
            [self.ee[side][0], self.elbow_link[side]],
            [world, elbow_world],
            **arguments)
        values = [float(value) for value in solution]
        if len(values) != len(self.indices):
            raise RuntimeError(
                f"IK2 returned {len(values)} values for {len(self.indices)} movable "
                f"joints (robot_type={self.robot_type})")
        return values

    def _arm_values(self, side: str, solution) -> dict:
        return {name: solution[self.position_of[index]]
                for index, name in self.arm[side]}

    def _teleport(self, side: str, solution) -> None:
        """Snap this side's arm joints to a solution (no motors, no physics step).

        Between the two IK passes: PyBullet starts from the body's *current* angles,
        so handing the position solution back as the state is what makes the second
        pass converge (measured 2026-10-12).
        """
        for index, _name in self.arm[side]:
            self.p.resetJointState(self.body, index,
                                   float(solution[self.position_of[index]]),
                                   physicsClientId=self.cid)

    def _branch_cost(self, side: str, world, elbow_world) -> dict:
        """Current pose vs this frame's two targets, as the operator perceives it.

        The arm must already be **on** the solution being scored (``solve`` teleports
        before calling this): PyBullet's IK is not analytic here, so the only way to
        score a candidate is to put the arm there and read forward kinematics.

        ``cost_deg`` = 前臂方向误差 + 0.5*上臂方向误差（度）——这一帧「看起来像不像」的那两个数；
        ``elbow_mm`` / ``wrist_mm`` 照记，便于报告里区分「方向对但点差一点」和「方向就不对」。
        """
        points = self.arm_points(side)
        # 方向一律以**刚体**肩端（``upper`` = 肘关节父连杆原点）为基准：``shoulder`` 那个点在
        # 非中性姿势下会离开上臂（见 ``upper_link``），用它量方向会把「锚点错」算成「臂没动」。
        anchor = np.asarray(points["upper"], dtype=np.float64)
        elbow = np.asarray(points["elbow"], dtype=np.float64)
        wrist = np.asarray(points["wrist"], dtype=np.float64)
        cost = {"elbow_mm": round(float(np.linalg.norm(
            elbow - np.asarray(elbow_world, dtype=np.float64))) * 1000.0, 3),
            "wrist_mm": round(float(np.linalg.norm(
                wrist - np.asarray(world, dtype=np.float64))) * 1000.0, 3)}
        achieved_u = _unit_difference(elbow, anchor)
        achieved_f = _unit_difference(wrist, elbow)
        wanted_u = _unit_difference(elbow_world, anchor)
        wanted_f = _unit_difference(world, elbow_world)
        upper = (None if achieved_u is None or wanted_u is None
                 else _direction_angle_deg(achieved_u, wanted_u))
        fore = (None if achieved_f is None or wanted_f is None
                else _direction_angle_deg(achieved_f, wanted_f))
        cost["upper_deg"] = None if upper is None else round(upper, 2)
        cost["forearm_deg"] = None if fore is None else round(fore, 2)
        cost["cost_deg"] = (None if fore is None else
                            round(fore + 0.5 * (upper or 0.0), 2))
        return cost

    def _ik_sequence(self, side, world, elbow_world, orientation, arguments,
                     elbow_pass, warm_start, allow_position_fallback=None):
        """The historical pass sequence of ``solve``: ``(solution, target_orientation)``.

        Split out so the branch recovery can run the *same* sequence from the load
        pose.  Every pass teleports the arm before the next one (see ``_teleport``).
        """
        solution = (self._ik_call(side, world, None, arguments) if elbow_world is None
                    else self._ik_call2(side, world, elbow_world, arguments))
        target_orientation = None
        if allow_position_fallback is not None and orientation is not None:
            target_orientation = tuple(float(value) for value in orientation)
            self._teleport(side, solution)
            position_error = self.residual_mm(side, world)
            oriented = self._ik_call(side, world, target_orientation, arguments)
            self._teleport(side, oriented)
            pose_error = self.residual_mm(side, world)
            fallback = (allow_position_fallback
                        and pose_error > self.profile.max_residual_mm
                        and pose_error > position_error)
            self.last_solve[side] = {
                "position_error_mm": position_error,
                "pose_error_mm": pose_error,
                "position_fallback": bool(fallback),
            }
            if not fallback:
                solution = oriented
        elif self.ik_mode == "pose":
            if warm_start:
                self._teleport(side, solution)
                target_orientation = (self._orientation(side) if orientation is None
                                      else tuple(float(v) for v in orientation))
            else:
                target_orientation = (self.neutral_orientation[side]
                                      if orientation is None
                                      else tuple(float(v) for v in orientation))
            oriented = self._ik_call(
                side, world, target_orientation,
                self._orientation_arguments(side, arguments, solution))
            # orientation_scope="wrist"：肩/肘抄回位置解，朝向只由腕（含前臂滚转）兑现。
            solution = self._hold(side, oriented, solution, self._wrist_ids(side))
        elif warm_start:
            # Position-only profiles still benefit: the second pass starts on target.
            self._teleport(side, solution)
            solution = self._ik_call(side, world, None, arguments)
        if elbow_world is not None and elbow_pass == "last":
            # 肘任务放在最后一遍：IK1 的收尾目标是「腕」，它会把 IK2 刚摆好的肘又拉回去
            # （实测 2026-10-13：肘误差 185-256 mm、腕残差 107 mm）。给了肘目标又要求最后一遍
            # 仍是腕的姿态时，就只能再交一次 IK2 把两个位置目标一起收住。
            self._teleport(side, solution)
            finished = self._ik_call2(side, world, elbow_world,
                                      self._elbow_arguments(side, arguments, solution))
            # 这一遍完全不管朝向：腕抄回来，刚解出来的手姿态不会被肩/肘分走。
            solution = self._hold(side, finished, solution, self._proximal_ids(side))
        return solution, target_orientation

    def _recover_elbow_branch(self, side, solution, world, elbow_world, orientation,
                              arguments, elbow_pass, warm_start):
        """肘落进**反向支路**时，从加载姿势再解一遍同一条序列，谁好要谁。

        为什么需要（2026-10-13 现场反馈 + 本机 200 帧回放实测，数字见
        ``ELBOW_RECOVERY_MM`` 与 docs/multi-robot-arm.md 第 8.12 节）：PyBullet 的 IK 从
        **当前**关节角出发，代价里除了位置还有「离 restPoses 多远」。某一帧把肘送进反向
        支路后，那个解离当前姿势更近，于是每一帧都从那里再解、再也出不来 —— 现场看到的就是
        「前臂弯曲方向和我的相反」。同一份数据里 h1_2 右臂只有 5 度误差，所以不是目标错。

        加载姿势（``restPoses``）是直臂下垂，两支在这里几乎重合，所以从它再解一遍会落到
        与当前姿势无关的那一支。两支都用**方向**量化（前臂 + 0.5*上臂，度），留小的那个；
        ``elbow_recovery_deg = 0`` 关掉整条路（A/B 用，行为与历史完全一致）。
        """
        self._teleport(side, solution)
        if self.elbow_recovery_wait.get(side, 0) > 0:
            # 冷却中：上一次刚尝试过（成功或被拒），这段时间就认当前这一支。新支路会从自己
            # warm start 保持住，所以冷却期不会掉回旧支路。
            self.elbow_recovery_wait[side] -= 1
            return solution
        current = self._branch_cost(side, world, elbow_world)
        if (self.elbow_recovery_deg <= 0.0 or current["cost_deg"] is None
                or current["cost_deg"] <= self.elbow_recovery_deg):
            return solution
        if self.elbow_recovery_cooldown > 0:
            self.elbow_recovery_wait[side] = self.elbow_recovery_cooldown
        # 起点固定用**加载姿势**（不是 ``_rest_poses(None)``）：这条路要的就是「从与当前姿势
        # 无关的那一支重解」，``rest_poses="live"`` 会把那行换成当前姿势，等于原地重解。
        self._teleport(side, list(self.limits["rest"]))
        candidate, _orientation = self._ik_sequence(side, world, elbow_world, orientation,
                                                    arguments, elbow_pass, warm_start)
        self._teleport(side, candidate)
        fresh = self._branch_cost(side, world, elbow_world)
        limit = max(1.5 * current["wrist_mm"], current["wrist_mm"] + 60.0)
        if (fresh["cost_deg"] is None
                or fresh["cost_deg"] > current["cost_deg"] - self.elbow_recovery_margin_deg
                or fresh["wrist_mm"] > limit):
            # 新的一支没好够（滞回 ``elbow_recovery_margin_deg`` 度），或者「方向好一点、手却跑掉」
            # -> 不动。滞回 + 冷却一起解决「两支都不好时每帧来回换」——2026-10-14 现场反馈的
            # 「整条手臂会抽」。腕残差护栏：第一版（只比方向）把 h1_2 左臂的腕残差从 139 mm
            # 抬到 457 mm、两前臂最小间隙掉到 5.18 mm（报告 ``arm_forearm_gap_mm``）。
            self._teleport(side, solution)
            self.branch_rejections[side] = self.branch_rejections.get(side, 0) + 1
            return solution
        self.elbow_recoveries[side] = self.elbow_recoveries.get(side, 0) + 1
        self.last_branch_recovery[side] = {
            "before": current, "after": fresh,
            "cost_gain_deg": round(current["cost_deg"] - fresh["cost_deg"], 2),
            "count": self.elbow_recoveries[side]}
        return candidate

    def solve(self, side: str, position, orientation=None, source: str = "base",
              warm_start: bool = True, orientation_frame: str = "absolute",
              posture=None, elbow=None, elbow_pass: str = "first",
              *, allow_position_fallback=None) -> dict:
        """IK for one side -> ``{joint name: target angle}`` for that arm only.

        Two passes, because one cold pass from a drooped arm stalls in a local
        minimum (measured in this scene at each robot's working point: h1_2 56 mm cold
        vs 18 mm warm, g1 59 vs 43, gr1_t2 46 vs 7):

        1. position-only pass, to get the wrist onto the target;
        2. snap the arm to that solution and solve again -- with the commanded
           orientation for ``ik_mode="pose"``, or, when the caller supplied none,
           with the orientation pass 1 already ended up in (self-consistent pose:
           the wrist keeps pointing where the position-driven arm points it).

        ``position`` is resolved to world through ``source``.  Note that pass 1
        leaves the arm joints at that solution (``resetJointState``); ``apply`` then
        servos from there in the same frame, which is what the realtime loop wants.
        ``warm_start=False`` reproduces the single cold pass, for A/B measurement.

        ``orientation`` is absolute by default.  With ``orientation_frame="neutral"``
        it is instead a rotation relative to this robot's build-time wrist pose, and
        the commanded pose becomes ``neutral_orientation[side] * orientation`` -- the
        neutral-relative framing the bridge emits (see ``arm_realtime.py``).  That is
        what makes one operator target usable by all three robots without a hand-eye
        calibration, because the joint axis convention cancels in the relative
        rotation.  Position-only profiles (``ik_mode="position"``) ignore it either
        way.

        ``posture`` (= ``{joint name: angle}``) replaces the null-space reference for
        this call only (see ``_rest_poses``).  That is what makes the elbow / upper arm
        follow the operator instead of whatever swivel the solver happened to keep, and
        it is the one thing the paper's ``PostureTask`` does that a plain position IK
        does not.  It is recorded in ``last_posture[side]`` for the report.  Without a
        posture the reference is ``self.rest_poses``: the load-time neutral (``"current"``)
        or, with ``"live"``, the arm's current angles -- see ``_live_rest_poses`` and the
        ``ik_frame_test`` numbers quoted there.

        ``elbow`` = an optional second position target (same frame as ``position``),
        resolved through the same ``source``.  Measured 2026-10-13: with only the wrist
        tasked, "只动大臂、手留在胸前"这一帧三条链都几乎不动（7 自由度冗余链把解留在原地），
        while ``restPoses``/``posture`` 的零空间authority 只有 7-22%（探针
        ``devtools/probe_posture_task.py``）。把肘当一个位置任务交进去，肩就必须转 —— 这是
        论文 ``FrameTask(腕) + 肘`` 的本机做法。``elbow`` 走的是纯位置的第一遍
        （``calculateInverseKinematics2``），第二遍仍按 ``ik_mode`` 用腕的姿态收尾；实际交给
        求解器的那个世界坐标记在 ``last_elbow_world[side]``。
        """
        if side not in self.arm:
            raise ValueError(
                f"{side!r} is not a driven side of this adapter ({list(self.arm)})")
        if orientation_frame not in ORIENTATION_FRAMES:
            raise ValueError(
                f"orientation_frame must be one of {ORIENTATION_FRAMES}, "
                f"got {orientation_frame!r}")
        if elbow_pass not in ELBOW_PASS_ORDERS:
            raise ValueError(
                f"elbow_pass must be one of {ELBOW_PASS_ORDERS}, "
                f"got {elbow_pass!r}")
        if orientation is not None and orientation_frame == "neutral":
            orientation = quaternion_multiply(self.neutral_orientation[side],
                                              tuple(float(v) for v in orientation))
        world = self.target_in_world(position, source)
        elbow_world = None if elbow is None else self.target_in_world(elbow, source)
        arguments = {
            "lowerLimits": self.limits["lower"],
            "upperLimits": self.limits["upper"],
            "jointRanges": self.limits["range"],
            "restPoses": self._rest_poses(posture),
            "maxNumIterations": self.ik_iterations,
            "residualThreshold": self.residual_threshold,
            "physicsClientId": self.cid,
        }
        if self.ik_lock_others:
            arguments = self._locked_arguments(side, arguments)
        if self.ik_solver == "paper":
            # 论文求解路径：位置 50 : 姿态 1 的加权目标 + 平滑项 + 热启动 + 输出滤波，
            # 一次求解同时给出位置和姿态（见 ``paper_arm_ik.PaperArmIK``）。
            target_orientation = orientation
            if target_orientation is None:
                target_orientation = tuple(float(v) for v in self._orientation(side))
            values = self._paper_ik(side).solve(
                world, target_orientation, elbow_world)
            self.last_target_world[side] = world
            self.last_orientation[side] = target_orientation
            self.last_posture[side] = {str(name): float(value)
                                       for name, value in dict(posture or {}).items()}
            self.last_elbow_world[side] = elbow_world
            self.last_solution_cost.pop(side, None)
            return values
        solution, target_orientation = self._ik_sequence(
            side, world, elbow_world, orientation, arguments, elbow_pass, warm_start,
            allow_position_fallback)
        if elbow_world is not None:
            # 反向支路恢复：见 _recover_elbow_branch（0 = 关，行为与历史一致）。
            solution = self._recover_elbow_branch(
                side, solution, world, elbow_world, orientation, arguments,
                elbow_pass, warm_start)
            # 这一步把「解」量出来（``_recover_elbow_branch`` 结束时手臂正停在解上）：解到目标的
            # 距离 vs ``record_posture`` 量到的实际姿势到目标的距离，是「求解器没兑现」和
            # 「物理追不上」的判别式（2026-10-14 gr1_t2 前臂仍然反向时就是靠这对数分开的）。
            self.last_solution_cost[side] = self._branch_cost(side, world, elbow_world)
        self.last_target_world[side] = world
        self.last_orientation[side] = target_orientation
        #: What the null-space term was told this frame (empty = the build-time neutral).
        self.last_posture[side] = {str(name): float(value)
                                   for name, value in dict(posture or {}).items()}
        #: The elbow position task this frame (``None`` = only the wrist was tasked).
        self.last_elbow_world[side] = elbow_world
        # 腕链步长上限（``MAX_WRIST_JOINT_STEP_DEG``）：解与关节状态一起限，默认 0 = 关。
        solution = self._limit_wrist_step(side, solution)
        return self._arm_values(side, solution)

    def refine_orientation(self, side: str, position, orientation, source="base",
                           orientation_frame="absolute", arm_values=None):
        """Refine wrist orientation on top of a position solution.

        The paper solver weights translation 50 times more strongly than rotation,
        which is excellent for smooth arm reaching but leaves a grasp-relevant palm
        orientation under-constrained. This pass starts from that position solution,
        pins the shoulder/elbow, and solves position + orientation using only the
        wrist-chain joints. It never changes the location command and returns the
        input arm values unchanged when the required pieces are unavailable.
        """
        if side not in self.arm:
            raise ValueError(f"{side!r} is not a driven side of this adapter")
        if orientation is None or self.ik_mode != "pose" or not self.wrist[side]:
            return dict(arm_values or self.joint_values(side))
        if orientation_frame == "neutral":
            orientation = quaternion_multiply(
                self.neutral_orientation[side],
                tuple(float(value) for value in orientation))
        elif orientation_frame != "absolute":
            raise ValueError(f"orientation_frame must be absolute or neutral, "
                             f"got {orientation_frame!r}")
        current = [float(self.p.getJointState(self.body, index,
                                              physicsClientId=self.cid)[0])
                   for index in self.indices]
        for name, value in dict(arm_values or {}).items():
            index = self.index_of.get(name)
            if index is not None:
                current[self.position_of[index]] = float(value)
        self._teleport(side, current)
        world = self.target_in_world(position, source)
        arguments = {
            "lowerLimits": self.limits["lower"],
            "upperLimits": self.limits["upper"],
            "jointRanges": self.limits["range"],
            "restPoses": self._rest_poses(),
            "maxNumIterations": self.ik_iterations,
            "residualThreshold": self.residual_threshold,
            "physicsClientId": self.cid,
        }
        if self.ik_lock_others:
            arguments = self._locked_arguments(side, arguments)
        candidate = self._ik_call(
            side, world, tuple(float(v) for v in orientation),
            self._orientation_arguments(side, arguments, current))
        refined = self._hold(side, candidate, current, self._wrist_ids(side))
        self._teleport(side, refined)
        self.last_target_world[side] = world
        self.last_orientation[side] = tuple(float(v) for v in orientation)
        return self._arm_values(side, refined)

    def _paper_ik(self, side: str):
        """每侧缓存一个 ``paper_arm_ik.PaperArmIK``（``ik_solver="paper"`` 用）。"""
        cache = getattr(self, "_paper_ik_cache", None)
        if cache is None:
            cache = self._paper_ik_cache = {}
        solver = cache.get(side)
        if solver is None:
            from teleoperation.simulation.paper_arm_ik import PaperArmIK
            solver = PaperArmIK(self, side)
            cache[side] = solver
        return solver

    def _limit_wrist_step(self, side: str, solution) -> list:
        """腕链关节单帧最多走 ``max_wrist_joint_step_deg`` 度（0 = 关，原样返回）。

        两处一起限，否则等于没限：**解**（``apply`` 的电机目标）和**状态**（``_ik_sequence``
        里那几遍 ``_teleport`` 已经把关节直接写到了没限幅的解上 —— 现场 7.5 fps 下渲染出来的
        就是那一帧的解，电机再怎么限也追不回来）。基准取上一帧**放行**的角度，不是实测角，
        这样误差不累积（与 ``arm_realtime._clamp_orientation`` 同构）。
        """
        limit = self.max_wrist_joint_step_deg
        joints = self.wrist[side]
        if limit <= 0.0 or not joints:
            return solution
        step = radians(limit)
        previous = self.last_commanded.get(side)
        if previous is None:
            # 第一次：以当前实测角为起点，免得第一帧就把解整个削一遍。
            previous = self.joint_values(side)
        limited = list(solution)
        changed = []
        for index, name in joints:
            position = self.position_of[index]
            before = float(previous.get(name, limited[position]))
            wanted = float(limited[position])
            after = min(before + step, max(before - step, wanted))
            if abs(after - wanted) > 1e-12:
                changed.append((index, after))
            limited[position] = after
        if changed:
            self.wrist_step_clamped += len(changed)
            for index, angle in changed:
                self.p.resetJointState(self.body, index, angle,
                                       physicsClientId=self.cid)
        self.last_commanded[side] = self._arm_values(side, limited)
        return limited

    def apply(self, side: str, values) -> None:
        """Write one side's arm angles: ``{joint name: angle}`` or a URDF-order sequence."""
        if side not in self.arm:
            raise ValueError(
                f"{side!r} is not a driven side of this adapter ({list(self.arm)})")
        if isinstance(values, dict):
            targets = [(index, float(values[name])) for index, name in self.arm[side]
                       if name in values]
        else:
            sequence = [float(value) for value in values]
            if len(sequence) != len(self.arm[side]):
                raise ValueError(
                    f"{self.robot_type}/{side}: got {len(sequence)} values for "
                    f"{len(self.arm[side])} arm joints")
            targets = [(index, value) for (index, _name), value
                       in zip(self.arm[side], sequence)]
        for index, value in targets:
            self.p.setJointMotorControl2(
                self.body, index, self.p.POSITION_CONTROL, targetPosition=value,
                force=self.arm_force, physicsClientId=self.cid)

    def measure(self, side: str) -> tuple:
        """Actual world ``(position, quaternion)`` of that side's hand mount link."""
        state = self.p.getLinkState(self.body, self.ee[side][0],
                                    computeForwardKinematics=True,
                                    physicsClientId=self.cid)
        return (tuple(float(value) for value in state[4]),
                tuple(float(value) for value in state[5]))

    def residual_mm(self, side: str, target_world=None) -> float:
        """Distance (mm) between the target this side was given and where it got to."""
        target = self.last_target_world.get(side) if target_world is None else target_world
        if target is None:
            raise ValueError(f"{side}: no target yet -- call solve() first")
        position, _orientation = self.measure(side)
        return 1000.0 * sum((position[axis] - float(target[axis])) ** 2
                            for axis in range(3)) ** 0.5

    def orientation_error_deg(self, side: str, target_quaternion=None) -> float:
        """Angle (deg) between the commanded orientation and the measured one."""
        target = (self.last_orientation.get(side) if target_quaternion is None
                  else target_quaternion)
        if target is None:
            return 0.0
        _position, measured = self.measure(side)
        difference = self.p.getDifferenceQuaternion(measured, target)
        return degrees(2.0 * acos(min(1.0, abs(float(difference[3])))))

    def joint_values(self, side: str) -> dict:
        """Current angle of every arm joint this adapter drives, by joint name."""
        return {name: float(self.p.getJointState(self.body, index,
                                                 physicsClientId=self.cid)[0])
                for index, name in self.arm[side]}

    def wrist_usage(self, side: str) -> dict:
        """腕关节在本侧行程里的相对位置：``{joint: {"usage": 0..1, "at_limit": bool}}``。

        1.0 = 顶在 URDF 上限，0.0 = 顶在下限，0.5 = 正中；区间两端的 ``1 - WRIST_LIMIT_USAGE``
        以内算「贴限位」（见模块顶这个常量的现场原因）。

        只有腕关节（``self.wrist``，即 ``orientation_scope="wrist"`` 放开的那些）：
        ``orientation_scope="wrist"`` 之后朝向就只由它们兑现，所以「转不过去」的物理上限
        只能出在这里。腕集合为空（这台机器人的臂结构测不出腕关节）时退回整条臂 —— 那种
        情况下姿态误差是整条链在摊，卡住的可能是任何一个关节。

        报告落点：``ArmSceneDriver.summary()["wrist_usage"]``。纯读，不动任何关节。
        """
        values = self.joint_values(side)
        joints = self.wrist[side] or self.arm[side]
        usage = {}
        for index, name in joints:
            position = self.position_of[index]
            low = float(self.limits["lower"][position])
            high = float(self.limits["upper"][position])
            span = high - low
            if span <= 1e-9:
                # 连续关节被 ``_joint_limits`` 放宽成一整圈以外的怪限位：量不出比例，如实记 0.5。
                usage[name] = {"usage": 0.5, "at_limit": False}
                continue
            fraction = (values[name] - low) / span
            usage[name] = {"usage": round(min(1.0, max(0.0, fraction)), 3),
                           "at_limit": bool(fraction >= WRIST_LIMIT_USAGE
                                            or fraction <= 1.0 - WRIST_LIMIT_USAGE)}
        return usage

    def orientation_joints(self, side: str) -> list:
        """``orientation_scope="wrist"`` 在这一侧会放开的关节名（空 = 没有腕关节名）。

        只做给报告 / 启动横幅用：``solve`` 内部直接用 ``self.wrist[side]`` 的索引。
        """
        return [name for _index, name in self.wrist[side]]

    def describe(self) -> dict:
        """JSON-able summary of what this adapter drives (for reports / --list)."""
        return {
            "robot": self.robot_type,
            "ik_mode": self.ik_mode,
            #: 姿态那一遍谁去吸收朝向误差（``"wrist"`` = 只转腕，``"arm"`` = 历史行为）。
            "orientation_scope": self.orientation_scope,
            #: 腕链关节每帧的步长上限（度，0 = 关）与本场被削掉的关节次数，见
            #: ``MAX_WRIST_JOINT_STEP_DEG`` / ``_limit_wrist_step``。
            "max_wrist_joint_step_deg": round(self.max_wrist_joint_step_deg, 3),
            "wrist_step_clamped": self.wrist_step_clamped,
            #: ``orientation_scope="wrist"`` 放开的那几个关节（空 = 该机型没有腕关节名，
            #: 于是退回历史行为）。
            "orientation_joints": {side: [name for _index, name in entries]
                                   for side, entries in self.wrist.items()},
            "rest_poses": self.rest_poses,
            "arm_force": self.arm_force,
            "driven_joints": len(self.driven),
            "metric_scale": self.profile.metric_scale,
            "metric_offset": list(self.profile.metric_offset),
            "end_effector": {side: {"index": index, "link": link}
                             for side, (index, link) in self.ee.items()},
            "hand_base": {side: {"index": index, "link": link}
                          for side, (index, link) in self.hand_base.items()},
            "hand_frame_local": {
                side: (None if frame is None else
                       [[round(float(value), 6) for value in row] for row in frame])
                for side, frame in self.hand_frame_local.items()},
            "arm_joints": {side: [name for _index, name in entries]
                           for side, entries in self.arm.items()},
            #: 「肘跟手」量到的肘关节、斜率与加载姿势下的夹角（``posture_from_bend`` 用；
            #: ``bend_slope=0`` = 量不到，那一侧如实退回历史行为）。
            "elbow_posture": {side: {
                "joint": name, "bend_slope": round(float(slope), 3),
                "bend_at_hold_deg": None if bend is None else round(float(bend), 2)}
                for side, (name, slope, bend) in self.elbow_posture.items()},
            #: 加载姿势被弯到反面的肘摆正了吗（``_level_elbow_pose``）：只列真正发生过的侧，
            #: 键是"改没改"，值是"改前/改后"的关节角、弯角与前臂朝向（现场核对用）。
            "elbow_pose_fix": {side: fix for side, fix in self.elbow_pose_fix.items()
                               if fix is not None},
            "limits_from_urdf": True,
        }



