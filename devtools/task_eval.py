"""任务级评估（批次 2）：把 30 个任务的场景摆成「手臂够得着、物体不乱飞」，再逐 trial 记成功与耗时。

为什么需要这个文件（批次 1 的结论）
------------------------------------
``devtools/audit_tasks.py`` 已经证明：baseline 的场景**不能直接测**。除了判据本身的问题，
还有一个几何根因 —— 30 个任务全都把物体**中心**摆在台面高度 z=0.42：

* ``load_cylinder(..., height=h)`` 的 ``h`` 在 PyBullet 里是**全高**，物体中心在台面上
  -> 底部陷进台面 h/2（如 ``pen`` 陷 0.06 m、``bottle`` 0.06 m、``drawer`` 0.14 m、``cabinet`` 0.37 m）；
* 物理一放手就把它们弹出来，2.5 s 内自漂 0.10-1.20 m（实测 ``drawer`` 被弹飞 1.20 m）；
* 且台面在 z=0.42，而 H1-2 肩在 z=1.43、臂长只有 0.58 m -> 57 个可搬物体 **0 个够得着**。

所以本文件做三件事（都不改 ``src/teleoperation/**``）：

1. **场景层**：把整幕（含桌子）平移到手臂够得着的地方（按机器人 FK 算，见 ``solve_shift``），
   给台面加一根落地支撑（看起来像高台，不再是悬空板），把每个物体**抬到台面上**，
   再按 AABB 把互相嵌入的物体分开（"上面那个放到下面那个顶上"，其余沿最小嵌入轴推开），
   最后空转 ``SETTLE_STEPS`` 步验一次稳定性。逐条写进 report。
2. **trial runner**：``env.reset()`` -> 场景层 -> 逐帧推进（物理步 = 1/240 s，**自己算仿真时间**，
   不用 baseline 的 ``time.time()`` 超时）-> 每帧 ``task.check_success()``，
   成功即记 completion time；每个 trial 落一条 JSON。
3. **``--verify``**：把 30 个任务都过一遍场景层，打印 稳定/无假成功/判据可触发/在可达圈内 四列，
   这是批次 2 的验收证据（批次 1 的同一把尺子，只是先摆场景再量）。

已知不可修的判据（不计入成功率）
--------------------------------------
``liftmug`` / ``opendrawer`` / ``openmicrowave`` 的阈值比自己物体的半宽还小，**贴着就已经成立**，
所以 reset 时判据为真；``drawerbook`` 用 ``SCENE_OPS`` 把抽屉换成薄面板后可以触发。

实测（2026-11-09，``--verify --robot all``）：**72/90 格可评测**（3 台机器人 x 30 任务，
每台 24 个 OK），30 个任务全部稳定（最大漂移 0.094 m）、10 个代表任务全部 OK；
其余 18 格 = 3 个 ``criteria_invalid`` + 2 个 ``criteria_absolute`` + 1 个 ``scene_unsupported``
（每个机器人各 6 个，见 ``docs/task-evaluation.md`` §4.3 / §4.5）。

用法::

    # 批次 2 验收：30 个任务过场景层，看四列
    E:\\python3.11.7\\python.exe devtools\\task_eval.py --verify

    # 空转 3 个 trial（验证判据不会自己变真），落 JSON
    E:\\python3.11.7\\python.exe devtools\\task_eval.py --task pushcube --trials 3 --policy idle

    # 用假动作驱动（验证动作能真的送进机器人、判据不误触）
    E:\\python3.11.7\\python.exe devtools\\task_eval.py --task pushcube --trials 1 --policy dummy

    # 回放现成的原生动作文件（契约 H）
    E:\\python3.11.7\\python.exe devtools\\task_eval.py --policy replay --actions datasets\\actions\\x.h5

    # 摄像头实时驱动（现场用：右手举到胸前 -> 机器人右臂跟；先站好 1.5 s 做中性标定）
    E:\\python3.11.7\\python.exe devtools\\task_eval.py --task pushcube --policy camera ^
        --side right --max-wall-s 40 --render

退出码：0 = 全部 trial 按预期（有成功或空转时 0 成功都可以，看 ``--expect``）；1 = 有一项检查失败
（假成功 / 场景不 statble / 判据被场景层破坏）；2 = 工具自身异常（任务名写错、连不上 PyBullet）。

范围声明
--------
* 只读 baseline：场景改动全部发生在**运行时**的 base pose / 新建的支撑体上，不写任何任务代码；
* 判据没有改：``CRITERIA_INVALID`` 只是**标记**，工具不会去"修"判据；
* 场景层会改变任务的初始摆法（这是它存在的理由），改动逐条写在 report 的 ``scene`` 段里，
  对外报数时必须一并给出（见 ``docs/task-evaluation.md`` §4 的偏差表）。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pybullet as p

ROOT = Path(__file__).resolve().parents[1]
DEVTOOLS = Path(__file__).resolve().parent
for extra in (ROOT / "src", DEVTOOLS):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import audit_tasks as audit  # noqa: E402  量具复用：fresh / poses / set_pose / link_points / ORACLE

ROBOTS = audit.ROBOTS
TABLE_KEY = audit.TABLE_KEY
DT = 1.0 / 240.0
ARM_TRACKING_RECOVERY_FRAMES = 8
ARM_TRACKING_RECOVERY_STEP_M = 0.01
ARM_SOLUTION_REJECT_MM = 100.0
BALL_COLLISION_PADDING_M = 0.003
BALL_TABLE_EDGE_MARGIN_M = 0.12
POTTOMATO_POT_CAMERA_XY_M = (0.5013, 0.1891)
POTTOMATO_POT_HALF_HEIGHT_M = 0.06
POTTRAY_TRAY_CAMERA_XY_M = (0.5013, 0.1891)
POTTRAY_TRAY_HALF_HEIGHT_M = 0.01
POTTOMATO_GR1_TOMATO_CAMERA_XY_M = (0.325, -0.025)
TASK05_OBJECT_LATERAL_FRICTION = 2.0
TASK05_OBJECT_SPINNING_FRICTION = 0.03
TASK05_OBJECT_ROLLING_FRICTION = 0.12
TASK05_OBJECT_LINEAR_DAMPING = 0.30
TASK05_OBJECT_ANGULAR_DAMPING = 1.00
TASK05_CONTAINER_LATERAL_FRICTION = 1.2
MEASURED_BALL_CAGE_POSE = (
    1.251770, 1.103450, 0.955700, 1.418860, 1.467590, 0.400000)
MEASURED_BALL_CAGE_CENTER = (
    -0.037160, -0.118870, 0.012710)
BALL_LIFT_SLOW_STEP_M = 0.001
BALL_LIFT_CLEARANCE_M = 0.030
BALL_FORCE_CLOSURE_MOMENT_M = 0.030
BALL_CONTACT_FRICTION_COEFFICIENT = 0.75
BALL_CONTACT_SLIP_MARGIN = 0.78
BALL_CONTACT_MIN_FORCE_N = 1.5
BALL_CONTACT_TARGET_FORCE_N = 3.0
BALL_CONTACT_MAX_FORCE_N = 6.0
BALL_CONTACT_APPROACH_STEP_RAD = 0.002
BALL_CONTACT_PRELOAD_STEP_RAD = 0.0005
BALL_CONTACT_BACKOFF_STEP_RAD = 0.002
BALL_CONTACT_DEPTH_BACKOFF_STEP_RAD = 0.004
BALL_CONTACT_DEPTH_LIMIT_M = 0.001
#: 「这根手指确实压在物体上」的证据深度（米）：只用于 cube 的 thumb+index 判据，
#: 不用于锚点。夹紧时接触常压进几毫米，用 1 mm 的锚点闸门当证据会让「夹住了却不焊」。
GRASP_SUPPORT_DEPTH_M = 0.008
#: 焊接触发的**锚点**允许的压入深度（米）：球沿用 1 mm（球会压扁、太深就是穿模），
#: 方块/杯子给 4 mm —— 600 N 指力下真实夹住常压进几毫米，1 mm 会漏掉一半的抓取。
GRASP_ANCHOR_DEPTH_M = {"cube": 0.006, "cup": 0.004, "ball": 0.0025}
#: cube 焊接是否要求「拇指和食指都真的压在物体上」（判据见 ``support_names``）。
#: 关掉 = 回到旧行为：只要同名接触里有 thumb+index 就焊（一根指尖搭着也会吸住）。
#: 现场若觉得「很难夹住」，把这一个开关关掉即可，不用改逻辑。
CUBE_REQUIRE_BOTH_FINGERS = True


def anchor_depth_limit_m(key) -> float:
    """这一类物体允许的锚点压入深度（米）；没列出的沿用球的 1 mm。"""
    return float(GRASP_ANCHOR_DEPTH_M.get(str(key), BALL_CONTACT_DEPTH_LIMIT_M))
BALL_CONTACT_FORCE_FILTER_ALPHA = 0.18
BALL_CONTACT_FORCE_DECAY = 0.82
BALL_CONTACT_SERVO_DECIMATION = 1
BALL_CONTACT_ENGAGE_HOLD_UPDATES = 8
BALL_CONTACT_MOTOR_FORCE_N = 6.0
BALL_RING_MOTOR_FORCE_N = 2.0
BALL_GRASP_WELD_CONFIRM_STEPS = 6
#: 小球三指捏住后的稳定帧数（比上面的通用值少：3 cm 的小球会被手指挤走）。
BALL_GRASP_CONTACT_CONFIRM_STEPS = 3
#: 方块焊接前的连续稳定接触帧数（比球少：方块夹住后会被两个平垫挤出去）。
CUBE_GRASP_WELD_CONFIRM_STEPS = 3
BALL_GRASP_ANCHOR_DRIFT_M = 0.006
RELEASED_COLLISION_HOLD_STEPS = 48
BALL_PINKY_MOTOR_FORCE_N = 3.0
BALL_RING_CURL_FRACTION = 0.25
HAND_LINK_PHYSICAL_MASS_KG = 0.03
# Backward-compatible name used by older probes.
BALL_HAND_LINK_MASS_KG = HAND_LINK_PHYSICAL_MASS_KG
CUP_VISIBLE_RADIUS_M = 0.04
CUP_VISIBLE_LENGTH_M = 0.10
CUP_COLLISION_PADDING_M = 0.003
BALL_GRASP_SETTLE_FRAMES = 16
BALL_CLOSURE_CONFIRM_FRAMES = 3
BALL_THUMB_OPPOSITION_YAW = 1.25
BALL_THUMB_OPPOSITION_PITCH = 0.40
BALL_THUMB_MIN_OPPOSITION_YAW = 1.10
BALL_THUMB_MIN_OPPOSITION_PITCH = 0.32
BALL_CAPTURE_ENTRY_TOLERANCE_M = 0.060
BALL_GRASP_CENTER_TOLERANCE_M = 0.015
BALL_GRASP_ALIGNMENT_STEP_M = 0.005
BALL_PREGRASP_ALIGNMENT_DISTANCE_M = 0.250
BALL_NEAR_WRIST_STEP_M = 0.004
BALL_CAPTURE_LATCH_FRAMES = 90
HAND_COLLISION_MARGIN_M = 0.001
HAND_CCD_RADIUS_M = 0.003
# Distinguishes "read the next frame from the source" from a legitimate empty
# temporal window supplied by a shared dual-side camera owner.
_FRAME_UNSET = object()
#: 落地支撑（bench）在 x 上的起点（米）：桌子可能伸到机器人胸前，支撑要留在腿前
BENCH_MIN_X = 0.18
#: 空转多少步算"稳"（600 步 = 2.5 s，与 audit 默认一致）
SETTLE_STEPS = 600
#: 一次 trial 最多跑多少仿真秒（论文没人给它无限时间）
DEFAULT_MAX_SIM_S = 60.0
SUCCESS_HOLD_STEPS = 120
SUCCESS_TABLE_MARGIN_M = 0.08
#: GUI 相机记忆：用户拖到合适视角后写回 F 盘，下一次同机器人直接恢复。
CAMERA_VIEW_SCHEMA = "task_eval_gui_camera_v1"
DEFAULT_CAMERA = {
    "yaw": 45.0,
    "pitch": -18.0,
    "distance": 2.2,
    "target_offset_from_robot_base_m": [0.35, 0.0, 0.25],
}
#: 论文 Table 1 里被拿去做量化对比的 10 个代表任务
DEFAULT_TASKS = ("pushcube", "pickcube", "pickplacecube", "uprearcup", "balltrashcan",
                 "ballmug", "ballbimanual", "potbimanual", "pottomatoplate",
                 "penbrushpot")
CUBE_GRASP_TASKS = frozenset(("pushcube", "pickcube", "pickplacecube"))
CONTACT_WELD_OBJECTS = frozenset(("ball", "cube", "cup"))
# Generic objects may only weld to the actual fingers or palm surface.  Wrist
# and forearm contacts remain useful contact feedback, but are not grasp
# anchors.
GENERIC_GRASP_HAND_MIN_PRIORITY = 3
#: 手部 link 名里的手指词根（三台机器人共用；g1 是 ``right_hand_index_1_link`` 这种）。
FINGER_WORDS = ("thumb", "index", "middle", "ring", "pinky")
#: g1 的数字后缀按「离掌根多远」读：0 = 根部、1 = 中间、2（及更大）= 指尖。
#: 见 ``hand_link_segment``：只按 distal/intermediate/proximal 词根判断的话，g1 的
#: 手指一个都认不出来，抓取时会把 G1 整只手的碰撞对物体全部关掉（手指穿过方块）。
G1_SEGMENT_BY_INDEX = {0: "proximal", 1: "intermediate", 2: "distal"}
WELD_TASKS_WITHOUT_CONTACT_GRIP = CUBE_GRASP_TASKS | {"uprearcup"}
CUP_WELD_RELEASE_CONFIRM_STEPS = 120
CUP_WELD_OPEN_STREAK_FRAMES = 4
#: 判据在 reset 时就成立（阈值 <= 物体半宽），成功率只能是 100%，不能计入。
#: The originally listed liftmug / opendrawer / openmicrowave cases were fixed
#: by using seated-pose thresholds and non-overlapping closed geometry.
CRITERIA_INVALID = {}
#: 场景层里对**单个任务**的额外摆法（op 语义见 apply_scene_ops）。
#: 只在"通用阶梯救不了"的地方写，写一条就要在 docs/task-evaluation.md 里留一句为什么。
SCENE_OPS = {
    # PushCube's authored 6 cm cube exceeds the native thumb/index pinch
    # envelope, especially across its 8.5 cm diagonal.  Use the same 4 cm cube
    # already validated by pickcube/pickplacecube.
    "pushcube": [("resize", "cube", (0.02, 0.02, 0.02))],
    # 抽屉的 box 半宽 0.14 比柜体半宽 0.15 还大，物理上必然和柜体互相嵌 -> 弹飞 1.2 m。
    # 改成"贴在柜面上的薄抽屉面板"：关上时 |dx| = 0.155 < 0.17（closedrawer / drawerbook 的阈值），
    # 拉开 3 cm 以上就 > 0.17，判据仍然有意义；opendrawer 的阈值 0.12 小于柜体半宽，单独标 invalid。
    "closedrawer": [("resize", "drawer", (0.015, 0.18, 0.1)),
                    ("place", "drawer", (0.62, 0.3, None))],
    "drawerbook": [("resize", "drawer", (0.015, 0.18, 0.1)),
                   ("place", "drawer", (0.555, 0.3, None))],
    # The task itself now uses the same thin panel and a 0.19 m open threshold.
    "opendrawer": [("resize", "drawer", (0.015, 0.18, 0.1)),
                   ("place", "drawer", (0.565, 0.3, None))],
}
#: 判据里写死了**世界坐标 z**、且**改场景也救不回来**的任务。场景层抬台面后这些判据要么恒真，
#: 要么永远不成立（breadtoaster / rotatehearth 要求按到 0.43 以下 = 按进台面里）。
#: **不是场景层能修的** —— 判据得改成"相对初始位姿"，这是交给任务作者的问题清单
#: （docs/task-evaluation.md §4.5）。
CRITERIA_ABSOLUTE_Z = {}
#: 判据本身要求"物体在容器里"，而容器是**实心** primitive —— 场景层摆不出来。
SCENE_UNSUPPORTED = {}
#: Pairs whose AABB overlap is intentional because one object is inside a
#: hollow container.  The generic separation pass must not eject the content.
SCENE_CONTAINERS = {
    "pottomatoout": {("pot", "tomato")},
}
#: Separate task bodies that form one rigid assembly during scene setup.  The
#: generic overlap resolver and gravity must not detach a pot from its handles.
SCENE_RIGID_PAIRS = {
    "potbimanual": (("pot", "handle_l"), ("pot", "handle_r")),
}
# Manipulated objects in the first ten G1 FFG tasks. The table and placement
# targets use their baseline poses.
G1_FFG_FORWARD_OBJECTS = {
    "pushcube": ("cube",),
    "pickcube": ("cube",),
    "pickplacecube": ("cube",),
    "uprearcup": ("cup",),
    "balltrashcan": ("ball",),
    "ballmug": ("ball",),
    "ballbimanual": ("ball",),
    "potbimanual": ("pot", "handle_l", "handle_r"),
    "pottomato": ("tomato",),
    "pottray": ("pot",),
}
G1_FFG_OBJECT_FORWARD_M = 0.20
#: 判据里写死绝对 z、但任务本身还能救的：改用"把机器人降到作业高度"（桌面保持作者写的
#: 0.42 m），这样判据的原意不变。``rotatehearth`` / ``breadtoaster`` 不在这里 ——
#: 它们要求把旋钮/按钮按到桌面以下（按进台面里），降机器人也救不了。
SCENE_MODE = {}
#: Per-task camera workspaces.  Height and robot drop stay equal to the shared
#: cube workspace; a task may only extend its support surface when needed.
#:
#: 2026-12-06 现场：``uprearcup`` 原来单独把台面定在 1.114 m（比 01/02/03 的
#: 「肩下 0.18 m」高 18 cm），现场反馈「测试 4 的桌子比 123 高很多，参数要一致」。
#: 相机布局走 ``_layout_for_arm`` 之后不需要这份特例：删掉就回到方块任务同一条规则
#: ——台面顶 = 肩 - 0.18 m、近沿 x = 0.29 m、前伸 0.38 m。
CAMERA_WORKSPACE_PROFILES = {}
#: 这些 verdict 是"已定性、已交回任务作者"的排除项，不算"不可评测"（退出码不受影响）
EXCLUDED_VERDICTS = ("CRITERIA_INVALID", "CRITERIA_ABSOLUTE", "SCENE_UNSUPPORTED")
# ---------------------------------------------------------------------------
# 基础操作：位姿 / AABB / 质量（全部走 base pose，不推进物理）
# ---------------------------------------------------------------------------
def aabb(client: int, body: int):
    lo, hi = p.getAABB(body, physicsClientId=client)
    return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)


def body_pose(client: int, body: int):
    pos, orn = p.getBasePositionAndOrientation(body, physicsClientId=client)
    return np.asarray(pos, dtype=float), np.asarray(orn, dtype=float)


def camera_view_path_for(robot: str) -> Path:
    return ROOT / "outputs" / "task_eval" / ("camera_view_%s.json" % robot)


def _robot_base(env):
    position, _orientation = p.getBasePositionAndOrientation(
        env.robot_id, physicsClientId=env.client)
    return np.asarray(position, dtype=np.float64)


def apply_camera_view(env, robot: str, path: Path = None) -> dict:
    """Restore this robot's last GUI camera, or a sensible first-run view."""
    if not getattr(env, "_render", False):
        return {}
    path = Path(path) if path is not None else camera_view_path_for(robot)
    payload = None
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (payload.get("schema") != CAMERA_VIEW_SCHEMA
                    or payload.get("robot") != robot):
                payload = None
        except (OSError, ValueError, TypeError):
            payload = None
    if payload is None:
        payload = dict(DEFAULT_CAMERA)
        source = "default"
    else:
        source = str(path)
    try:
        yaw = float(payload["yaw"])
        pitch = float(np.clip(float(payload["pitch"]), -89.0, 89.0))
        distance = float(np.clip(float(payload["distance"]), 0.3, 5.0))
        offset = np.asarray(
            payload["target_offset_from_robot_base_m"], dtype=np.float64)
        if offset.shape != (3,) or not np.isfinite(
                [yaw, pitch, distance, *offset]).all():
            raise ValueError
    except (KeyError, TypeError, ValueError):
        payload = dict(DEFAULT_CAMERA)
        source = "default"
        yaw, pitch, distance = 45.0, -18.0, 2.2
        offset = np.asarray(
            payload["target_offset_from_robot_base_m"], dtype=np.float64)
    target = _robot_base(env) + offset
    p.resetDebugVisualizerCamera(
        cameraDistance=distance, cameraYaw=yaw, cameraPitch=pitch,
        cameraTargetPosition=target.tolist(), physicsClientId=env.client)
    print("[camera-view] %s: yaw=%.1f pitch=%.1f distance=%.2f target=%s"
          % (source, yaw, pitch, distance,
             [round(float(value), 3) for value in target]),
          flush=True)
    return {"source": source, "yaw": yaw, "pitch": pitch,
            "distance": distance,
            "target_offset_from_robot_base_m": offset.tolist()}


def save_camera_view(env, robot: str, path: Path = None) -> bool:
    """Persist a user-adjusted GUI camera; return whether it changed."""
    if (not getattr(env, "_render", False)
            or not p.isConnected(env.client)):
        return False
    try:
        view = p.getDebugVisualizerCamera(physicsClientId=env.client)
        yaw, pitch, distance = float(view[8]), float(view[9]), float(view[10])
        target = np.asarray(view[11], dtype=np.float64)
        base = _robot_base(env)
    except (IndexError, TypeError, ValueError, p.error):
        return False
    if not np.isfinite([yaw, pitch, distance, *target]).all():
        return False
    payload = {
        "schema": CAMERA_VIEW_SCHEMA,
        "robot": robot,
        "yaw": round(yaw, 4),
        "pitch": round(pitch, 4),
        "distance": round(distance, 4),
        "target_offset_from_robot_base_m": [
            round(float(value), 5) for value in target - base],
    }
    path = Path(path) if path is not None else camera_view_path_for(robot)
    try:
        old = path.read_text(encoding="utf-8") if path.is_file() else None
    except OSError:
        old = None
    encoded = json.dumps(payload, indent=2)
    if old == encoded:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded, encoding="utf-8")
    return True


def guard_table_target(point, bounds, clearance_m: float = 0.06,
                       margin_m: float = 0.05):
    """Keep a wrist target from being commanded into the table collider.

    The guard applies only when the target projects inside the table's x/y footprint.
    In front of the table it remains legal to move below the tabletop. Returns
    ``(guarded_point, was_guarded)``.
    """
    point = np.asarray(point, dtype=float)
    low, high = (np.asarray(value, dtype=float) for value in bounds)
    inside_xy = (low[0] - margin_m <= point[0] <= high[0] + margin_m
                 and low[1] - margin_m <= point[1] <= high[1] + margin_m)
    floor = float(high[2]) + max(0.0, float(clearance_m))
    if inside_xy and point[2] < floor:
        guarded = point.copy()
        guarded[2] = floor
        return guarded, True
    return point, False


def grasp_assist_excluded(task_name: str) -> frozenset:
    """Objects that must stay as targets instead of being latched as grasped."""
    if task_name == "pickplacecube":
        return frozenset(("plate",))
    if task_name == "pottray":
        return frozenset(("tray",))
    return frozenset()


def sphere_cage_applies(gesture, enabled, near_palm):
    """Only an explicit fist near the ball may select the sphere cage."""
    return bool(enabled) and gesture == "fist" and bool(near_palm)


def sphere_cage_distance_limit(center, clearance_m=0.05):
    """Allowed palm-to-ball distance based on the cage's actual centre."""
    return float(np.linalg.norm(np.asarray(center, dtype=np.float64))) + max(
        0.0, float(clearance_m))


def hold_fist_gesture(gesture, raw_closure, remaining, hold_frames=8,
                      min_closure=0.20):
    """Bridge brief classification dropouts while an actual fist remains closed."""
    remaining = max(0, int(remaining))
    closure = 0.0 if raw_closure is None else float(raw_closure)
    if gesture == "fist":
        return "fist", max(1, int(hold_frames))
    if remaining > 0 and closure >= float(min_closure):
        return "fist", remaining - 1
    return gesture, 0


def telemetry_json_default(value):
    """Convert NumPy scalars/arrays without dropping later telemetry frames."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def fist_target_strength(pinch_strength, raw_closure):
    """Map a detected fist to a proportional target instead of a binary snap."""
    confidence = min(1.0, max(0.0, float(pinch_strength)))
    closure = min(1.0, max(0.0, float(raw_closure or 0.0)))
    blended = 0.10 + 0.55 * confidence + 0.35 * closure
    if confidence >= 0.82 and closure >= 0.12:
        return min(1.0, max(0.88, blended))
    if confidence >= 0.70:
        return min(1.0, max(0.80, blended))
    return min(0.82, max(0.0, blended))


def grasp_intent_from_hand(pinch_finger, pinch_strength, raw_closure):
    """Recognize closure even when the ball occludes the gesture classifier."""
    closure = max(0.0, float(raw_closure or 0.0))
    strength = max(0.0, float(pinch_strength or 0.0))
    if pinch_finger in ("fist", "index", "middle"):
        return max(strength, closure) >= 0.35
    return pinch_finger is None and closure >= 0.35


def ball_grasp_intent_from_hand(pinch_finger, pinch_strength,
                                raw_closure, source):
    """Reject image-only false pinches when the fingers are actually open."""
    if (source == "image"
            and pinch_finger in ("index", "middle")
            and float(raw_closure or 0.0) < 0.30):
        return False
    return grasp_intent_from_hand(
        pinch_finger, pinch_strength, raw_closure)


def explicit_open_requested(pinch_finger, raw_closure):
    """An observed open hand, not a missing pinch label by itself."""
    return bool(
        pinch_finger is None
        and float(raw_closure or 0.0) <= 0.30)


def limit_pose_step(current, desired, max_step):
    """Move a Cartesian target toward ``desired`` by at most ``max_step``."""
    previous = np.asarray(current, dtype=np.float64)
    wanted = np.asarray(desired, dtype=np.float64)
    offset = wanted - previous
    distance = float(np.linalg.norm(offset))
    limit = max(0.0, float(max_step))
    if distance <= limit or distance <= 1e-12:
        return wanted.copy(), False
    return previous + offset * (limit / distance), True


def hand_frame_axis_error_deg(desired, actual) -> float:
    """Worst angular error between the three matching palm-frame axes."""
    if desired is None or actual is None:
        return 0.0
    desired = np.asarray(desired, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    if desired.shape != (3, 3) or actual.shape != (3, 3):
        return 0.0
    worst = 0.0
    for axis in range(3):
        dot = float(np.clip(desired[:, axis] @ actual[:, axis], -1.0, 1.0))
        worst = max(worst, float(np.degrees(np.arccos(dot))))
    return worst


def has_pinky_side_support(link_names):
    """Require the pinky knuckle to close the only side wall."""
    lowered = [str(name).lower() for name in link_names]
    return any(
        "pinky" in name
        and ("proximal" in name or "intermediate" in name)
        for name in lowered
    )


def has_thumb_opposition(link_names):
    """Require the thumb pad/middle link, not only the web-side proximal link."""
    lowered = [str(name).lower() for name in link_names]
    return any(
        "thumb" in name
        and ("distal" in name or "intermediate" in name)
        for name in lowered)


def ball_grasp_assist_contact_ready(link_names, two_finger_ok=True) -> bool:
    """Require a thumb/index pinch (three-point clamp if the hand can do it).

    2026-12-06 现场：操作者只用拇指+食指捏 3 cm 的小球，原来要求
    ``thumb+index+middle`` 三点同时接触，于是「捏住了却始终不焊」（那场 attach 0、
    contact_grip 5 次）。两根手指捏住小球是合理抓取，`two_finger_ok` 允许这种抓法；
    真有三指同时接触时依然按三点判。
    """
    lowered = [str(name).lower() for name in link_names]
    groups = {
        finger for finger in ("thumb", "index", "middle")
        if any(finger in name for name in lowered)}
    if two_finger_ok and {"thumb", "index"} <= groups:
        # 两根手指也得是「指腹」级别的接触：近端（proximal）搭一下不算捏住。
        pads = [name for name in lowered
                if hand_link_segment(name) in ("distal", "intermediate")]
        if (any("thumb" in name for name in pads)
                and any("index" in name for name in pads)):
            return True
    return groups == {"thumb", "index", "middle"}


def ball_grasp_anchor_priority(link_name) -> int:
    """Prefer distal/intermediate finger links over wrist-side proximal links."""
    lower = str(link_name).lower()
    segment = hand_link_segment(link_name)
    primary = "index" in lower or "middle" in lower
    if primary and segment == "distal":
        return 5
    if primary and segment == "intermediate":
        return 4
    if "thumb" in lower and segment == "distal":
        return 3
    if "thumb" in lower and segment == "intermediate":
        return 2
    if primary:
        return 1
    return 0


def cup_grasp_contact_ready(link_names) -> bool:
    """Require the thumb plus at least two other fingers for a cup enclosure."""
    lowered = [str(name).lower() for name in link_names]
    groups = {
        finger for finger in ("thumb", "index", "middle", "ring", "pinky")
        if any(finger in name for name in lowered)}
    return "thumb" in groups and len(groups - {"thumb"}) >= 2


def cup_grasp_anchor_priority(link_name) -> int:
    """Prefer the palm surface, then thumb/finger pads, for a cup proxy weld."""
    lower = str(link_name).lower()
    if "hand_base" in lower or "hand_palm" in lower:
        return 7
    return ball_grasp_anchor_priority(link_name)


def weld_release_confirm_steps(object_key, configured_steps) -> int:
    """Require a brief sustained-open window before releasing a cup weld."""
    configured = max(1, int(configured_steps))
    return (max(configured, CUP_WELD_RELEASE_CONFIRM_STEPS)
            if str(object_key) == "cup" else configured)


def cup_weld_open_confirmed(hand_state) -> bool:
    """Require several camera frames of explicit open before cup release."""
    hand_state = hand_state or {}
    return bool(
        hand_state.get("valid")
        and hand_state.get("grasp_release_requested")
        and int(hand_state.get("open_hand_streak", 0))
        >= CUP_WELD_OPEN_STREAK_FRAMES)


def hand_link_segment(link_name) -> str:
    """Classify one hand link/joint as ``distal`` / ``intermediate`` / ``proximal`` / ``palm``.

    The three robots name their hand segments differently:

    * h1_2 / gr1_t2 -- words: ``R_index_proximal``, ``R_index_intermediate``,
      ``R_index_tip``, ``R_thumb_distal`` ...;
    * g1           -- numeric: ``right_hand_index_0_link`` (root) /
      ``right_hand_index_1_link`` (tip), ``right_hand_thumb_0_link`` ..
      ``right_hand_thumb_2_link`` (tip).

    Reading only the words left g1's fingers unclassified, which made every
    ``*_tip_link`` predicate below answer ``False``: the camera policy then filtered
    *all* of g1's hand links against the grasped object (``ball_tip_collision_links
    = 0``) and the fingers closed straight through the cube.  The digits are read as
    "how far from the palm": 0 = root, 1 = middle, 2+ = tip.
    """
    lower = str(link_name).lower()
    for word in ("distal", "intermediate", "proximal"):
        if word in lower:
            return word
    if "palm" in lower or "hand_base" in lower:
        return "palm"
    if any(finger in lower for finger in FINGER_WORDS):
        match = re.search(r"_(\d+)_(?:link|joint)$", lower)
        if match:
            return G1_SEGMENT_BY_INDEX.get(min(int(match.group(1)), 2), "distal")
    return ""


def hand_link_is_pad(link_name) -> bool:
    """Whether the link is a finger pad (distal or intermediate segment)."""
    return hand_link_segment(link_name) in ("distal", "intermediate")


def ball_tip_collision_link(link_name) -> bool:
    """Whether a robot link is a finger pad allowed to touch the ball."""
    lower = str(link_name).lower()
    primary = any(part in lower for part in FINGER_WORDS)
    thumb = "thumb" in lower
    return bool((primary or thumb) and hand_link_is_pad(link_name))


def ball_hand_collision_link(robot_type, link_name) -> bool:
    """Keep every GR1-T2 hand link physical; other hands use fingertip-only contact."""
    return str(robot_type) == "gr1_t2" or ball_tip_collision_link(link_name)


def arm_solution_acceptable(residual_mm) -> bool:
    """Reject an IK solution that cannot reach the requested wrist position."""
    return float(residual_mm) <= ARM_SOLUTION_REJECT_MM


def cube_two_finger_tip_link(link_name, robot_type="") -> bool:
    """Only the pads that pinch a cube may touch it during the proxy grasp.

    h1_2 / gr1_t2 pinch with thumb + index.  g1's hand has no ring/pinky: its two jaws
    are index and middle, so the middle pad is physical there as well -- otherwise the
    cube passes through the jaw that is not in the filter.
    """
    lower = str(link_name).lower()
    pads = ("thumb", "index", "middle") if str(robot_type) == "g1" else ("thumb", "index")
    return bool(any(part in lower for part in pads) and hand_link_is_pad(link_name))


def contact_link_side(link_name):
    lowered = str(link_name).lower()
    if lowered.startswith("l_") or lowered.startswith("left_"):
        return "left"
    if lowered.startswith("r_") or lowered.startswith("right_"):
        return "right"
    return None


def grasp_contact_link_priority(link_name) -> int:
    lowered = str(link_name).lower()
    is_finger = any(part in lowered for part in FINGER_WORDS)
    segment = hand_link_segment(link_name)
    if is_finger and segment in ("distal", "intermediate"):
        return 5
    if is_finger and segment == "proximal":
        return 4
    if "palm" in lowered and "base" not in lowered:
        return 3
    return 0


def grasp_min_link_priority(task_name, key) -> int:
    """Task 10 may use any same-side arm link; other grasps use finger/palm."""
    if task_name == "pottray" and key == "pot":
        return 0
    return GENERIC_GRASP_HAND_MIN_PRIORITY


def grasp_anchor_link_valid(link_name, task_name=None) -> bool:
    """Finger/palm anchors are generic; Task 10's pot also accepts arm links."""
    if task_name == "pottray":
        return contact_link_side(link_name) is not None
    return grasp_contact_link_priority(link_name) >= (
        GENERIC_GRASP_HAND_MIN_PRIORITY)


def fast_grasp_confirm_steps(task_name, key, default_steps):
    """Small round objects and Task 10's pot latch before contact bounces."""
    if key == "cube":
        # 方块夹住的一瞬间就会从两个平垫之间被挤出去：3 帧（约 0.15 s）就焊，
        # 别等 6 帧（0.3 s）——现场「很容易把物体弹开」就是等太久被挤走了。
        return CUBE_GRASP_WELD_CONFIRM_STEPS
    if key in CONTACT_WELD_OBJECTS or key == "tomato":
        return BALL_GRASP_WELD_CONFIRM_STEPS
    if task_name == "pottray" and key == "pot":
        return BALL_GRASP_WELD_CONFIRM_STEPS
    return max(1, int(default_steps))


def two_finger_grasp_contact_ready(link_names) -> bool:
    """Require a thumb/index pinch before the cube proxy weld."""
    lowered = [str(name).lower() for name in link_names]
    has_thumb = any("thumb" in name for name in lowered)
    has_index = any("index" in name for name in lowered)
    return bool(has_thumb and has_index)


def thumb_opposition_pose_ready(yaw, pitch) -> bool:
    """Whether the thumb has crossed out of the web-side approach."""
    return bool(
        float(yaw) >= BALL_THUMB_MIN_OPPOSITION_YAW
        and float(pitch) >= BALL_THUMB_MIN_OPPOSITION_PITCH)


def contact_wrench_force_closure(contact_points, object_position,
                                 friction_coefficient=1.0,
                                 moment_scale_m=0.03) -> bool:
    """Whether contact/friction wrenches can balance an arbitrary external load.

    This is the friction-cone/convex-hull criterion used by recent dexterous
    grasp datasets: build six boundary directions around each contact normal,
    convert ``[force, torque]`` to a 6-D wrench, and test whether the non-negative
    convex cone contains the origin.  It is a diagnostic only; no constraint is
    added to the hand or object.
    """
    wrenches = []
    center = np.asarray(object_position, dtype=np.float64)
    moment_scale = max(1e-6, float(moment_scale_m))
    for contact in contact_points:
        if len(contact) < 9:
            continue
        normal_force = float(contact[9])
        if normal_force <= 1e-6:
            continue
        point = np.asarray(contact[6], dtype=np.float64)
        # PyBullet's contactNormalOnB points from body B (the object) toward
        # body A (the robot hand).  The force exerted by the hand on the object
        # is therefore -normal; using the raw vector tests the wrong cone and
        # rejects real enclosing contacts.
        normal = -np.asarray(contact[7], dtype=np.float64)
        norm = float(np.linalg.norm(normal))
        if norm <= 1e-9:
            continue
        normal /= norm
        # ``contact[10]`` is the measured tangential force magnitude, not the
        # Coulomb coefficient.  Treating a force (often several newtons) as a
        # coefficient made almost every noisy contact appear force-closed.
        friction = max(0.0, float(friction_coefficient))
        reference = (
            np.array([0.0, 0.0, 1.0])
            if abs(float(normal[2])) < 0.9
            else np.array([1.0, 0.0, 0.0]))
        tangent = np.cross(normal, reference)
        tangent /= max(float(np.linalg.norm(tangent)), 1e-12)
        bitangent = np.cross(normal, tangent)
        radius = point - center
        for angle in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False):
            force = (
                normal
                + friction * (
                    np.cos(angle) * tangent
                    + np.sin(angle) * bitangent))
            force /= max(float(np.linalg.norm(force)), 1e-12)
            wrench = np.concatenate((
                force,
                np.cross(radius, force) / moment_scale))
            wrenches.append(wrench)
    if len(wrenches) < 6:
        return False
    matrix = np.asarray(wrenches, dtype=np.float64).T
    if np.linalg.matrix_rank(matrix) < 6:
        return False
    try:
        from scipy.optimize import linprog
    except ImportError:
        return False
    count = matrix.shape[1]
    constraints = np.vstack((matrix, np.ones((1, count))))
    target = np.zeros(7, dtype=np.float64)
    target[-1] = 1.0
    result = linprog(
        np.zeros(count, dtype=np.float64),
        A_eq=constraints, b_eq=target,
        bounds=(0.0, None), method="highs")
    return bool(result.success)


def contact_servo_target(previous, desired, contact_force,
                         *, target_force=BALL_CONTACT_TARGET_FORCE_N,
                         max_force=BALL_CONTACT_MAX_FORCE_N,
                         approach_step=BALL_CONTACT_APPROACH_STEP_RAD,
                         preload_step=BALL_CONTACT_PRELOAD_STEP_RAD,
                         backoff_step=BALL_CONTACT_BACKOFF_STEP_RAD,
                         penetration_m=0.0,
                         penetration_limit_m=BALL_CONTACT_DEPTH_LIMIT_M,
                         depth_backoff_step=BALL_CONTACT_DEPTH_BACKOFF_STEP_RAD):
    """One bounded step of contact-aware finger closure.

    Before contact the target approaches the operator's requested closure at
    a finite rate.  With light contact it continues by a smaller preload step;
    inside the desired force band it holds.  Above the upper bound it backs off
    instead of driving a high-friction contact farther into the object.
    """
    prior = float(previous)
    wanted = float(desired)
    force = max(0.0, float(contact_force))
    direction = (
        1.0 if wanted > prior + 1e-9
        else -1.0 if wanted < prior - 1e-9
        else 0.0)
    if float(penetration_m) > float(penetration_limit_m):
        if direction == 0.0:
            return prior
        return prior - direction * max(0.0, float(depth_backoff_step))
    if direction == 0.0:
        return prior
    if force <= 0.05:
        step = max(0.0, float(approach_step))
    elif force < float(target_force):
        step = max(0.0, float(preload_step))
    elif force <= float(max_force):
        step = 0.0
    else:
        excess = min(4.0, (force - float(max_force))
                     / max(float(max_force), 1e-6))
        return prior - direction * max(0.0, float(backoff_step)) * (
            1.0 + excess)
    if step <= 0.0:
        return prior
    return prior + direction * min(step, abs(wanted - prior))


def contact_tangential_force(contact) -> float:
    """PyBullet stores two tangential force magnitudes at indices 10 and 12."""
    if len(contact) < 13:
        return 0.0
    return float(np.hypot(float(contact[10]), float(contact[12])))


def contact_slip_ratio(contact) -> float:
    """Tangential/normal ratio used as an early Coulomb-slip indicator."""
    if len(contact) < 13:
        return 0.0
    normal = max(0.0, float(contact[9]))
    if normal <= 1e-9:
        return 0.0
    return contact_tangential_force(contact) / normal


def contact_penetration_m(contact) -> float:
    """Positive penetration depth from PyBullet's signed contact distance."""
    if len(contact) < 9:
        return 0.0
    return max(0.0, -float(contact[8]))


def contact_grip_update_due(task_name, step_index, decimation):
    """Throttle contact feedback on ball tasks to avoid chattering."""
    if not str(task_name).startswith("ball"):
        return True
    return int(step_index) % max(1, int(decimation)) == 0


def contact_grip_object_allowed(task_name, object_key) -> bool:
    """Ball tasks may only contact-hold the ball, never nearby receptacles."""
    return not str(task_name).startswith("ball") or str(object_key) == "ball"


def filter_contact_force(previous, observed):
    """Low-pass contact force without the zero-contact chatter reset."""
    prior = max(0.0, float(previous))
    measured = max(0.0, float(observed))
    if measured <= 0.05:
        return BALL_CONTACT_FORCE_DECAY * prior
    alpha = BALL_CONTACT_FORCE_FILTER_ALPHA
    return (1.0 - alpha) * prior + alpha * measured


def ball_finger_motor_force(joint_name, hand_force):
    """Use compliant budgets for the non-primary ring and pinky fingers."""
    name = str(joint_name).lower()
    cap = float(hand_force)
    if "ring" in name:
        return min(cap, BALL_RING_MOTOR_FORCE_N)
    if "pinky" in name:
        return min(cap, BALL_PINKY_MOTOR_FORCE_N)
    return min(cap, BALL_CONTACT_MOTOR_FORCE_N)


def ball_ring_gentle_target(validated_targets):
    """Keep the ring lightly flexed instead of driving it into the ball."""
    values = [abs(float(value)) for value in validated_targets]
    return BALL_RING_CURL_FRACTION * max(values) if values else 0.0


def ball_enclosure_finger_assist(finger_name, *, needs_enclosure,
                                 assist_sidewalls, capture_active,
                                 pinch_active, has_contact,
                                 capture_centered):
    """Select precontact cage targets for the three gripping fingers."""
    if not needs_enclosure or not assist_sidewalls:
        return False
    finger_name = str(finger_name).lower()
    if finger_name == "thumb":
        return True
    if finger_name in ("index", "middle"):
        return bool(capture_active or pinch_active)
    if finger_name == "pinky":
        return bool(has_contact and (capture_active or capture_centered))
    return False


def ball_capture_hand_frame(current, locked, capture_hold):
    """Keep the palm orientation fixed while the finger cage closes."""
    if not capture_hold or locked is None:
        return current
    return np.asarray(locked, dtype=np.float64).copy()


def ball_capture_is_active(frame_index, until_frame):
    """Whether the ball-task capture latch is still inside its time window."""
    return int(frame_index) <= int(until_frame)


def ball_capture_entered(alignment_error_m, contact_count):
    """Enter capture before first touch, while the wrist closes the distance."""
    if alignment_error_m is None:
        return False
    error = float(alignment_error_m)
    if error <= BALL_GRASP_CENTER_TOLERANCE_M:
        return True
    return error <= BALL_CAPTURE_ENTRY_TOLERANCE_M


def ball_capture_target_position(current_ball_position, latched_position):
    """Use the ball pose from the capture instant as the wrist target."""
    if latched_position is not None:
        return np.asarray(latched_position, dtype=np.float64).copy()
    if current_ball_position is None:
        return None
    return np.asarray(current_ball_position, dtype=np.float64).copy()


def gravity_only_release_velocity(linear_velocity):
    """Discard weld-release impulses and keep only downward motion."""
    velocity = np.asarray(linear_velocity, dtype=np.float64)
    return np.array([0.0, 0.0, min(0.0, float(velocity[2]))],
                    dtype=np.float64)


def ball_thumb_gate_open(thumb_contact, thumb_pose_ready):
    """Open the finger gate from the shaped pose; contact is checked at closure."""
    return bool(thumb_pose_ready)


def latched_ball_thumb_gate(previous, capture_active,
                            thumb_contact, thumb_pose_ready):
    """Keep a valid opposition gate through contact-servo fluctuations."""
    if not capture_active:
        return False
    return bool(previous or ball_thumb_gate_open(
        thumb_contact, thumb_pose_ready))


def ball_thumb_capture_target(operator_target, validated_target,
                              capture_active):
    """Use the contact-validated thumb target while capture is active."""
    if capture_active and validated_target is not None:
        return float(validated_target)
    return float(operator_target)


def stabilize_hand_targets(previous, desired, raw_closure, gesture,
                           reference, *, deadband=0.008, max_step=0.125,
                           open_alpha=0.10, follow_alpha=0.25):
    """Low-pass and rate-limit Dex targets while keeping open hands open."""
    wanted = np.asarray(desired, dtype=np.float64).copy()
    if previous is None:
        return wanted
    prior = np.asarray(previous, dtype=np.float64).copy()
    if prior.shape != wanted.shape:
        return wanted
    closure = 0.0 if raw_closure is None else float(raw_closure)
    if gesture is None and closure < 0.12:
        wanted = prior + float(open_alpha) * (
            np.asarray(reference, dtype=np.float64) - prior)
    elif gesture is None:
        wanted = wanted
    delta = wanted - prior
    delta[np.abs(delta) < float(deadband)] = 0.0
    limit = float(max_step) * (4.0 if gesture is not None else 1.0)
    delta = np.clip(delta, -limit, limit)
    return prior + delta


class LandmarkStationaryGate:
    """Detect several consecutive near-static landmark frames."""

    def __init__(self, *, threshold=0.02, frames=3):
        self.threshold = max(0.0, float(threshold))
        self.frames = max(1, int(frames))
        self.previous = None
        self.streak = 0
        self.motion = None

    def reset(self):
        self.previous = None
        self.streak = 0
        self.motion = None

    def update(self, points):
        values = None if points is None else np.asarray(points, dtype=np.float64)
        if (values is None or values.ndim != 2 or values.shape[-1] != 3
                or len(values) < 2 or not np.isfinite(values).all()):
            self.reset()
            return False
        previous = self.previous
        self.previous = values.copy()
        if previous is None or previous.shape != values.shape:
            self.streak = 0
            self.motion = None
            return False
        pair_distances = [
            float(np.linalg.norm(values[index] - values[other]))
            for index in range(len(values))
            for other in range(index + 1, len(values))
        ]
        scale = float(np.median(pair_distances)) if pair_distances else 0.0
        if scale <= 1e-9:
            self.streak = 0
            self.motion = None
            return False
        self.motion = float(np.median(
            np.linalg.norm(values - previous, axis=1))) / scale
        if self.motion <= self.threshold:
            self.streak += 1
        else:
            self.streak = 0
        return self.streak >= self.frames


def apply_open_guard(positions, reference, joint_names, alpha):
    """Suppress false four-finger closure without overwriting the thumb."""
    result = np.asarray(positions, dtype=np.float64).copy()
    alpha = min(1.0, max(0.0, float(alpha)))
    for index, name in enumerate(joint_names):
        if "thumb" in name.lower():
            continue
        result[index] += alpha * (reference[index] - result[index])
    return result


def camera_workspace_profile(task_name: str) -> dict:
    return dict(CAMERA_WORKSPACE_PROFILES.get(task_name, {}))


def camera_objects_frozen(freeze_mode: str,
                          allow_gui_mouse_picking: bool) -> bool:
    """GUI dragging requires dynamic bodies; formal runs may freeze them."""
    return str(freeze_mode) == "on" and not bool(allow_gui_mouse_picking)


def clamp_horizontal_velocity(client: int, body: int,
                              max_linear_m_s: float = 0.30,
                              max_angular_rad_s: float = 1.5) -> bool:
    """Limit only explosive horizontal/angular contact velocity of a task object."""
    linear, angular = p.getBaseVelocity(body, physicsClientId=client)
    linear = np.asarray(linear, dtype=np.float64)
    angular = np.asarray(angular, dtype=np.float64)
    horizontal = float(np.linalg.norm(linear[:2]))
    spin = float(np.linalg.norm(angular))
    changed = False
    if horizontal > max_linear_m_s > 0.0:
        linear[:2] *= float(max_linear_m_s) / horizontal
        changed = True
    if spin > max_angular_rad_s > 0.0:
        angular *= float(max_angular_rad_s) / spin
        changed = True
    if changed:
        p.resetBaseVelocity(
            body, [float(value) for value in linear],
            [float(value) for value in angular],
            physicsClientId=client)
    return changed


def move_body(client: int, body: int, delta) -> np.ndarray:
    """按 delta 平移 base pose（不推进物理），返回新位置。"""
    pos, orn = body_pose(client, body)
    new = pos + np.asarray(delta, dtype=float)
    p.resetBasePositionAndOrientation(
        body, [float(v) for v in new], [float(v) for v in orn],
        physicsClientId=client)
    return new


def body_mass(client: int, body: int) -> float:
    return float(p.getDynamicsInfo(body, -1, physicsClientId=client)[0])


def add_sphere_collision_shell(client: int, body: int, padding_m: float = 0.005):
    """Rebuild a simple sphere with a slightly larger invisible collision hull.

    Bullet contact solvers may report a few millimetres of penetration under
    load. A collision hull slightly outside the visible sphere keeps the
    rendered finger mesh from crossing the rendered ball surface without
    adding any hand-object constraint or changing the ball's displayed size.
    """
    padding = max(0.0, float(padding_m))
    collision_shapes = p.getCollisionShapeData(
        body, -1, physicsClientId=client)
    spheres = [
        shape for shape in collision_shapes
        if int(shape[2]) == int(p.GEOM_SPHERE)
    ]
    if len(collision_shapes) != 1 or len(spheres) != 1:
        return None
    radius = float(np.asarray(spheres[0][3], dtype=np.float64).reshape(-1)[0])
    if not np.isfinite(radius) or radius <= 0.0 or padding <= 0.0:
        return None

    position, orientation = body_pose(client, body)
    linear, angular = p.getBaseVelocity(body, physicsClientId=client)
    dynamics = p.getDynamicsInfo(body, -1, physicsClientId=client)
    visual_data = p.getVisualShapeData(body, physicsClientId=client)
    visual = visual_data[0] if visual_data else None
    if visual is not None and int(visual[2]) == int(p.GEOM_SPHERE):
        visual_radius = float(
            np.asarray(visual[3], dtype=np.float64).reshape(-1)[0])
        visual_frame_position = list(visual[5])
        visual_frame_orientation = list(visual[6])
        rgba = list(visual[7])
    else:
        visual_radius = radius
        visual_frame_position = [0.0, 0.0, 0.0]
        visual_frame_orientation = [0.0, 0.0, 0.0, 1.0]
        rgba = [1.0, 0.2, 0.2, 1.0]

    collision = p.createCollisionShape(
        p.GEOM_SPHERE, radius=radius + padding,
        physicsClientId=client)
    new_visual = p.createVisualShape(
        p.GEOM_SPHERE, radius=visual_radius, rgbaColor=rgba,
        visualFramePosition=visual_frame_position,
        visualFrameOrientation=visual_frame_orientation,
        physicsClientId=client)
    replacement = p.createMultiBody(
        baseMass=float(dynamics[0]),
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=new_visual,
        basePosition=[float(value) for value in position],
        baseOrientation=[float(value) for value in orientation],
        physicsClientId=client)
    p.changeDynamics(
        replacement, -1,
        lateralFriction=float(dynamics[1]),
        restitution=float(dynamics[5]),
        linearDamping=float(dynamics[6]),
        angularDamping=float(dynamics[7]),
        contactStiffness=float(dynamics[8]),
        contactDamping=float(dynamics[9]),
        physicsClientId=client)
    p.resetBaseVelocity(
        replacement, linearVelocity=linear, angularVelocity=angular,
        physicsClientId=client)
    p.removeBody(body, physicsClientId=client)
    return {
        "body": int(replacement),
        "visible_radius_m": round(float(visual_radius), 6),
        "collision_radius_m": round(float(radius + padding), 6),
        "padding_m": round(float(padding), 6),
    }


def solve_shift(shoulder, points, reach, table_min_x=None, forward=0.66,
                target=0.80, clearance=0.24, margin=0.02, step=0.02) -> dict:
    """纯 numpy：算出"把物体挪到手臂够得着的地方"要平移多少。

    约束（都是实测踩出来的）
    ------------------------
    * 物体整体横移到肩前 ``forward * reach``（h1_2: 0.38 m），**不横移 y**（判据里有 |y| 绝对量）；
    * 抬到离肩 ``target * reach`` 的球面上（h1_2: 0.46 m），只抬不降 ——
      ``pickcube`` / ``potbimanual`` / ``uprearcup`` 的判据含 **绝对 z**（``z > 0.66`` 等），降了就永远不成立；
    * 桌子**单独**平移：近边留在肩前 ``clearance``，免得台面切进机器人本体
      （物体离桌沿还有 ~0.14 m，照样在桌面上）。

    返回 dict：``dx_obj`` / ``dz_obj`` / ``dx_table`` / ``farthest_m`` / ``inside`` / ``feasible``。
    """
    info = {"dx_obj": 0.0, "dy_obj": 0.0, "dz_obj": 0.0, "dx_table": 0.0,
            "farthest_m": None, "inside": None, "total": None,
            "reach_m": None if reach is None else round(float(reach), 4),
            "feasible": False}
    if table_min_x is not None:
        info["dx_table"] = round(float(clearance) - float(table_min_x), 4)
    if shoulder is None or reach is None or float(reach) <= 0.0 or not points:
        return info
    s = np.asarray(shoulder, dtype=float)
    pts = np.asarray(points, dtype=float)
    radius = float(reach)
    total = int(pts.shape[0])
    info["total"] = total
    base = np.linalg.norm(pts - s, axis=1)
    if float(base.max()) <= radius - margin:
        info.update({"farthest_m": round(float(base.max()), 4),
                     "inside": int((base <= radius).sum()), "feasible": True})
        return info
    centre = pts.mean(axis=0)
    limit = radius - margin
    preferred = float(s[0] + min(float(forward) * radius, 0.9 * limit) - centre[0])
    # 先按"质心放肩前 forward*reach"，不行就左右挪 dx：plateoven 的烤箱+门+盘子横向
    # 铺开 0.4 m，质心对准肩时门还在圈外（实测 0.597 > 0.533），整体再往怀里拉 0.1 m 就够。
    candidates = [preferred]
    for order in range(1, 46):
        candidates.append(preferred - order * step)
        candidates.append(preferred + order * step)
    chosen = None
    for dx in candidates:
        horizontal = np.hypot(pts[:, 0] + dx - s[0], pts[:, 1] - s[1])
        if float(horizontal.max()) >= limit:
            continue
        allowed = np.sqrt(limit * limit - horizontal * horizontal)
        low = float((s[2] - allowed - pts[:, 2]).max())
        high = float((s[2] + allowed - pts[:, 2]).min())
        if low > high:
            continue
        dz = max(0.0, float(low) + 0.25 * (float(high) - float(low)))
        chosen = (float(dx), dz)
        break
    if chosen is None:
        # 横向铺得比臂展还宽（g1 臂长 0.30 m，ballmug 的球和杯相距 0.63 m）：
        # 先把质心放到肩下 0.55*limit 的高度，横向交给 _compress_to_reach 收缩
        best_dx = min(candidates,
                      key=lambda value: float(np.hypot(
                          pts[:, 0] + value - s[0], pts[:, 1] - s[1]).max()))
        horizontal = float(np.hypot(centre[0] + best_dx - s[0], centre[1] - s[1]))
        allowance = float(np.sqrt(max(1e-6, limit * limit - (0.55 * limit) ** 2)))
        dz = max(0.0, float(s[2] - centre[2] - 0.55 * limit))
        chosen = (float(best_dx), dz)
        info["needs_compression"] = True
        info["centre_horizontal_m"] = round(horizontal, 4)
        info["horizontal_allowance_m"] = round(allowance, 4)
    dx, dz = chosen
    dists = np.linalg.norm(pts + np.array([dx, 0.0, dz]) - s, axis=1)
    info.update({"dx_obj": round(dx, 4), "dz_obj": round(dz, 4),
                 "farthest_m": round(float(dists.max()), 4),
                 "inside": int((dists <= radius).sum()),
                 "feasible": bool(float(dists.max()) <= radius - margin)})
    return info




# ---------------------------------------------------------------------------
# 场景层
# ---------------------------------------------------------------------------
class TaskScene:
    """把一个任务场景摆成"可评测"：够得着 + 物体躺在台面上 + 互不嵌入。

    只在运行时改 base pose / 新建一根落地支撑，不碰任务代码；每做一步都记进 ``self.report``，
    对外报成功率时必须把这份 report 一起给出（改了初始摆法 = 改了任务难度）。
    """

    def __init__(self, client: int, task, robot: str = "", shoulder=None,
                 reach=None, name: str = "", robot_id=None):
        self.client = client
        self.task = task
        self.robot = robot
        self.shoulder = None if shoulder is None else np.asarray(shoulder, dtype=float)
        self.reach = None if reach is None else float(reach)
        self.name = name or type(task).__name__
        self.robot_id = robot_id
        self.mode = SCENE_MODE.get(self.name, "raise")
        self.extra_bodies = []
        self.extra_constraints = []
        self.report = {"task": self.name, "robot": robot, "shift": {},
                       "bench_top_m": None, "rest_on_table": {}, "ops": [],
                       "clamped": {}, "compressed": {}, "separated": [],
                       "settle": {}, "criteria_at_reset": None, "in_reach": {},
                       "ik_reach": {}, "table_cover": {},
                       "rigid_bindings": [], "notes": []}


    # -- 查询 ---------------------------------------------------------------
    def _movable_keys(self) -> list:
        out = []
        for key, body in self.task.objects.items():
            if key == TABLE_KEY:
                continue
            if body_mass(self.client, body) > 0.0:
                out.append(key)
        return out

    def _table_top(self) -> float:
        table = self.task.objects.get(TABLE_KEY)
        if table is None:
            return 0.4
        return float(aabb(self.client, table)[1][2])

    # -- 五个步骤 -----------------------------------------------------------
    def _fit_scale(self, points, dx: float, margin: float = 0.02,
                   fill: float = 0.95) -> float:
        """横向铺得比臂展还宽时要缩多少（1.0 = 不用缩）。"""
        if self.shoulder is None or self.reach is None:
            return 1.0
        limit = (float(self.reach) - margin) * fill
        pts = np.asarray(points, dtype=float)
        horizontal = np.hypot(pts[:, 0] + dx - self.shoulder[0],
                              pts[:, 1] - self.shoulder[1])
        worst = float(horizontal.max())
        return 1.0 if worst <= limit or worst <= 0.0 else limit / worst

    def _robot_sink(self, points, dx: float, margin: float = 0.02):
        """``sink`` 模式：算机器人 base 要下降多少，才能让作者摆的物体进可达圈（z 一点不动）。"""
        if self.robot_id is None or self.shoulder is None or self.reach is None:
            return None
        limit = float(self.reach) - margin
        pts = np.asarray(points, dtype=float)
        horizontal = np.hypot(pts[:, 0] + dx - self.shoulder[0],
                              pts[:, 1] - self.shoulder[1])
        if float(horizontal.max()) >= limit:
            return None
        allowed = np.sqrt(limit * limit - horizontal * horizontal)
        return float((allowed + pts[:, 2] - self.shoulder[2]).min())

    def _shift(self) -> None:
        # 物体 + 家具一起平移（柜体/微波炉本体是 static，但它们和抽屉/门是一套，
        # 只挪 movable 会把抽屉从柜体上撕下来，判据 |drawer x - cabinet x| 直接失真）
        keys = [key for key in self.task.objects if key != TABLE_KEY]
        table = self.task.objects.get(TABLE_KEY)
        points = [body_pose(self.client, self.task.objects[key])[0] for key in keys]
        table_min_x = None
        table_max_x = None
        if table is not None:
            lo, hi = aabb(self.client, table)
            table_min_x, table_max_x = float(lo[0]), float(hi[0])
        info = solve_shift(self.shoulder, points, self.reach, table_min_x=table_min_x)
        if self.mode == "sink":
            sink = self._robot_sink(points, info["dx_obj"])
            if sink is None:
                # g1 臂长 0.30 m，锅+两个手柄横着铺 0.32 m：先按比例收一点再降
                scale = self._fit_scale(points, info["dx_obj"])
                if scale < 0.999:
                    for key in keys:
                        pos, orn = body_pose(self.client, self.task.objects[key])
                        new = [float(self.shoulder[0] + (pos[0] - self.shoulder[0]) * scale),
                               float(self.shoulder[1] + (pos[1] - self.shoulder[1]) * scale),
                               float(pos[2])]
                        p.resetBasePositionAndOrientation(
                            self.task.objects[key], new,
                            [float(v) for v in orn], physicsClientId=self.client)
                    points = [body_pose(self.client, self.task.objects[key])[0]
                              for key in keys]
                    info["scaled_xy"] = round(scale, 4)
                    sink = self._robot_sink(points, info["dx_obj"])
            if sink is not None:
                pose, orn = body_pose(self.client, self.robot_id)
                p.resetBasePositionAndOrientation(
                    self.robot_id, [float(pose[0]), float(pose[1]),
                                    float(pose[2] + sink)],
                    [float(v) for v in orn], physicsClientId=self.client)
                self.shoulder = self.shoulder + np.array([0.0, 0.0, sink])
                info.update({"dz_obj": 0.0, "robot_dz_m": round(sink, 4),
                             "feasible": True})
                dists = np.linalg.norm(np.asarray(points) + np.array(
                    [info["dx_obj"], 0.0, 0.0]) - self.shoulder, axis=1)
                info.update({"farthest_m": round(float(dists.max()), 4),
                             "inside": int((dists <= float(self.reach)).sum())})
            else:
                self.report["notes"].append("sink mode failed, falling back to raise")
        if table is not None and keys:
            # 桌子必须**盖住**平移后的物体，否则贴着远端的物体（``pottomatoplate`` 的 plate
            # 在 x=0.30，锅在 0.50）会从桌沿掉下去（实测掉 1.18 m）。
            boxes = [aabb(self.client, self.task.objects[key])[0][0] for key in keys]
            obj_min_x = min(boxes) + info["dx_obj"] - 0.04
            info["dx_table"] = round(min(info["dx_table"], obj_min_x - table_min_x), 4)
            info["table_span_m"] = [round(table_min_x + info["dx_table"], 4),
                                    round(table_max_x + info["dx_table"], 4)]
        self.report["shift"] = dict(info, objects=keys)
        offset = np.array([info["dx_obj"], 0.0, info["dz_obj"]], dtype=float)
        if float(np.abs(offset).max()) > 1e-9:
            for key in keys:
                move_body(self.client, self.task.objects[key], offset)
        if table is not None and (abs(info["dx_table"]) > 1e-9
                                  or abs(info["dz_obj"]) > 1e-9):
            move_body(self.client, table, (info["dx_table"], 0.0, info["dz_obj"]))
        if not info["feasible"] and info["total"]:
            self.report["notes"].append(
                "reach: %s/%s inside, farthest %s m vs reach %s m"
                % (info["inside"], info["total"], info["farthest_m"], info["reach_m"]))

    def _apply_ops(self) -> None:
        for op in SCENE_OPS.get(self.name, []):
            kind, key = op[0], op[1]
            if key not in self.task.objects:
                self.report["notes"].append("scene op skipped, no object %r" % key)
                continue
            if kind == "resize":
                self._resize(key, op[2])
            # resize 会换 body id，所以每个分支都要重新取 body / pose（踩过：拿着旧 id 写回去）
            body = self.task.objects[key]
            pos, orn = body_pose(self.client, body)
            if kind == "place":
                target = op[2]
                new = [pos[0] if target[0] is None else float(target[0]),
                       pos[1] if target[1] is None else float(target[1]),
                       pos[2] if target[2] is None else float(target[2])]
                p.resetBasePositionAndOrientation(
                    body, new, [float(v) for v in orn], physicsClientId=self.client)
            elif kind == "above":
                ref, _ = body_pose(self.client, self.task.objects[op[2]])
                p.resetBasePositionAndOrientation(
                    body, [float(ref[0]), float(ref[1]), float(ref[2] + op[3])],
                    [float(v) for v in orn], physicsClientId=self.client)
            elif kind == "align":
                ref, _ = body_pose(self.client, self.task.objects[op[2]])
                p.resetBasePositionAndOrientation(
                    body, [float(ref[0]), float(ref[1]), float(pos[2])],
                    [float(v) for v in orn], physicsClientId=self.client)
            elif kind != "resize":
                raise ValueError("unknown scene op: %r" % (op,))
            self.report["ops"].append(" ".join(str(part) for part in op))

    def _resize(self, key: str, half_extents) -> None:
        """把实心 box 换成另一个尺寸（抽屉 / 门这类"面板"用），质量与摩擦沿用原体。"""
        body = self.task.objects[key]
        mass = body_mass(self.client, body)
        friction = float(p.getDynamicsInfo(body, -1, physicsClientId=self.client)[1])
        pos, _orn = body_pose(self.client, body)
        p.removeBody(body, physicsClientId=self.client)
        self.task.load_box(key, [float(v) for v in half_extents],
                           [float(v) for v in pos], color=[0.7, 0.4, 0.2, 1.0],
                           mass=mass, friction=friction)


    def _compress_to_reach(self, margin: float = 0.02) -> None:
        """整组按比例**收缩**到水平可及圈内（最后手段）。

        g1 臂长 0.30 m，而 ``ballmug`` 的球和杯相距 0.63 m —— 怎么平移都放不进去。
        以肩为圆心把 x/y 等比缩，物体之间的**相对**布局（哪个在哪个上面/旁边）不变，
        只把间距变小；收缩比例写进 report（``compressed``），对外必须一起报。
        """
        if self.shoulder is None or self.reach is None:
            return
        limit = float(self.reach) - margin
        compressed = {}
        for group in self._touch_groups():
            factor = 1.0
            for key in group:
                pos, _orn = body_pose(self.client, self.task.objects[key])
                vertical = float(pos[2] - self.shoulder[2])
                allowed = float(np.sqrt(max(1e-6, limit * limit - vertical * vertical)))
                horizontal = float(np.hypot(pos[0] - self.shoulder[0],
                                            pos[1] - self.shoulder[1]))
                if horizontal > allowed:
                    factor = min(factor, allowed / horizontal)
            if factor >= 0.999:
                continue
            for key in group:
                pos, orn = body_pose(self.client, self.task.objects[key])
                new = [float(self.shoulder[0] + (pos[0] - self.shoulder[0]) * factor),
                       float(self.shoulder[1] + (pos[1] - self.shoulder[1]) * factor),
                       float(pos[2])]
                p.resetBasePositionAndOrientation(
                    self.task.objects[key], new,
                    [float(v) for v in orn], physicsClientId=self.client)
            compressed["+".join(group)] = round(factor, 4)
        self.report["compressed"].update(compressed)

    def _bench(self) -> None:
        """台面以下补一根落地支撑 —— 抬到 1.2 m 的板子悬空看着不像"桌子"。

        支撑在 x 上从 ``BENCH_MIN_X`` 起：桌子可能为了让开物体而伸到机器人胸前，
        支撑要留在腿前面，不然会穿模（视觉问题，不是物理问题 —— 两个都是 static）。
        """
        table = self.task.objects.get(TABLE_KEY)
        if table is None:
            return
        # 重摆一次（相机布局会把桌子挪走）：先把上一次的支撑删掉，否则旧的支撑留在
        # 原地、和桌子之间露出一道缝，看起来就是「桌子离机器人很远」（2026-12-06 现场）。
        for old in list(getattr(self, "_bench_bodies", ())):
            try:
                p.removeBody(old, physicsClientId=self.client)
            except p.error:
                pass
            if old in self.extra_bodies:
                self.extra_bodies.remove(old)
        self._bench_bodies = []
        lo, hi = aabb(self.client, table)
        top = float(hi[2])
        left = max(float(lo[0]), BENCH_MIN_X)
        if float(hi[0]) - left < 0.05:
            left = float(lo[0])
        half = [max(0.05, (float(hi[0]) - left) / 2.0),
                max(0.05, float(hi[1] - lo[1]) / 2.0),
                max(0.02, top / 2.0)]
        centre = [(left + float(hi[0])) / 2.0, float((hi[1] + lo[1]) / 2.0), top / 2.0]
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half,
                                     physicsClientId=self.client)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                                  rgbaColor=[0.35, 0.35, 0.38, 1.0],
                                  physicsClientId=self.client)
        body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                                 baseVisualShapeIndex=vis, basePosition=centre,
                                 physicsClientId=self.client)
        self.extra_bodies.append(body)
        self._bench_bodies.append(body)
        self.report["bench_top_m"] = round(top, 4)

    def _rest_on_table(self) -> None:
        """把陷进台面的物体抬上来（baseline 的 cylinder ``height`` 是全高，中心却摆在台面高度）。

        静态物体（``pushcube`` 的 target 地标、柜体、微波炉本体）也要抬：它们同样是"中心摆在
        台面高度"，不抬就埋在台面里，``below_table`` 会把它判成不稳定。
        """
        top = self._table_top()
        lifted = {}
        for key, body in self.task.objects.items():
            if key == TABLE_KEY:
                continue
            lo, _hi = aabb(self.client, body)
            gap = top - float(lo[2])
            if gap > 1e-4:
                move_body(self.client, body, (0.0, 0.0, gap + 1e-4))
                lifted[key] = round(float(gap), 4)
        self.report["rest_on_table"].update(lifted)

    def _conflicts(self) -> list:
        items = [(key, body) for key, body in self.task.objects.items()
                 if key != TABLE_KEY]
        boxes = {key: aabb(self.client, body) for key, body in items}
        out = []
        for i, (key_a, _body_a) in enumerate(items):
            for key_b, _body_b in items[i + 1:]:
                lo = np.maximum(boxes[key_a][0], boxes[key_b][0])
                hi = np.minimum(boxes[key_a][1], boxes[key_b][1])
                pen = hi - lo
                if float(pen.min()) > 1e-4:
                    pairs = SCENE_CONTAINERS.get(self.name, set())
                    rigid_pairs = SCENE_RIGID_PAIRS.get(self.name, ())
                    if ((key_a, key_b) in pairs
                            or (key_b, key_a) in pairs
                            or (key_a, key_b) in rigid_pairs
                            or (key_b, key_a) in rigid_pairs):
                        continue
                    out.append((key_a, key_b, pen))
        return out

    def _touch_groups(self, touch: float = 0.08) -> list:
        """按 AABB 间隙把物体分组（<= touch 视为一套家具，例如柜体+抽屉、烤箱+门）。"""
        keys = [key for key in self.task.objects if key != TABLE_KEY]
        boxes = {key: aabb(self.client, self.task.objects[key]) for key in keys}
        parent = {key: key for key in keys}

        def find(key):
            while parent[key] != key:
                parent[key] = parent[parent[key]]
                key = parent[key]
            return key

        for index, key_a in enumerate(keys):
            lo_a, hi_a = boxes[key_a]
            for key_b in keys[index + 1:]:
                lo_b, hi_b = boxes[key_b]
                gap = np.maximum(0.0, np.maximum(lo_b - hi_a, lo_a - hi_b))
                if float(np.linalg.norm(gap)) <= touch:
                    parent[find(key_a)] = find(key_b)
        groups = {}
        for key in keys:
            groups.setdefault(find(key), []).append(key)
        return list(groups.values())

    def _clamp_to_reach(self, margin: float = 0.02,
                        exclude_keys=None) -> None:
        """把还落在可达球外的**整套**物体沿水平方向收拢到球面内。

        按 AABB 连通的组一起平移：``drawerbook`` 的抽屉被单独拉 0.10 m 会离开柜体
        （|dx| 从 0.155 变 0.255），``drawer_closed`` 判据立刻失效。只动 x/y、不动 z：
        不动 z 物体才不离台面浮起，也不破坏判据里的绝对高度。
        """
        if self.shoulder is None or self.reach is None:
            return
        limit = float(self.reach) - margin
        excluded = set(exclude_keys or ())
        clamped = {}
        for raw_group in self._touch_groups():
            group = [key for key in raw_group if key not in excluded]
            if not group:
                continue
            need = 0.0
            positions = {}
            for key in group:
                pos, _orn = body_pose(self.client, self.task.objects[key])
                positions[key] = pos
                vertical = float(pos[2] - self.shoulder[2])
                if abs(vertical) >= limit:
                    # No horizontal point can enter the sphere at this height.
                    # Return rather than turning the numerical guard into a
                    # multi-metre object displacement.
                    self.report["notes"].append(
                        "clamp skipped for %s: vertical %.3f m outside reach %.3f m"
                        % (key, vertical, limit))
                    need = 0.0
                    break
                allowed = float(np.sqrt(max(0.0, limit * limit
                                            - vertical * vertical)))
                horizontal = float(np.hypot(pos[0] - self.shoulder[0],
                                            pos[1] - self.shoulder[1]))
                need = max(need, horizontal - allowed)
            if need <= 1e-6:
                continue
            centre = np.mean(np.stack(list(positions.values())), axis=0)
            direction = np.array([self.shoulder[0] - centre[0],
                                  self.shoulder[1] - centre[1], 0.0])
            length = float(np.linalg.norm(direction))
            if length < 1e-9:
                continue
            delta = direction / length * need
            for key in group:
                move_body(self.client, self.task.objects[key], delta)
            clamped["+".join(group)] = round(need, 4)
        self.report["clamped"].update(clamped)

    def _separate(self, rounds: int = 8, gap: float = 0.003) -> None:
        """把互相嵌入的物体分开：浅嵌入 / 上面那个 -> 叠到顶上；其余沿最小嵌入轴推开。"""
        for _ in range(rounds):
            conflicts = self._conflicts()
            if not conflicts:
                break
            for key_a, key_b, pen in conflicts:
                mass_a = body_mass(self.client, self.task.objects[key_a])
                mass_b = body_mass(self.client, self.task.objects[key_b])
                if mass_a <= 0.0 and mass_b <= 0.0:
                    continue
                if mass_a <= 0.0 or (mass_b > 0.0 and mass_b < mass_a):
                    lighter, heavier = key_b, key_a
                else:
                    lighter, heavier = key_a, key_b
                lo_l, hi_l = aabb(self.client, self.task.objects[lighter])
                lo_h, hi_h = aabb(self.client, self.task.objects[heavier])
                centre_l = (lo_l + hi_l) / 2.0
                centre_h = (lo_h + hi_h) / 2.0
                height_l = float(hi_l[2] - lo_l[2])
                height_h = float(hi_h[2] - lo_h[2])
                stacked = (float(lo_l[2]) >= centre_h[2] - 0.01
                           or float(pen[2]) <= 0.5 * min(height_l, height_h))
                if stacked:
                    dz = float(hi_h[2] - lo_l[2]) + gap
                    if dz > 0.0:
                        move_body(self.client, self.task.objects[lighter], (0.0, 0.0, dz))
                        self.report["separated"].append(
                            {"move": lighter, "onto": heavier, "axis": "z+",
                             "amount_m": round(dz, 4)})
                else:
                    axis = 0 if float(pen[0]) <= float(pen[1]) else 1
                    sign = 1.0 if centre_l[axis] >= centre_h[axis] else -1.0
                    amount = float(pen[axis]) + gap
                    delta = np.zeros(3)
                    delta[axis] = sign * amount
                    move_body(self.client, self.task.objects[lighter], delta)
                    self.report["separated"].append(
                        {"move": lighter, "from": heavier,
                         "axis": "xy"[axis] + ("+" if sign > 0 else "-"),
                         "amount_m": round(amount, 4)})

    def _hold_motors(self, force: float = 2000.0) -> None:
        """把所有可动关节按**当前角**锁住（现场档 ``arm_scene_driver`` 的 hold motors 同做法）。

        不锁的后果实测（``outputs/tmp_probe/track.txt``）：settle 的 600 步里手臂靠重力垂到
        自己腿里、手与大腿互穿，之后 shoulder_pitch 指令 -1.03 rad 却在 +0.44 rad 卡住不动
        （电机 200/500/1200 都一样；把重力关掉也一样）——不是电机不够力，是**自己卡自己**。
        """
        if self.robot_id is None:
            return
        for index in range(p.getNumJoints(self.robot_id, physicsClientId=self.client)):
            info = p.getJointInfo(self.robot_id, index, physicsClientId=self.client)
            if info[2] == p.JOINT_FIXED:
                continue
            angle = float(p.getJointState(self.robot_id, index,
                                          physicsClientId=self.client)[0])
            p.setJointMotorControl2(self.robot_id, index, p.POSITION_CONTROL,
                                    targetPosition=angle, force=force,
                                    physicsClientId=self.client)

    def _freeze_task_objects_for_settle(self, *, freeze_pushcube: bool = False) -> dict:
        """Hold props that could be displaced while the robot initializes."""
        frozen = {}
        if self.name == "potbimanual":
            keys = ("pot", "handle_l", "handle_r")
        elif freeze_pushcube:
            keys = ("cube",)
        else:
            return frozen
        for key in keys:
            body = self.task.objects.get(key)
            if body is None:
                continue
            try:
                mass = float(p.getDynamicsInfo(
                    body, -1, physicsClientId=self.client)[0])
                if mass <= 0.0:
                    continue
                p.resetBaseVelocity(
                    body, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                    physicsClientId=self.client)
                p.changeDynamics(
                    body, -1, mass=0.0, physicsClientId=self.client)
                frozen[key] = (body, mass)
            except p.error:
                continue
        return frozen

    def _restore_settle_objects(self, frozen: dict) -> None:
        for _key, (body, mass) in frozen.items():
            try:
                p.changeDynamics(
                    body, -1, mass=float(mass),
                    physicsClientId=self.client)
                p.resetBaseVelocity(
                    body, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                    physicsClientId=self.client)
            except p.error:
                continue

    def _settle(self, steps: int, hold: bool = False) -> None:
        start = audit.poses(self.client, self.task.objects)
        if hold:
            # Keep the body upright while camera/scripted actions drive only a subset of
            # joints. 200 force allowed H1-2's torso/legs to sag under the arm reaction
            # and eventually trap the controlled arm against the table.
            self._hold_motors()
        for _ in range(int(steps)):
            p.stepSimulation(physicsClientId=self.client)


        end = audit.poses(self.client, self.task.objects)
        drifts = {key: float(np.linalg.norm(end[key][0] - start[key][0])) for key in end}
        top = self._table_top()
        below = sorted(key for key, value in end.items()
                       if key != TABLE_KEY and float(value[0][2]) < top - 0.05)
        worst = sorted(drifts.items(), key=lambda pair: -pair[1])[:3]
        self.report["settle"] = {
            "steps": int(steps),
            "max_drift_m": round(max(drifts.values()), 4) if drifts else 0.0,
            "drift": {key: round(value, 3) for key, value in worst if value > 0.01},
            "below_table": below,
            "stable": bool(drifts and max(drifts.values()) <= audit.DRIFT_M and not below),
        }

    def _in_reach(self) -> None:
        keys = self._movable_keys()
        if self.shoulder is None or self.reach is None or not keys:
            return
        dists = {key: float(np.linalg.norm(
            body_pose(self.client, self.task.objects[key])[0] - self.shoulder))
            for key in keys}
        self.report["in_reach"] = {
            "total": len(dists),
            "inside": int(sum(1 for value in dists.values() if value <= self.reach)),
            "nearest_m": round(min(dists.values()), 4),
            "farthest_m": round(max(dists.values()), 4),
            "reach_m": round(self.reach, 4),
        }

    # -- 真 IK 可达性校正（批次 5）--------------------------------------------
    def _ik_solver(self):
        """position 口径的 IK（脚本档抓取不看腕朝向）：每个场景建一次。"""
        from teleoperation.simulation.arm_ik import PyBulletArmIK

        return PyBulletArmIK(self.robot_id, self.client, robot_type=self.robot,
                             sides=("left", "right"), rest_poses="current",
                             ik_mode="position", lock_others=True)

    def _joint_state(self) -> dict:
        """整机可动关节的当前角（``solve`` 会 teleport 手臂，量完必须还原）。"""
        out = {}
        for index in range(p.getNumJoints(self.robot_id, physicsClientId=self.client)):
            info = p.getJointInfo(self.robot_id, index, physicsClientId=self.client)
            if info[2] == p.JOINT_FIXED:
                continue
            out[index] = float(p.getJointState(self.robot_id, index,
                                               physicsClientId=self.client)[0])
        return out

    def _ik_residual_mm(self, ik, point, side: str = None) -> tuple:
        """这一点（世界系）用哪只手残差最小、残差多少。``side`` 指定时只量那只手。"""
        state = self._joint_state()
        best = (float("inf"), "")
        try:
            for name in ik.arm:
                if side in ("left", "right") and name != side:
                    continue
                ik.solve(name, tuple(float(v) for v in point), source="world")
                value = float(ik.residual_mm(name))
                if value < best[0]:
                    best = (value, name)
        finally:
            for index, value in state.items():
                p.resetJointState(self.robot_id, index, value,
                                  physicsClientId=self.client)
        return best


    def _reach_keys(self) -> list:
        """可达性校正要照顾的物体：除桌子外**全部**（含 mass=0 的目标标记）。

        ``_movable_keys`` 只收 mass>0，那是给「抬到台面上 / 退让」用的；可达性不同 ——
        ``pushcube`` 要把方块送到 ``target``，target 自己是 mass=0 的标记物，够不着就等于
        这条任务永远做不完（实测 target 在 y=+0.30 处 IK 残差 642 mm）。
        """
        return [key for key in self.task.objects if key != TABLE_KEY]

    def _normalize_camera_table(self) -> dict:
        """把这张桌子夹到统一的相机参数上（30 个任务一张桌子）。

        2026-12-06 现场第三次：任务 7 的桌子「离机器人很远」。实测那张桌子顶面是
        0.8107（对），但近沿 0.292 而水龙头底座在 x=0.229 —— 底座飘在桌沿外面，
        看起来桌子离机器人远、而且物体没有支撑。这里统一：
        顶面 = 肩 - 0.18 m；近沿 = 0.29 m，但**有物体更靠前就跟着延长**到物体后面
        （留 5 cm 支撑）。只动桌子；需要改高度时把物体一起带上，别让它们离开桌面。
        """
        table = self.task.objects.get(TABLE_KEY)
        if table is None or self.shoulder is None:
            return {}
        low, high = aabb(self.client, table)
        keys = [key for key in self.task.objects if key != TABLE_KEY]
        object_min_x = None
        for key in keys:
            body = self.task.objects.get(key)
            if body is None:
                continue
            x = float(body_pose(self.client, body)[0][0])
            object_min_x = x if object_min_x is None else min(object_min_x, x)
        want_near = float(CAMERA_TABLE_NEAR_EDGE_M)
        if object_min_x is not None:
            want_near = min(want_near,
                            float(object_min_x) - CAMERA_TABLE_OBJECT_MARGIN_M)
        dx = want_near - float(low[0])
        dz = (float(self.shoulder[2]) - CAMERA_TABLE_DROP_M) - float(high[2])
        if abs(dz) > 1e-3:
            for key in keys:
                body = self.task.objects.get(key)
                if body is not None:
                    move_body(self.client, body, np.array([0.0, 0.0, dz]))
        if abs(dx) > 1e-3 or abs(dz) > 1e-3:
            move_body(self.client, table, np.array([dx, 0.0, dz]))
        details = {
            "near_edge_m": round(want_near, 4),
            "top_m": round(float(high[2] + dz), 4),
            "dx_m": round(dx, 4),
            "dz_m": round(dz, 4),
            "object_min_x_m": (None if object_min_x is None
                               else round(float(object_min_x), 4)),
        }
        self.report["camera_table_normalized"] = details
        if abs(dx) > 1e-3 or abs(dz) > 1e-3:
            print("[scene] camera table normalized: near edge %.3f m, top %.3f m"
                  " (dx %+.3f, dz %+.3f)"
                  % (want_near, float(high[2] + dz), dx, dz), flush=True)
        return details

    def _camera_target_x(self, fixed_x: float) -> float:
        """容器目标的前后位置：短臂机器人放到和前面任务一样的桌边距离。

        2026-12-06 现场：「只需要把目标离桌边的位置改得和前面任务的目标一样」。
        前面任务（1/3）的目标区/盘子实测在 x≈0.27，这里就取它；长臂机器人
        （h1_2 / gr1_t2）保留原来的固定坐标，行为不变。
        """
        if self.reach is None or float(self.reach) >= SHORT_ARM_REACH_M:
            return float(fixed_x)
        return min(float(fixed_x), CAMERA_TARGET_X_M)

    def _pull_target_into_reach(self, keys, max_shift_m: float = 0.22) -> dict:
        """目标物体也要够得着：整组（目标 + 桌子）在摆场时往机器人这边挪一次。

        2026-12-06 现场：目标固定不动之后，g1 的腕到垃圾桶还差 ~105 mm、到杯子 ~70 mm，
        「放不进去」。目标相对桌面的位置保持不变，运行中也不再动；只是摆场时把
        「桌子 + 目标」一起挪到腕可达带里。
        """
        if self.shoulder is None or self.reach is None or self.robot_id is None:
            return {}
        table = self.task.objects.get(TABLE_KEY)
        limit = float(self.reach) - 0.02
        shoulder = np.asarray(self.shoulder, dtype=float)
        worst = 0.0
        worst_key = None
        for key in keys:
            body = self.task.objects.get(key)
            if body is None:
                continue
            position = np.asarray(body_pose(self.client, body)[0], dtype=float)
            vertical = abs(float(position[2]) - float(shoulder[2]))
            if vertical >= limit:
                continue
            allowed = float(np.sqrt(max(0.0, limit * limit - vertical * vertical)))
            horizontal = float(np.hypot(position[0] - shoulder[0],
                                        position[1] - shoulder[1]))
            if horizontal - allowed > worst:
                worst = float(horizontal - allowed)
                worst_key = key
        if worst <= TARGET_PULL_MIN_SHORTFALL_M or worst_key is None:
            return {}
        # 沿「肩 → 目标」的方向拉，不只看 x：锅/桶可能横向也偏出去（任务 9 的锅在
        # y=0.189，只拉 x 还有 112 mm 够不到）。
        position = np.asarray(
            body_pose(self.client, self.task.objects[worst_key])[0], dtype=float)
        offset = position[:2] - shoulder[:2]
        distance = float(np.linalg.norm(offset))
        if distance <= 1e-9:
            return {}
        step = min(float(worst), float(max_shift_m))
        scale = 1.0
        if distance > 1e-9:
            # 别把目标拉进机器人怀里：终点 x 至少留 CAMERA_TARGET_MIN_X_M。
            after = float(position[0]) - (offset[0] / distance) * step
            if after < CAMERA_TARGET_MIN_X_M:
                allowed_step = ((float(position[0]) - CAMERA_TARGET_MIN_X_M)
                                / max(1e-9, offset[0] / distance))
                scale = max(0.0, min(1.0, allowed_step / step))
                step *= scale
        if step <= 1e-3:
            return {}
        delta = np.array([-(offset[0] / distance) * step,
                          -(offset[1] / distance) * step, 0.0])
        # 硬约束：目标中心别被拉进机器人怀里（x 不小于 CAMERA_TARGET_MIN_X_M）。
        if float(position[0] + delta[0]) < CAMERA_TARGET_MIN_X_M:
            delta[0] += CAMERA_TARGET_MIN_X_M - float(position[0] + delta[0])
        for key in list(keys) + [TABLE_KEY]:
            body = self.task.objects.get(key)
            if body is None:
                continue
            move_body(self.client, body, delta)
        if table is not None:
            # 桌子别伸进机器人身体里：目标可以贴到 0.25 m，桌沿留在 0.12 m 以外。
            low, _high = aabb(self.client, table)
            if float(low[0]) < TARGET_TABLE_MIN_EDGE_M:
                move_body(self.client, table, np.array(
                    [TARGET_TABLE_MIN_EDGE_M - float(low[0]), 0.0, 0.0]))
        details = {"moved_m": round(float(step), 4), "keys": list(keys),
                   "delta_m": [round(float(v), 4) for v in delta]}
        self.report["camera_target_pulled_in"] = details
        print("[scene] camera target pulled in by %.3f m (%s)"
              % (float(step), ", ".join(keys)), flush=True)
        return details

    def _refresh_ik_reach(self, tolerance_mm: float = 15.0) -> None:
        """预抓位置落定后重新量一次 IK 残差（否则 report 里还是旧位置的数据）。"""
        entry = self.report.get("ik_reach") or {}
        objects = entry.get("objects") or {}
        if not objects or self.robot_id is None or not self.robot:
            return
        ik = self._ik_solver()
        refreshed = {}
        for key in list(objects):
            body = self.task.objects.get(key)
            if body is None:
                continue
            point = body_pose(self.client, body)[0]
            known_side = (objects.get(key) or {}).get("side")
            residual, side = self._ik_residual_mm(ik, point, side=known_side)
            refreshed[key] = {"residual_mm": round(float(residual), 1),
                              "side": side}
        if not refreshed:
            return
        entry["objects"] = refreshed
        tolerance = float(entry.get("tolerance_mm", tolerance_mm))
        entry["ok"] = all(item.get("residual_mm", 1e9) <= tolerance
                          for item in refreshed.values())
        entry["source"] = "after_camera_placement"
        self.report["ik_reach"] = entry
        self.report["ik_reach_after_placement"] = refreshed

    def _layout_for_arm(self, forward: float = 0.26, drop: float = 0.22,
                        lateral: float = 0.02, spread: float = 0.12,
                        side_bias: float = 0.0,
                        table_min_x: float = 0.24,
                        rebuild_bench: bool = True) -> None:
        """按**这台臂的真实几何**重摆整幕（脚本档专用）。

        为什么不再用 ``solve_shift`` 的球模型：那个模型把物体放在 0.9×reach 的球面上，
        手臂伸直才勉强够到，压根没有「从上方接近」的余量；而且桌子会跟着漂到机器人身体里
        （实测桌面近沿 x=0.083 m，机器人胸口就在桌子里，``home`` 航点差 0.123 m）。

        这里只做三件事，全部按肩关节算：
        1. 物体**整组**平移：质心放到「肩前 ``forward``、横向不超过 ``lateral``」；
        2. 桌子跟着物体走，并把**桌面顶面**放到比肩低 ``drop``；近沿留在 x=0.24 m；
        3. 物体随桌子一起升降，落到桌面上（不重建任何物体，相对布置不变）。
        """
        if self.shoulder is None or self.robot_id is None:
            return
        keys = [key for key in self.task.objects if key != TABLE_KEY]
        if not keys:
            return
        shoulder = np.asarray(self.shoulder, dtype=float)
        points = np.stack([body_pose(self.client, self.task.objects[key])[0]
                           for key in keys])
        centre = points.mean(axis=0)
        # 先把「相对布置」等比压缩进 spread 半径：pushcube 的方块离目标 0.54 m，
        # 一条 0.41 m 的手臂一次搬运根本走不完（实测 carry 差 0.079 m / lower 0.138 m）。
        offsets = points[:, :2] - centre[:2]
        reach_xy = float(np.linalg.norm(offsets, axis=1).max()) if len(points) > 1 else 0.0
        scale = 1.0 if reach_xy <= spread or reach_xy <= 1e-9 else spread / reach_xy
        for key, offset in zip(keys, offsets):
            if scale >= 1.0:
                break
            target_xy = centre[:2] + offset * scale
            current = body_pose(self.client, self.task.objects[key])[0]
            move_body(self.client, self.task.objects[key],
                      np.array([target_xy[0] - float(current[0]),
                                target_xy[1] - float(current[1]), 0.0]))
        if scale < 1.0:
            points = np.stack([body_pose(self.client, self.task.objects[key])[0]
                               for key in keys])
            centre = points.mean(axis=0)
            print("[scene] layout_for_arm: relative spread %.3f -> %.3f m (x%.2f)"
                  % (reach_xy, reach_xy * scale, scale), flush=True)
        want_x = float(shoulder[0] + forward)
        # 横向按**整组中点**对齐肩（不是质心）：物体各自最多 ±spread，中点对齐后每个物体
        # 离肩的横向就 ≤spread，左右两条臂都够得着（实测可达带在 y≈±0.10）。
        y_mid = 0.5 * (float(points[:, 1].min()) + float(points[:, 1].max()))
        want_y = float(
            shoulder[1]
            + max(-lateral, min(lateral, y_mid - shoulder[1] + side_bias)))
        delta = np.array([want_x - centre[0], want_y - y_mid, 0.0])

        for key in keys:
            move_body(self.client, self.task.objects[key], delta)
        table = self.task.objects.get(TABLE_KEY)
        if table is not None:
            # 桌子整体跟着物体平移；平移后若近沿还伸进机器人身前 0.24 m 以内，再单独往前推
            move_body(self.client, table, np.array([delta[0], delta[1], 0.0]))
            low, high = aabb(self.client, table)
            object_min_x = min(
                (body_pose(self.client, self.task.objects[key])[0][0]
                 for key in keys), default=float(low[0]) + 0.10)
            # Keep a small support margin behind the frontmost object.  A 5 cm
            # margin used to pull the table all the way back to x=0.209 m even
            # when the caller explicitly requested x>=0.24 m.
            desired_min_x = min(float(table_min_x), object_min_x - 0.02)
            # The side-lying cup is 10 cm long along x.  Let its table move back
            # independently so it cannot begin only 2 cm from the near edge.
            if self.name == "uprearcup":
                desired_min_x = float(table_min_x)
            if (float(low[0]) < desired_min_x
                    or (self.name == "uprearcup"
                        and float(low[0]) > desired_min_x + 1e-4)):
                move_body(self.client, table,
                          np.array([desired_min_x - float(low[0]), 0.0, 0.0]))
                low, high = aabb(self.client, table)

            want_top = float(shoulder[2] - drop)
            shift_z = want_top - float(high[2])
            move_body(self.client, table, np.array([0.0, 0.0, shift_z]))
            for key in keys:
                move_body(self.client, self.task.objects[key], np.array([0.0, 0.0, shift_z]))
            self.report["notes"].append(
                "layout_for_arm: objects moved by %s, table top -> %.3f m, near edge %.3f m"
                % ([round(float(v), 3) for v in delta], want_top, float(low[0])))
            print("[scene] layout_for_arm: table top=%.3f near_edge=%.3f objects_dxy=%s"
                  % (want_top, float(low[0]), [round(float(v), 3) for v in delta[:2]]),
                  flush=True)
            # ★ 落地支撑必须按**新**桌面高度重建：旧支撑停在原桌面高度，等于在机器人胸口
            #   立了一堵墙（实测每个航点都差 ~0.12 m，手臂顶在墙上）。
            if rebuild_bench:
                self.cleanup()
                self._bench()

    def _separate_pickplace_camera(self, side: str = None) -> dict:
        """Put the cube in a deep right-side pick zone and the plate far forward.

        The original task puts the destination plate closer to the robot than the
        source cube.  Uniform scene compression then made them almost coincide,
        leaving no room to carry the cube forwards.  These offsets were measured
        with the H1-2 paper IK: both points stay below 3 mm residual and the
        source/destination centres are about 14 cm apart.
        """
        cube = self.task.objects.get("cube")
        plate = self.task.objects.get("plate")
        if cube is None or plate is None or self.shoulder is None:
            return {}
        side = "right" if side == "both" else side
        sign = -1.0 if side == "right" else 1.0
        shoulder = np.asarray(self.shoulder, dtype=np.float64)
        # 前伸量要跟这台机器人自己的臂长走：H1-2 / GR1-T2 的腕够得着 0.38 m，
        # G1 只有 0.266 m（实测 0.38 m 处目标盘 IK 残差 131 mm，手很难够到；
        # 2026-12-06 现场「盘子离桌边太远」）。长臂两台保持原常数，短臂按比例往里收。
        reach = float(self.reach or 0.0)
        if 0.0 < reach < SHORT_ARM_REACH_M:
            cube_forward = 0.80 * reach
            plate_forward = 0.88 * reach
        else:
            cube_forward = 0.32
            plate_forward = 0.38
        cube_wanted = np.array([
            float(shoulder[0] + cube_forward),
            float(shoulder[1] + sign * 0.10),
            float(body_pose(self.client, cube)[0][2]),
        ])
        plate_wanted = np.array([
            float(shoulder[0] + plate_forward),
            float(shoulder[1] - sign * 0.04),
            float(body_pose(self.client, plate)[0][2]),
        ])
        for body, wanted in ((cube, cube_wanted), (plate, plate_wanted)):
            current = body_pose(self.client, body)[0]
            move_body(self.client, body, wanted - current)
        # The plate is a destination marker, not a manipulation target.  A light
        # 50 g plate is easy to knock to the table edge before the cube ever reaches
        # it, which removes the placement target from the reachable workspace.
        p.changeDynamics(plate, -1, mass=0.0, lateralFriction=1.2,
                         physicsClientId=self.client)
        self.report["camera_pickplace_plate_fixed"] = True
        spacing = float(np.linalg.norm(cube_wanted[:2] - plate_wanted[:2]))
        self.report["notes"].append(
            "camera pickplace: cube deep/right %s, plate far/forward %s,"
            " spacing %.3f m"
            % ([round(float(value), 3) for value in cube_wanted],
               [round(float(value), 3) for value in plate_wanted], spacing))
        self.report["camera_pickplace_spacing_m"] = round(spacing, 4)
        print("[scene] camera pickplace: cube right/deep, plate forward,"
              " spacing %.3f m" % spacing, flush=True)
        return {"cube": cube_wanted.tolist(), "plate": plate_wanted.tolist(),
                "spacing_m": spacing}

    def _separate_pickplace_targets_after_ik(
            self, side: str = None, min_spacing_m: float = 0.10,
            tolerance_mm: float = 20.0) -> dict:
        """Keep the destination plate clear after per-object IK relocation."""
        cube = self.task.objects.get("cube")
        plate = self.task.objects.get("plate")
        if cube is None or plate is None or self.robot_id is None:
            return {}
        cube_position = np.asarray(body_pose(self.client, cube)[0], dtype=float)
        plate_position = np.asarray(body_pose(self.client, plate)[0], dtype=float)
        spacing = float(np.linalg.norm(
            cube_position[:2] - plate_position[:2]))
        details = {
            "min_spacing_m": float(min_spacing_m),
            "tolerance_mm": float(tolerance_mm),
        }
        if spacing >= min_spacing_m:
            details.update({
                "spacing_m": round(spacing, 4),
                "plate_ik_residual_mm": (
                    self.report.get("ik_reach", {})
                    .get("objects", {}).get("plate", {})
                    .get("residual_mm")),
                "moved_m": 0.0,
            })
            self.report["camera_pickplace_final_spacing"] = details
            self.report["camera_pickplace_spacing_m"] = round(spacing, 4)
            return details

        table = self.task.objects.get(TABLE_KEY)
        if table is None:
            return {}
        low, high = aabb(self.client, table)
        comfort = (
            None if self.reach is None or self.shoulder is None
            else 0.98 * float(self.reach))
        ik = self._ik_solver()
        state = self._joint_state()
        chosen = None
        try:
            for radius in (0.16, 0.15, 0.14, 0.13, 0.12, 0.11, 0.10):
                candidates = []
                for angle in np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False):
                    probe = np.array([
                        cube_position[0] + radius * np.cos(angle),
                        cube_position[1] + radius * np.sin(angle),
                        plate_position[2],
                    ])
                    if not (low[0] + 0.05 <= probe[0] <= high[0] - 0.05
                            and low[1] + 0.05 <= probe[1] <= high[1] - 0.05):
                        continue
                    residual, _ = self._ik_residual_mm(
                        ik, probe, side=side)
                    near = (
                        comfort is None
                        or float(np.linalg.norm(probe - self.shoulder))
                        <= comfort)
                    if residual <= tolerance_mm and near:
                        candidates.append((float(residual), probe))
                if candidates:
                    chosen = min(candidates, key=lambda item: item[0])
                    break
        finally:
            for index, value in state.items():
                p.resetJointState(
                    self.robot_id, index, value,
                    physicsClientId=self.client)
        if chosen is None:
            details["feasible"] = False
            self.report["camera_pickplace_final_spacing"] = details
            self.report["notes"].append(
                "camera pickplace: no reachable plate point at least "
                "%.2f m from cube" % float(min_spacing_m))
            return details

        residual, target = chosen
        move_body(self.client, plate, target - plate_position)
        final_spacing = float(np.linalg.norm(
            cube_position[:2] - target[:2]))
        details.update({
            "feasible": True,
            "spacing_m": round(final_spacing, 4),
            "plate_ik_residual_mm": round(residual, 2),
            "moved_m": round(float(np.linalg.norm(
                target - plate_position)), 4),
            "plate_position_m": [round(float(value), 4) for value in target],
        })
        self.report["camera_pickplace_final_spacing"] = details
        self.report["camera_pickplace_spacing_m"] = round(final_spacing, 4)
        ik_reach = self.report.get("ik_reach")
        if isinstance(ik_reach, dict):
            objects = ik_reach.setdefault("objects", {})
            objects.setdefault("plate", {}).update({
                "residual_mm": round(residual, 1),
                "side": side,
            })
            ik_reach["camera_pickplace_tolerance_mm"] = float(tolerance_mm)
            ik_reach["ok"] = all(
                float(item.get("residual_mm", float("inf")))
                <= float(tolerance_mm)
                for item in objects.values())
        return details

    def _stabilize_uprearcup_camera(self) -> dict:
        """Replace the smooth cylinder with one rigid, subtly lobed cup body."""
        cup = self.task.objects.get("cup")
        if cup is None:
            return {}
        position, _orientation = body_pose(self.client, cup)
        # Present the cylinder across the hand: its long axis is robot-base Y,
        # while a right-hand grasp approaches along X.  With the old X-aligned
        # cup, wrist pronation only spun the cup around its own axis and could
        # not stand it upright.
        orientation = p.getQuaternionFromEuler(
            [-np.pi / 2.0, 0.0, 0.0])
        collision_radius = CUP_VISIBLE_RADIUS_M + CUP_COLLISION_PADDING_M
        collision_length = CUP_VISIBLE_LENGTH_M + 2.0 * CUP_COLLISION_PADDING_M
        half = [0.010, 0.008, 0.045]
        bump_offsets = [[0.0, 0.045, 0.0]]
        bump_count = len(bump_offsets)
        shape_types = [p.GEOM_CYLINDER] + [p.GEOM_BOX] * bump_count
        half_extents = [[0.0, 0.0, 0.0]] + [half] * bump_count
        frame_orientations = [[0.0, 0.0, 0.0, 1.0]] * (bump_count + 1)
        collision = p.createCollisionShapeArray(
            shapeTypes=shape_types,
            radii=[collision_radius] + [0.0] * bump_count,
            lengths=[collision_length] + [0.0] * bump_count,
            halfExtents=half_extents,
            collisionFramePositions=[[0.0, 0.0, 0.0]] + bump_offsets,
            collisionFrameOrientations=frame_orientations,
            physicsClientId=self.client)
        visual = p.createVisualShapeArray(
            shapeTypes=shape_types,
            radii=[CUP_VISIBLE_RADIUS_M] + [0.0] * bump_count,
            lengths=[CUP_VISIBLE_LENGTH_M] + [0.0] * bump_count,
            halfExtents=half_extents,
            rgbaColors=[[0.3, 0.7, 0.3, 1.0]] +
                       [[0.22, 0.55, 0.28, 1.0]] * bump_count,
            visualFramePositions=[[0.0, 0.0, 0.0]] + bump_offsets,
            visualFrameOrientations=frame_orientations,
            physicsClientId=self.client)
        p.removeBody(cup, physicsClientId=self.client)
        cup = p.createMultiBody(
            baseMass=0.20, baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=[float(value) for value in position],
            baseOrientation=[float(value) for value in orientation],
            physicsClientId=self.client)
        self.task.objects["cup"] = cup
        p.changeDynamics(
            cup, -1,
            lateralFriction=0.9,
            spinningFriction=0.005,
            rollingFriction=0.0,
            restitution=0.0,
            linearDamping=0.20,
            angularDamping=0.70,
            activationState=p.ACTIVATION_STATE_WAKE_UP,
            physicsClientId=self.client)
        settings = {
            "lateralFriction": 0.9,
            "spinningFriction": 0.005,
            "rollingFriction": 0.0,
            "restitution": 0.0,
            "linearDamping": 0.20,
            "angularDamping": 0.70,
            "compound_body": int(cup),
            "mass_kg": 0.20,
            "bump_half_extents_m": half,
            "bump_offsets_local_m": bump_offsets,
            "bump_count": len(bump_offsets),
            "cup_long_axis_in_robot_base": [0.0, 1.0, 0.0],
            "visible_radius_m": CUP_VISIBLE_RADIUS_M,
            "collision_radius_m": round(collision_radius, 6),
            "collision_padding_m": CUP_COLLISION_PADDING_M,
        }
        self.report["camera_cup_stability"] = dict(settings)
        self.report["notes"].append(
            "camera uprearcup: rigid handle-like bump limits rolling")
        print("[scene] camera uprearcup: rigid anti-roll bump attached",
              flush=True)
        return settings

    def _hand_pinch_region(self, side: str = "right",
                           allow_lowercase_palm: bool = False):
        """``(palm, fingertip centre)`` of this robot's native hand, world frame.

        The historical recipe reads h1_2's ``*_thumb_distal`` /
        ``*_index_intermediate`` / ``*_middle_intermediate`` links by name.  Two robots
        fall outside it: g1 names its hand with digits (``right_hand_index_1_link``) and
        gr1_t2's palm link is ``r_hand_base_link``.  For g1 the old code silently
        returned ``{}``, so the cube stayed at the generic layout point -- outside the
        g1 arm's reach, one more reason "拿不起来".  g1 now falls back to "one pad per
        finger", the same ``hand_link_segment`` rule the grasp filter uses.

        ``allow_lowercase_palm`` keeps the two callers' historical difference: the
        uprearcup recipe lowercased the link names, so gr1_t2's ``r_hand_base_link``
        matched and its cup *was* placed; the pickcube recipe compared raw names, so
        gr1_t2 silently got no placement.  Neither robot's behaviour changes here.
        """
        if self.robot_id is None:
            return None
        prefix = "R_" if side == "right" else "L_"
        by_name = {}
        for index in range(p.getNumJoints(self.robot_id,
                                          physicsClientId=self.client)):
            info = p.getJointInfo(self.robot_id, index,
                                  physicsClientId=self.client)
            if int(index) < 0:
                continue
            link_name = info[12].decode("utf-8", errors="ignore")
            if link_name:
                by_name[link_name] = int(index)
        wanted = [prefix + "thumb_distal",
                  prefix + "index_intermediate",
                  prefix + "middle_intermediate"]
        legacy = [by_name[name] for name in wanted if name in by_name]
        if len(legacy) == len(wanted):
            palm_name = prefix + "hand_base_link"
            if palm_name not in by_name:
                lower_name = palm_name[:1].lower() + palm_name[1:]
                if allow_lowercase_palm and lower_name in by_name:
                    palm_name = lower_name
                else:
                    return None
            palm_index = by_name[palm_name]
            links = legacy
        else:
            # 名字里没有 distal/intermediate 的手（g1：``right_hand_index_1_link``）：
            # 原来的写法在这里静默返回 {}，方块留在通用摆位（g1 臂够不到的地方），
            # 于是「拿不起来」。按 ``hand_link_segment`` 每根手指取一节指尖。
            fallback = {}
            for name, index in by_name.items():
                lower = name.lower()
                if contact_link_side(name) != side:
                    continue
                if not any(finger in lower for finger in ("thumb", "index", "middle")):
                    continue
                segment = hand_link_segment(name)
                if segment not in ("distal", "intermediate"):
                    continue
                finger = next(finger for finger in ("thumb", "index", "middle")
                              if finger in lower)
                rank = 2 if segment == "distal" else 1
                if finger not in fallback or rank > fallback[finger][0]:
                    fallback[finger] = (rank, index)
            links = [index for _rank, index in fallback.values()]
            palm_index = next((index for name, index in by_name.items()
                               if contact_link_side(name) == side
                               and hand_link_segment(name) == "palm"), None)
        if palm_index is None or not links:
            return None

        def centre(link):
            return np.asarray(p.getLinkState(
                self.robot_id, link, computeForwardKinematics=True,
                physicsClientId=self.client)[4], dtype=np.float64)

        return centre(palm_index), np.mean(
            np.stack([centre(link) for link in links]), axis=0)

    def _place_uprearcup_camera_grasp(self, side: str = "right") -> dict:
        """Move the cup into the open hand's thumb/index/middle pinch region."""
        cup = self.task.objects.get("cup")
        if cup is None or self.robot_id is None:
            return {}
        side = "right" if side == "both" else side
        region = self._hand_pinch_region(side, allow_lowercase_palm=True)
        if region is None:
            return {}
        palm, fingertip_center = region
        target = np.array([
            palm[0] + 0.90 * (fingertip_center[0] - palm[0]),
            0.5 * (palm[1] + fingertip_center[1]),
            self._table_top() + 0.04,
        ])
        table = self.task.objects.get(TABLE_KEY)
        if table is not None:
            low, _high = aabb(self.client, table)
            support_edge = float(target[0] - 0.055)
            if float(low[0]) > support_edge:
                move_body(self.client, table,
                          np.array([support_edge - float(low[0]), 0.0, 0.0]))
                self.report["camera_cup_table_edge_m"] = round(support_edge, 4)
        current, orientation = body_pose(self.client, cup)
        move_body(self.client, cup, target - current)
        details = {
            "side": side,
            "palm_m": palm.tolist(),
            "fingertip_center_m": fingertip_center.tolist(),
            "target_center_m": target.tolist(),
        }
        self.report["camera_cup_pre_grasp"] = details
        print("[scene] camera uprearcup: cup pre-grasp center %s"
              % [round(float(value), 3) for value in target], flush=True)
        return details

    def _place_pickplace_cube_camera_grasp(self, side: str = "right") -> dict:
        """Put the source cube into the same native-hand pinch region."""
        cube = self.task.objects.get("cube")
        if cube is None or self.robot_id is None:
            return {}
        side = "right" if side == "both" else side
        region = self._hand_pinch_region(side)
        if region is None:
            return {}
        palm, fingertip_center = region
        target = np.array([
            palm[0] + 0.90 * (fingertip_center[0] - palm[0]),
            0.5 * (palm[1] + fingertip_center[1]),
            self._table_top() + 0.02,
        ])
        # A 1 cm inward correction keeps the smaller cube inside the verified
        # IK tolerance while remaining inside the native pinch envelope.
        target[0] -= 0.01
        table = self.task.objects.get(TABLE_KEY)
        if table is not None:
            low, _high = aabb(self.client, table)
            support_edge = float(target[0] - 0.055)
            if float(low[0]) > support_edge:
                move_body(self.client, table,
                          np.array([support_edge - float(low[0]), 0.0, 0.0]))
                self.report["camera_pickplace_table_edge_m"] = round(
                    support_edge, 4)
        current, orientation = body_pose(self.client, cube)
        move_body(self.client, cube, target - current)
        details = {
            "side": side,
            "palm_m": palm.tolist(),
            "fingertip_center_m": fingertip_center.tolist(),
            "target_center_m": target.tolist(),
        }
        self.report["camera_cube_pre_grasp"] = details
        label = "pickplace" if self.name == "pickplacecube" else self.name
        print("[scene] camera %s: cube pre-grasp center %s"
              % (label, [round(float(value), 3) for value in target]), flush=True)
        return details

    def _place_balltrashcan_camera(self, side: str = "right") -> dict:
        """Place the grasp ball in the native pinch center and fix the target can."""
        ball = self.task.objects.get("ball")
        can = self.task.objects.get("trashcan")
        if ball is None or can is None or self.robot_id is None:
            return {}
        side = "right" if side == "both" else side
        # 用共享的 pinch 区查询（同时认 H1-2 的 ``R_thumb_distal``、GR1-T2 的小写
        # ``r_hand_base_link`` 和 G1 的 ``right_hand_thumb_2_link``）。以前这里写死
        # H1-2 的 link 名，G1 上 ``len(positions) != len(wanted)`` 直接 return {}，
        # 球根本没被摆到预抓位置，留在布局给它的 x=0.396 m（g1 腕只到 0.266 m，抓不到）。
        region = self._hand_pinch_region(side, allow_lowercase_palm=True)
        if region is None:
            return {}
        palm, fingertip_center = region
        orientations = {}
        target = np.array([
            palm[0] + 0.90 * (fingertip_center[0] - palm[0]),
            0.5 * (palm[1] + fingertip_center[1]),
            self._table_top() + 0.03,  # Ball radius; keep its bottom on the table.
        ])
        # 球必须落在腕够得着的带里：预抓点如果超出舒适半径，就沿肩→球方向拉回来，
        # 桌子跟着球走（2026-12-06 现场：球被放到 0.396 m，而 g1 腕只到 0.266 m）。
        if self.shoulder is not None and self.reach:
            comfort = 0.80 * float(self.reach)
            centre = np.asarray(self.shoulder[:2], dtype=float)
            offset = target[:2].astype(float) - centre
            distance = float(np.linalg.norm(offset))
            if distance > comfort and distance > 1e-9:
                target[:2] = centre + offset * (comfort / distance)
                self.report["camera_ball_pull_in_m"] = round(
                    distance - comfort, 4)
        collision_shell = None
        table = self.task.objects.get(TABLE_KEY)
        table_edge_margin = None
        if table is not None:
            low, high = aabb(self.client, table)
            margin = BALL_TABLE_EDGE_MARGIN_M
            table_edge_margin = margin
            support_margin = 0.03
            support_edge = float(target[0] - support_margin)
            if float(low[0]) > support_edge:
                move_body(self.client, table,
                          np.array([support_edge - float(low[0]), 0.0, 0.0]))
                low, high = aabb(self.client, table)
            target[0] = min(max(target[0], float(low[0]) + support_margin),
                            float(high[0]) - margin)
            target[1] = min(max(target[1], float(low[1]) + margin),
                            float(high[1]) - margin)
            target[2] = float(high[2]) + 0.03
            support_edge = float(target[0] - margin)
            if float(low[0]) > support_edge:
                move_body(self.client, table,
                          np.array([support_edge - float(low[0]), 0.0, 0.0]))
        current, orientation = body_pose(self.client, ball)
        ball_delta = np.asarray(target, dtype=float) - np.asarray(
            current, dtype=float)
        move_body(self.client, ball, ball_delta)
        collision_shell = add_sphere_collision_shell(
            self.client, ball, padding_m=BALL_COLLISION_PADDING_M)
        if collision_shell is not None:
            ball = int(collision_shell["body"])
            self.task.objects["ball"] = ball
        p.changeDynamics(
            ball, -1,
            rollingFriction=TASK05_OBJECT_ROLLING_FRICTION,
            spinningFriction=TASK05_OBJECT_SPINNING_FRICTION,
            linearDamping=TASK05_OBJECT_LINEAR_DAMPING,
            angularDamping=TASK05_OBJECT_ANGULAR_DAMPING,
            restitution=0.0,
            activationState=p.ACTIVATION_STATE_WAKE_UP,
            physicsClientId=self.client)
        can_position, can_orientation = body_pose(self.client, can)
        # 目标（垃圾桶）位置不动：只把它摆到桌面上（2026-12-06 现场：
        # 「固定目标垃圾桶位置不动，不止场景 6，其他场景一样」）。以前这里会往左/往前
        # 各挪 10 cm / 6 cm，再加上「桶跟着球一起挪」，同一个目标每场位置都不同。
        previous_can_y = float(can_position[1])
        previous_can_x = float(can_position[0])
        target_can_y = previous_can_y
        target_can_x = previous_can_x
        actual_left_shift = 0.0
        actual_forward_shift = 0.0
        # Tangential wall panels around a 67 mm inner radius.  The 60 mm ball
        # keeps ample clearance while the task still requires it to fall inside.
        wall_half = [0.008, 0.032, 0.0675]
        bottom_half = [0.075, 0.075, 0.0075]
        wall_positions = []
        wall_orientations = []
        for angle in np.arange(8) * (np.pi / 4.0):
            wall_positions.append([
                float(0.075 * np.cos(angle)),
                float(0.075 * np.sin(angle)),
                0.0])
            wall_orientations.append(
                p.getQuaternionFromEuler([0.0, 0.0, float(angle)]))
        shape_types = [p.GEOM_BOX] * 9
        half_extents = [bottom_half] + [wall_half] * 8
        frame_positions = [[0.0, 0.0, -0.0675]] + wall_positions
        frame_orientations = [[0.0, 0.0, 0.0, 1.0]] + wall_orientations
        collision = p.createCollisionShapeArray(
            shapeTypes=shape_types,
            halfExtents=half_extents,
            collisionFramePositions=frame_positions,
            collisionFrameOrientations=frame_orientations,
            physicsClientId=self.client)
        visual = p.createVisualShapeArray(
            shapeTypes=shape_types,
            halfExtents=half_extents,
            rgbaColors=[[0.3, 0.3, 0.3, 1.0]] * 9,
            visualFramePositions=frame_positions,
            visualFrameOrientations=frame_orientations,
            physicsClientId=self.client)
        p.removeBody(can, physicsClientId=self.client)
        can = p.createMultiBody(
            baseMass=0.0, baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=[float(value) for value in can_position],
            baseOrientation=[float(value) for value in can_orientation],
            physicsClientId=self.client)
        self.task.objects["trashcan"] = can
        p.changeDynamics(can, -1, mass=0.0,
                         lateralFriction=TASK05_CONTAINER_LATERAL_FRICTION,
                         physicsClientId=self.client)
        details = {
            "side": side,
            "palm_m": palm.tolist(),
            "fingertip_center_m": fingertip_center.tolist(),
            "target_center_m": target.tolist(),
            "trashcan_fixed": True,
            "trashcan_hollow": True,
            "wall_count": 8,
            "trashcan_left_shift_m": round(actual_left_shift, 4),
            "trashcan_forward_shift_m": round(actual_forward_shift, 4),
            "grasp_pose": "true_fist",
            "ball_collision_shell": collision_shell,
            "table_edge_margin_m": table_edge_margin,
        }
        self.report["camera_balltrashcan_setup"] = details
        print("[scene] camera balltrashcan: ball pre-grasp %s; trashcan fixed"
              % [round(float(value), 3) for value in target], flush=True)
        return details

    def _place_pottomato_pot_camera(self) -> dict:
        """Use Task 05's fixed-container position and sphere contact profile."""
        pot = self.task.objects.get("pot")
        if pot is None:
            return {}
        table_top = self._table_top()
        position = [
            self._camera_target_x(POTTOMATO_POT_CAMERA_XY_M[0]),
            float(POTTOMATO_POT_CAMERA_XY_M[1]),
            float(table_top) + POTTOMATO_POT_HALF_HEIGHT_M,
        ]
        p.resetBasePositionAndOrientation(
            pot, position, [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client)
        p.resetBaseVelocity(
            pot, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            physicsClientId=self.client)
        p.changeDynamics(
            pot, -1, mass=0.0,
            lateralFriction=TASK05_CONTAINER_LATERAL_FRICTION,
            restitution=0.0,
            physicsClientId=self.client)
        tomato = self.task.objects.get("tomato")
        collision_shell = None
        tomato_start = None
        if tomato is not None:
            if self.robot == "gr1_t2":
                tomato_start = [
                    float(POTTOMATO_GR1_TOMATO_CAMERA_XY_M[0]),
                    float(POTTOMATO_GR1_TOMATO_CAMERA_XY_M[1]),
                    float(table_top) + 0.03,
                ]
                p.resetBasePositionAndOrientation(
                    tomato, tomato_start, [0.0, 0.0, 0.0, 1.0],
                    physicsClientId=self.client)
                p.resetBaseVelocity(
                    tomato, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                    physicsClientId=self.client)
            collision_shell = add_sphere_collision_shell(
                self.client, tomato, padding_m=BALL_COLLISION_PADDING_M)
            if collision_shell is not None:
                tomato = int(collision_shell["body"])
                self.task.objects["tomato"] = tomato
            p.changeDynamics(
                tomato, -1,
                rollingFriction=TASK05_OBJECT_ROLLING_FRICTION,
                spinningFriction=TASK05_OBJECT_SPINNING_FRICTION,
                linearDamping=TASK05_OBJECT_LINEAR_DAMPING,
                angularDamping=TASK05_OBJECT_ANGULAR_DAMPING,
                restitution=0.0,
                activationState=p.ACTIVATION_STATE_WAKE_UP,
                physicsClientId=self.client)
        tomato_residual = None
        if tomato_start is not None:
            ik = self._ik_solver()
            state = self._joint_state()
            try:
                tomato_residual, _side = self._ik_residual_mm(
                    ik, tomato_start, side="right")
            finally:
                for index, value in state.items():
                    p.resetJointState(
                        self.robot_id, index, value,
                        physicsClientId=self.client)
            ik_reach = self.report.get("ik_reach")
            if isinstance(ik_reach, dict):
                ik_reach.setdefault("objects", {}).setdefault(
                    "tomato", {}).update({
                        "residual_mm": round(tomato_residual, 1),
                        "side": "right",
                    })
                ik_reach["ok"] = all(
                    float(item.get("residual_mm", float("inf"))) <= 15.0
                    for item in ik_reach["objects"].values())
        details = {
            "pot_fixed": True,
            "pot_position_m": position,
            "position_xy_m": list(POTTOMATO_POT_CAMERA_XY_M),
            "position_source": "camera_balltrashcan_initial",
            "resting_height_m": POTTOMATO_POT_HALF_HEIGHT_M,
            "tomato_collision_shell": collision_shell,
            "tomato_position_m": tomato_start,
            "tomato_position_source": (
                "GR1 reachable right-hand camera start"
                if tomato_start is not None else None),
            "tomato_start_ik_residual_mm": (
                None if tomato_residual is None
                else round(float(tomato_residual), 2)),
            "object_dynamics": {
                "lateral_friction": TASK05_OBJECT_LATERAL_FRICTION,
                "spinning_friction": TASK05_OBJECT_SPINNING_FRICTION,
                "rolling_friction": TASK05_OBJECT_ROLLING_FRICTION,
                "linear_damping": TASK05_OBJECT_LINEAR_DAMPING,
                "angular_damping": TASK05_OBJECT_ANGULAR_DAMPING,
            },
        }
        self.report["camera_pottomato_setup"] = details
        print("[scene] camera pottomato: pot fixed at Task 05 trashcan x/y %s"
              % [round(float(value), 4) for value in
                 POTTOMATO_POT_CAMERA_XY_M], flush=True)
        return details

    def _place_pottray_tray_camera(self) -> dict:
        """Fix Task 10's tray at Task 05's verified trashcan tabletop position."""
        tray = self.task.objects.get("tray")
        if tray is None:
            return {}
        position = [
            self._camera_target_x(POTTRAY_TRAY_CAMERA_XY_M[0]),
            float(POTTRAY_TRAY_CAMERA_XY_M[1]),
            float(self._table_top()) + POTTRAY_TRAY_HALF_HEIGHT_M,
        ]
        # 这个 XY 是照任务 5 垃圾桶量的；短臂机器人（g1 腕 0.266 m）在 0.501 m 处
        # 根本够不到（2026-12-06 现场：任务 10 的托盘离桌边太远）。按「肩 + 0.9 × reach」
        # 夹一次，托盘和锅都能落在可达带里。
        if self.shoulder is not None and self.reach:
            limit = 0.90 * float(self.reach)
            shoulder = np.asarray(self.shoulder, dtype=float)
            offset = np.array([position[0], position[1]]) - shoulder[:2]
            distance = float(np.linalg.norm(offset))
            if distance > limit and distance > 1e-9:
                scaled = shoulder[:2] + offset * (limit / distance)
                position[0] = float(scaled[0])
                position[1] = float(scaled[1])
                self.report["camera_pottray_reach_clamped_m"] = round(
                    distance - limit, 4)
        p.resetBasePositionAndOrientation(
            tray, position, [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client)
        p.resetBaseVelocity(
            tray, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            physicsClientId=self.client)
        p.changeDynamics(
            tray, -1, mass=0.0,
            lateralFriction=TASK05_CONTAINER_LATERAL_FRICTION,
            restitution=0.0, physicsClientId=self.client)
        details = {
            "tray_fixed": True,
            "tray_position_m": position,
            "position_xy_m": list(POTTRAY_TRAY_CAMERA_XY_M),
            "position_source": "camera_balltrashcan_initial",
        }
        self.report["camera_pottray_setup"] = details
        print("[scene] camera pottray: tray fixed at Task 05 trashcan x/y %s"
              % [round(float(value), 4) for value in
                 POTTRAY_TRAY_CAMERA_XY_M], flush=True)
        return details

    def _place_ballmug_camera(self, side: str = "right") -> dict:
        """Place Task 06 at the measured ball grasp center and fix the cup."""
        ball = self.task.objects.get("ball")
        mug = self.task.objects.get("mug")
        if ball is None or mug is None or self.robot_id is None:
            return {}
        side = "right" if side == "both" else side
        # 共享的 pinch 区查询（认 H1-2 / GR1-T2 的小写名和 G1 的数字名）。以前写死
        # H1-2 的 link 名，G1 上直接 return {}，球留在布局给的 x=0.45 m，够不着。
        region = self._hand_pinch_region(side, allow_lowercase_palm=True)
        if region is None:
            return {}
        palm, fingertip_center = region
        target = np.array([
            palm[0] + 0.90 * (fingertip_center[0] - palm[0]),
            0.5 * (palm[1] + fingertip_center[1]),
            0.0,
        ])
        table = self.task.objects.get(TABLE_KEY)
        table_edge_margin = None
        if table is not None:
            low, high = aabb(self.client, table)
            table_edge_margin = BALL_TABLE_EDGE_MARGIN_M
            support_margin = 0.03
            support_edge = float(target[0] - support_margin)
            if float(low[0]) > support_edge:
                move_body(self.client, table,
                          np.array([support_edge - float(low[0]), 0.0, 0.0]))
                low, high = aabb(self.client, table)
            target[0] = min(
                max(target[0], float(low[0]) + support_margin),
                float(high[0]) - table_edge_margin)
            target[1] = min(
                max(target[1], float(low[1]) + table_edge_margin),
                float(high[1]) - table_edge_margin)
            target[2] = float(high[2]) + 0.03
            support_edge = float(target[0] - table_edge_margin)
            if float(low[0]) > support_edge:
                move_body(self.client, table,
                          np.array([support_edge - float(low[0]), 0.0, 0.0]))

        current, _orientation = body_pose(self.client, ball)
        move_body(self.client, ball, target - current)
        collision_shell = add_sphere_collision_shell(
            self.client, ball, padding_m=BALL_COLLISION_PADDING_M)
        if collision_shell is not None:
            ball = int(collision_shell["body"])
            self.task.objects["ball"] = ball
        p.changeDynamics(
            ball, -1, rollingFriction=0.12, spinningFriction=0.03,
            linearDamping=0.30, angularDamping=1.00, restitution=0.0,
            activationState=p.ACTIVATION_STATE_WAKE_UP,
            physicsClientId=self.client)

        mug_position, _mug_orientation = body_pose(self.client, mug)
        # 目标（杯子）位置不动：只把它摆到桌面上（2026-12-06 现场：
        # 「固定目标位置不动，不止场景 6，其他场景一样」）。以前这里还会往前/往左
        # 各挪 3 cm / 10 cm，目标位置每场都不一样。
        target_mug_x = float(mug_position[0])
        target_mug_y = float(mug_position[1])
        target_mug_z = float(mug_position[2])
        if table is not None:
            _low, high = aabb(self.client, table)
            target_mug_z = float(high[2]) + 0.05
        p.resetBasePositionAndOrientation(
            mug, [target_mug_x, target_mug_y, target_mug_z],
            [0.0, 0.0, 0.0, 1.0], physicsClientId=self.client)
        p.changeDynamics(
            mug, -1, mass=0.0, lateralFriction=1.0, restitution=0.0,
            physicsClientId=self.client)

        details = {
            "side": side,
            "palm_m": palm.tolist(),
            "fingertip_center_m": fingertip_center.tolist(),
            "target_center_m": target.tolist(),
            "mug_position_m": [target_mug_x, target_mug_y, target_mug_z],
            "mug_upright": True,
            "mug_fixed": True,
            "mug_side_shift_m": 0.0,
            "mug_forward_shift_m": 0.0,
            "grasp_pose": "true_fist",
            "ball_collision_shell": collision_shell,
            "table_edge_margin_m": table_edge_margin,
        }
        self.report["camera_ballmug_setup"] = details
        print("[scene] camera ballmug: ball pre-grasp %s; mug fixed upright"
              % [round(float(value), 3) for value in target], flush=True)
        return details

    def _place_pushcube_target_camera(self) -> dict:
        """Keep the goal away from the near table edge and on the body centreline."""
        cube = self.task.objects.get("cube")
        target = self.task.objects.get("target")
        table = self.task.objects.get(TABLE_KEY)
        if cube is None or target is None:
            return {}
        if self.robot == "g1" and self.shoulder is not None:
            cube_low, cube_high = aabb(self.client, cube)
            target_low, target_high = aabb(self.client, target)
            table_top = self._table_top()
            cube_center = np.array([
                float(self.shoulder[0] + 0.24),
                float(self.shoulder[1] - 0.15),
                float(table_top + 0.5 * (cube_high[2] - cube_low[2])),
            ])
            target_center = np.array([
                float(self.shoulder[0] + 0.24),
                float(self.shoulder[1] - 0.05),
                float(table_top + 0.5 * (target_high[2] - target_low[2])),
            ])
            for body, wanted in ((cube, cube_center), (target, target_center)):
                _current, orientation = body_pose(self.client, body)
                p.resetBasePositionAndOrientation(
                    body, [float(value) for value in wanted],
                    [float(value) for value in orientation],
                    physicsClientId=self.client)

            table_shift = np.zeros(3)
            if table is not None:
                table_low, _table_high = aabb(self.client, table)
                required_edge = min(
                    cube_center[0] - 0.5 * (cube_high[0] - cube_low[0]),
                    target_center[0] - 0.5 * (target_high[0] - target_low[0]),
                ) - 0.01
                if float(table_low[0]) > required_edge:
                    table_shift[0] = required_edge - float(table_low[0])
                    move_body(self.client, table, table_shift)
                    for body in self.extra_bodies:
                        move_body(self.client, body, table_shift)

            ik = self._ik_solver()
            state = self._joint_state()
            try:
                cube_residual, cube_side = self._ik_residual_mm(
                    ik, cube_center, side="right")
                target_residual, target_side = self._ik_residual_mm(
                    ik, target_center, side="right")
            finally:
                for index, value in state.items():
                    p.resetJointState(
                        self.robot_id, index, value,
                        physicsClientId=self.client)
            final_ik = {
                "cube": {
                    "residual_mm": round(cube_residual, 1),
                    "side": cube_side,
                },
                "target": {
                    "residual_mm": round(target_residual, 1),
                    "side": target_side,
                },
                "ok": max(cube_residual, target_residual) <= 30.0,
            }
            self.report["ik_reach"].update({
                "tolerance_mm": 30.0,
                "objects": {
                    key: dict(value)
                    for key, value in final_ik.items() if key != "ok"
                },
                "ok": final_ik["ok"],
                "source": "camera_pushcube_g1",
            })
            details = {
                "cube_center_m": cube_center.tolist(),
                "target_center_m": target_center.tolist(),
                "cube_target_distance_m": round(float(np.linalg.norm(
                    target_center[:2] - cube_center[:2])), 4),
                "table_shift_x_m": round(float(table_shift[0]), 4),
                "ik_reach": final_ik,
            }
            self.report["camera_pushcube_target"] = details
            print("[scene] camera pushcube G1: cube %s target %s; IK %.1f / %.1f mm"
                  % ([round(float(value), 3) for value in cube_center],
                     [round(float(value), 3) for value in target_center],
                     cube_residual, target_residual), flush=True)
            return details
        cube_pos, _ = body_pose(self.client, cube)
        target_pos, target_orn = body_pose(self.client, target)
        desired_x = float(cube_pos[0]) + 0.05
        desired_y = 0.03
        low = high = None
        if table is not None:
            low, high = aabb(self.client, table)
            desired_x = max(desired_x, float(low[0]) + 0.14)
            desired_x = min(desired_x, float(high[0]) - 0.14)
            desired_y = min(
                max(desired_y, float(low[1]) + 0.14),
                float(high[1]) - 0.14,
            )
        new_position = [desired_x, desired_y, float(target_pos[2])]
        p.resetBasePositionAndOrientation(
            target, new_position, [float(value) for value in target_orn],
            physicsClientId=self.client)
        details = {
            "target_center_m": new_position,
            "near_edge_clearance_m": (
                None if low is None
                else round(float(new_position[0] - low[0]), 4)),
            "centerline_error_m": round(abs(float(new_position[1])), 4),
            "cube_target_distance_m": round(float(np.linalg.norm(
                np.asarray(new_position[:2], dtype=np.float64)
                - np.asarray(cube_pos[:2], dtype=np.float64))), 4),
        }
        self.report["camera_pushcube_target"] = details
        print("[scene] camera pushcube target %s (edge clearance %.3f m)"
              % ([round(float(value), 3) for value in new_position],
                 details["near_edge_clearance_m"] or 0.0), flush=True)
        return details


    def _pull_into_ik_workspace(self, tolerance_mm: float = 15.0,
                                max_shift_m: float = 0.30, rounds: int = 3,
                                side: str = None,
                                comfort_fraction: float = 0.80,
                                group_touch: float = 0.08) -> None:

        """把够不着的物体组沿「在桌面上就近挪」的方向试，直到**真 IK** 残差合格。

        为什么必须用 IK 而不是半径：``solve_shift`` 假设工作域是一个球，实测这台臂的
        可达区是一条斜带（``outputs/tmp_probe/workspace2.txt``：y=+0.10 一带残差 3-14 mm，
        y=-0.20 一带要到 x≈0.52 才 8 mm），球半径 0.55 m 上的点有一大半 IK 到不了
        （pushcube 的方块在 0.51 m 处残差 58-81 mm）。批次 2 的 ``in_reach`` 因此是乐观的。
        """
        if self.robot_id is None or not self.robot:
            return
        keys = self._reach_keys()
        if not keys:
            return

        ik = self._ik_solver()
        state = self._joint_state()
        try:
            groups = self._touch_groups(touch=float(group_touch))
            table = self.task.objects.get(TABLE_KEY)
            if table is not None:
                low, high = aabb(self.client, table)
            else:
                low, high = np.array([0.2, -0.8, 0.0]), np.array([1.2, 0.8, 1.0])
            ring = (0.02, 0.04, 0.07, 0.10, 0.14, 0.19, 0.25)
            angles = (0.0, 0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.57, -1.57,
                      2.09, -2.09, 2.62, -2.62, np.pi)
            # 「够得着」还不够：贴着可达边界（≈0.9 reach）的点虽然残差合格，但手臂伸直后
            # 没有余量从上方接近物体（实测 pushcube 的 hover 航点因此差 0.19 m）。
            # 所以还要求离肩不超过 0.80 * reach —— 留出肘部弯曲的余量。
            comfort = ((float(comfort_fraction) * float(self.reach))
                       if self.reach else None)

            moved = {}
            for group in groups:
                group = [key for key in group if key in keys]
                if not group:
                    continue
                for _round in range(int(rounds)):
                    worst_key, worst_value = None, 0.0
                    for key in group:
                        point = body_pose(self.client, self.task.objects[key])[0]
                        residual, _side = self._ik_residual_mm(ik, point, side=side)
                        far = (comfort is not None and self.shoulder is not None
                               and float(np.linalg.norm(np.asarray(point, dtype=float)
                                                        - self.shoulder)) > comfort)
                        if residual <= tolerance_mm and not far:
                            continue
                        score = residual if residual > tolerance_mm else tolerance_mm + 1.0
                        if score > worst_value:
                            worst_key, worst_value = key, score
                    if worst_key is None:
                        break

                    point = body_pose(self.client, self.task.objects[worst_key])[0]
                    chosen = None
                    for radius in ring:
                        if radius > max_shift_m:
                            break
                        for angle in angles:
                            delta = np.array([radius * np.cos(angle),
                                              radius * np.sin(angle), 0.0])
                            probe = np.asarray(point, dtype=float) + delta
                            if not (low[0] + 0.05 <= probe[0] <= high[0] - 0.05
                                    and low[1] + 0.05 <= probe[1] <= high[1] - 0.05):
                                continue
                            residual, _side = self._ik_residual_mm(ik, probe, side=side)
                            near = (comfort is None or self.shoulder is None
                                    or float(np.linalg.norm(
                                        np.asarray(probe, dtype=float) - self.shoulder))
                                    <= comfort)
                            if residual <= tolerance_mm and near:
                                chosen = delta
                                break
                        if chosen is not None:
                            break
                    if chosen is None:
                        message = ("ik workspace: %s 在 %.2f m 半径内找不到可达点（残差 %.0f mm）"
                                   % (worst_key, max_shift_m, worst_value))
                        self.report["notes"].append(message)
                        print("[scene] " + message, flush=True)
                        break
                    for key in group:
                        move_body(self.client, self.task.objects[key], chosen)
                    moved[worst_key] = round(float(moved.get(worst_key, 0.0)
                                                   + np.linalg.norm(chosen)), 4)
                    print("[scene] ik workspace: moved %s by %.3f m (was %.0f off)"
                          % (worst_key, float(np.linalg.norm(chosen)), worst_value),
                          flush=True)

            self._separate()
            final = {}
            for key in keys:
                point = body_pose(self.client, self.task.objects[key])[0]
                residual, side = self._ik_residual_mm(ik, point)
                final[key] = {"residual_mm": round(residual, 1), "side": side}
            self.report["ik_reach"] = {
                "tolerance_mm": float(tolerance_mm),
                "moved": moved,
                "objects": final,
                "ok": all(item["residual_mm"] <= tolerance_mm for item in final.values()),
            }
        finally:
            for index, value in state.items():
                p.resetJointState(self.robot_id, index, value,
                                  physicsClientId=self.client)

    def _cover_objects_with_table(self, margin: float = 0.01) -> None:
        """Keep every task body over the support slab without moving the slab inward."""
        table = self.task.objects.get(TABLE_KEY)
        if table is None:
            return
        table_low, table_high = aabb(self.client, table)
        shifts = {}
        for group in self._touch_groups():
            points = np.stack([body_pose(self.client, self.task.objects[key])[0]
                               for key in group])
            group_low = np.min(points, axis=0)
            group_high = np.max(points, axis=0)
            delta = np.zeros(3)
            for axis in (0, 1):
                low = float(table_low[axis]) + float(margin)
                high = float(table_high[axis]) - float(margin)
                if float(group_low[axis]) < low:
                    delta[axis] = low - float(group_low[axis])
                elif float(group_high[axis]) > high:
                    delta[axis] = high - float(group_high[axis])
            if float(np.linalg.norm(delta[:2])) <= 1e-9:
                continue
            for key in group:
                move_body(self.client, self.task.objects[key], delta)
            shifts["+".join(group)] = [
                round(float(delta[0]), 4), round(float(delta[1]), 4)]
        if shifts:
            self.report["table_cover"] = {"object_shifts_xy_m": shifts}

    def _bind_rigid_parts(self) -> None:
        """Attach task-authored rigid sub-bodies at their current transforms."""
        for parent_key, child_key in SCENE_RIGID_PAIRS.get(self.name, ()):
            parent = self.task.objects.get(parent_key)
            child = self.task.objects.get(child_key)
            if parent is None or child is None:
                continue
            parent_pos, parent_orn = body_pose(self.client, parent)
            child_pos, child_orn = body_pose(self.client, child)
            inverse_pos, inverse_orn = p.invertTransform(parent_pos, parent_orn)
            rel_pos, rel_orn = p.multiplyTransforms(
                inverse_pos, inverse_orn, child_pos, child_orn)
            constraint = p.createConstraint(
                parent, -1, child, -1, p.JOINT_FIXED, [0, 0, 0],
                parentFramePosition=[float(value) for value in rel_pos],
                childFramePosition=[0.0, 0.0, 0.0],
                parentFrameOrientation=[float(value) for value in rel_orn],
                childFrameOrientation=[0.0, 0.0, 0.0, 1.0],
                physicsClientId=self.client)
            p.setCollisionFilterPair(
                parent, child, -1, -1, 0, physicsClientId=self.client)
            self.extra_constraints.append(constraint)
            self.report["rigid_bindings"].append(
                {"parent": parent_key, "child": child_key})

    def _move_bimanual_pot_closer(self) -> None:
        """Move the welded assembly and keep its footprint on the table."""
        keys = ("pot", *(child for _, child in SCENE_RIGID_PAIRS["potbimanual"]))
        offset = (-0.10, 0.0, 0.0)
        for key in keys:
            move_body(self.client, self.task.objects[key], offset)

        table = self.task.objects[TABLE_KEY]
        table_near_x = float(aabb(self.client, table)[0][0])
        pot_near_x = min(float(aabb(self.client, self.task.objects[key])[0][0])
                         for key in keys)
        table_dx = min(0.0, pot_near_x - 0.01 - table_near_x)
        if table_dx < 0.0:
            move_body(self.client, table, (table_dx, 0.0, 0.0))
            self._bench()
        self.report["potbimanual_offset"] = {
            "objects": list(keys), "delta_xyz_m": list(offset),
            "table_dx_m": round(table_dx, 4),
        }

    def increase_pushcube_table_clearance(self, *, side: str) -> None:
        """Increase the final robot-to-table gap after camera layout adjustments."""
        table = self.task.objects[TABLE_KEY]
        edge = float(aabb(self.client, table)[0][0])
        if self.robot == "gr1_t2":
            # Match the near edge of the reference trial with the cube on the table.
            # The default normalization moves it out to 0.29 m with a frozen cube.
            original_edge = 0.2103
            table_shift = [original_edge - edge, 0.0, 0.0]
            for body in (*self.task.objects.values(), *self.extra_bodies):
                move_body(self.client, body, table_shift)
            edge = original_edge
            self.report["camera_table_normalized"]["near_edge_m"] = round(edge, 4)
        base_before = float(body_pose(self.client, self.robot_id)[0][0])
        offset = np.array([-0.10, 0.0, 0.0])
        move_body(self.client, self.robot_id, offset)
        self.shoulder = np.asarray(self.shoulder) + offset

        ik = self._ik_solver()
        table_low, table_high = aabb(self.client, table)
        reach = {}
        hand_side = side if side in ("left", "right") else "right"
        shoulder_y = p.getLinkState(self.robot_id, ik.shoulder_link[hand_side],
                                    physicsClientId=self.client)[4][1]
        points = {key: body_pose(self.client, self.task.objects[key])[0] for key in ("cube", "target")}
        center_y = 0.5 * (points["cube"][1] + points["target"][1])
        shift_y = shoulder_y - center_y
        best_y = 0.0
        for key in ("cube", "target"):
            body = self.task.objects[key]
            point = points[key]
            residual, checked_side = self._ik_residual_mm(ik, point, side=hand_side)
            shift_x = 0.0
            if residual > 15.0:
                low, high = aabb(self.client, body)
                support = float(low[0]) - edge
                # Slide only as far as necessary, with the footprint still supported.
                for amount in np.linspace(0.0, max(0.0, support - 0.01), 7)[1:]:
                    candidate = point - np.array([amount, 0.0, 0.0])
                    candidate_error, _ = self._ik_residual_mm(ik, candidate, side=hand_side)
                    if candidate_error < residual:
                        shift_x, residual = -float(amount), candidate_error
                    if residual <= 15.0:
                        break
                if shift_x:
                    move_body(self.client, body, [shift_x, 0.0, 0.0])
            reach[key] = {"residual_mm": round(residual, 1), "side": checked_side,
                          "object_dx_m": round(shift_x, 4)}
            points[key] = point + [shift_x, 0.0, 0.0]
        bounds = [aabb(self.client, self.task.objects[key]) for key in points]
        shift_y = np.clip(shift_y,
                          table_low[1] + 0.01 - min(low[1] for low, _ in bounds),
                          table_high[1] - 0.01 - max(high[1] for _, high in bounds))
        best_error = max(value["residual_mm"] for value in reach.values())
        if best_error > 15.0:
            for amount in np.linspace(0.0, shift_y, 5)[1:]:
                errors = {key: self._ik_residual_mm(
                    ik, point + [0.0, amount, 0.0], side=hand_side)[0]
                    for key, point in points.items()}
                error = max(errors.values())
                if error < best_error:
                    best_y, best_error = float(amount), error
                    for key, value in errors.items():
                        reach[key]["residual_mm"] = round(value, 1)
                if best_error <= 15.0:
                    break
            if best_y:
                for key in points:
                    move_body(self.client, self.task.objects[key], [0.0, best_y, 0.0])
        self._in_reach()
        self.report["ffg_pushcube_clearance"] = {
            "before_m": round(edge - base_before, 4),
            "after_m": round(edge - body_pose(self.client, self.robot_id)[0][0], 4),
            "robot_dx_m": float(offset[0]),
            "objects_dy_m": round(best_y, 4),
            "ik_reach": reach,
        }
        self.report["criteria_at_reset"] = bool(self.task.check_success())


    # -- 对外 ---------------------------------------------------------------
    def prepare(self, settle_steps: int = SETTLE_STEPS, shift: bool = True,
                bench: bool = True, ik_workspace: bool = False,
                side: str = None, hold_robot: bool = False,
                layout_forward: float = 0.26,
                layout_drop: float = 0.22,
                layout_lateral: float = 0.02,
                layout_side_bias: float = 0.0,
                layout_table_min_x: float = 0.24,
                normalize_table: bool = False,
                camera_pickplace_spacing: bool = False,
                camera_cube_pre_grasp: bool = False,
                camera_cup_stability: bool = False,
                camera_balltrashcan_setup: bool = False,
                 camera_ballmug_setup: bool = False,
                camera_pottomato_setup: bool = False,
                camera_pottray_setup: bool = False,
                ik_comfort_fraction: float = 0.80,
                camera_pushcube_target: bool = False,
                ffg_forward_objects: tuple[str, ...] = (),
                ffg_potbimanual_closer: bool = False,
                ffg_pushcube_clearance: bool = False) -> dict:


        # SCENE_OPS 用的是**作者写的绝对坐标**（0.555 = 柜面 0.55 + 半厚 0.015），
        # 所以必须排在平移之前；平移一次动全部，相对关系不会被拆散。
        self._apply_ops()
        if shift:
            self._shift()
        if bench:
            self._bench()
        self._rest_on_table()
        self._clamp_to_reach()
        self._rest_on_table()
        self._separate()
        self._clamp_to_reach()
        self._compress_to_reach()
        if ik_workspace:
            # 批次 5：球形模型把物体摆到了真 IK 够不到的地方 -> 先按真实臂几何重摆，
            # 再用 IK 残差做最后校正（两步都写进 scene report）
            self._layout_for_arm(forward=float(layout_forward),
                                 drop=float(layout_drop),
                                 lateral=float(layout_lateral),
                                 side_bias=float(layout_side_bias),
                                 table_min_x=float(layout_table_min_x))
            if camera_pickplace_spacing:
                self._separate_pickplace_camera(side=side)
            if camera_cup_stability:
                self._stabilize_uprearcup_camera()
            self._rest_on_table()
            self._separate()
            self._pull_into_ik_workspace(
                side=side, comfort_fraction=float(ik_comfort_fraction),
                group_touch=(0.0 if (camera_pickplace_spacing
                                     or camera_cube_pre_grasp) else 0.08))
            if camera_pickplace_spacing:
                self._separate_pickplace_targets_after_ik(side=side)
        if camera_pushcube_target:
            self._place_pushcube_target_camera()
        self._cover_objects_with_table()
        self._bind_rigid_parts()


        # Camera/replay actions only address arm + hand joints. Without holding the
        # rest of the body, gravity folds the legs into the arm path and the arm gets
        # blocked by its own robot before the task starts.
        settle_frozen = self._freeze_task_objects_for_settle(freeze_pushcube=ffg_pushcube_clearance)
        try:
            self._settle(
                settle_steps, hold=(ik_workspace or hold_robot))
        finally:
            self._restore_settle_objects(settle_frozen)
        self.report["settle_objects_frozen"] = {
            "objects": sorted(settle_frozen),
        }


        # 静置后物体可能被挤出去几厘米（锅被两个手柄推），最后再收一次；
        # 只动 x/y、不再跑物理，drift 记的是"收之前"的漂移，不掩饰。
        clamp_exclusions = []
        if camera_pickplace_spacing:
            clamp_exclusions.extend(("plate", "cube"))
        elif camera_cube_pre_grasp:
            clamp_exclusions.append("cube")
        if camera_cup_stability:
            clamp_exclusions.append("cup")
        if camera_balltrashcan_setup:
            clamp_exclusions.extend(("ball", "trashcan"))
        if camera_ballmug_setup:
            clamp_exclusions.extend(("ball", "mug"))
        if camera_pushcube_target and self.robot == "g1":
            # These final points already passed the real right-arm IK check.
            clamp_exclusions.extend(("cube", "target"))
        self._clamp_to_reach(exclude_keys=tuple(clamp_exclusions))
        if camera_pickplace_spacing:
            self._place_pickplace_cube_camera_grasp(side=side or "right")
        elif camera_cube_pre_grasp:
            self._place_pickplace_cube_camera_grasp(side=side or "right")
        if camera_cup_stability:
            # 杯子放到「掌心→指尖」的预抓位置（和 pickplace 的方块同一条规则），
            # 但只在布局给出的位置腕够不着时才做：g1 的腕只有 0.266 m，杯子被布局
            # 放在肩前 0.38 m（残差 102 mm）；h1_2 / gr1_t2 本来就够得着，不动。
            cup_entry = ((self.report.get("ik_reach") or {}).get(
                "objects") or {}).get("cup") or {}
            if float(cup_entry.get("residual_mm") or 0.0) > 15.0:
                self._place_uprearcup_camera_grasp(side=side or "right")
        if camera_balltrashcan_setup:
            self._place_balltrashcan_camera(side=side or "right")
        if camera_ballmug_setup:
            self._place_ballmug_camera(side=side or "right")
        if camera_pottomato_setup:
            self._place_pottomato_pot_camera()
        if camera_pottray_setup:
            self._place_pottray_tray_camera()
        # 目标物体（盘/桶/杯/锅/托盘/目标区）都要够得着：超出去就在摆场时整组
        # （目标 + 桌子）沿「肩 → 目标」拉一次。已经够得着的不动。
        targets = tuple(key for key in CAMERA_TARGET_KEYS
                        if key in self.task.objects)
        if normalize_table and targets:
            self._pull_target_into_reach(targets, max_shift_m=0.32)
        if normalize_table:
            self._normalize_camera_table()
            # 桌子被夹到统一参数之后，落地支撑要跟着重建，别在桌子和支撑之间留缝。
            self._bench()
        if ffg_forward_objects:
            offset = (G1_FFG_OBJECT_FORWARD_M, 0.0, 0.0)
            for key in ffg_forward_objects:
                move_body(self.client, self.task.objects[key], offset)
            self.report["ffg_object_offset"] = {
                "objects": list(ffg_forward_objects), "delta_xyz_m": list(offset),
            }
        if ffg_potbimanual_closer:
            self._move_bimanual_pot_closer()
        if (camera_cup_stability or camera_balltrashcan_setup
                or camera_ballmug_setup or camera_pottomato_setup
                or camera_pottray_setup or ffg_forward_objects
                or ffg_potbimanual_closer):
            # 预抓/固定位置落定后再量一次，别让 report 里留着布局阶段的旧残差。
            self._refresh_ik_reach()
        self._in_reach()
        self.report["criteria_at_reset"] = bool(self.task.check_success())
        return self.report

    def cleanup(self) -> None:
        for constraint in self.extra_constraints:
            try:
                p.removeConstraint(constraint, physicsClientId=self.client)
            except p.error:
                pass
        self.extra_constraints = []
        for body in self.extra_bodies:
            try:
                p.removeBody(body, physicsClientId=self.client)
            except p.error:
                pass
        self.extra_bodies = []


# ---------------------------------------------------------------------------
# trial runner
# ---------------------------------------------------------------------------
def shift_oracle(ops, dz: float) -> list:
    """把 ORACLE 里**绝对 z** 的 op 抬 dz —— 场景层抬了多少，判据的绝对量就跟着抬多少。

    不这么做的话，``pickcube``（``cube z > 0.66``）这类判据会被场景层"抬坏"，
    ``--verify`` 会误报成 NOT_TRIGGERABLE。
    """
    out = []
    for op in ops:
        kind = op[0]
        if kind == "set_z":
            out.append(("set_z", op[1], float(op[2]) + dz))
        elif kind == "set_pos":
            out.append(("set_pos", op[1], (op[2][0], op[2][1], float(op[2][2]) + dz)))
        elif kind == "upright":
            out.append(("upright", op[1], float(op[2]) + dz))
        else:
            out.append(op)
    return out


def sample_reach(client: int, body: int, robot: str, samples: int = 1200,
                 seed: int = 0) -> dict:
    """用 FK 采样量**真实**可达半径：``{side: 从肩关节到腕点的最大距离}``。

    为什么不能用连杆和：``measure_arm`` 原来把「肩 link 原点到肘」+「肘到腕」当半径
    （h1_2 = 0.5527 m），但那两段在静止位姿下并**不共线**，实测伸直也只有 0.4067 m
    （``outputs/tmp_probe/limits.txt``）；按 0.55 m 摆出来的物体，IK 残差 58-81 mm，
    手臂根本够不到（``outputs/tmp_probe/workspace2.txt``：y=-0.20 一带要 x≈0.52 才 8 mm）。
    这里按 URDF 限位随机采样 7 个臂关节，直接量腕点离肩多远 —— 这才是 IK 能用的球。
    """
    from teleoperation.simulation.arm_ik import PyBulletArmIK

    ik = PyBulletArmIK(body, client, robot_type=robot)
    rng = np.random.RandomState(int(seed))
    limits = {}
    for side in ik.arm:
        limits[side] = [(index, float(info[8]), float(info[9]))
                        for index, info in zip(ik.indices, ik.infos)
                        if index in {joint for joint, _name in ik.arm[side]}]
    best = {side: 0.0 for side in ik.arm}
    centre = {}
    neutral = {}
    for side in ik.arm:
        for index, _low, _high in limits[side]:
            neutral[index] = float(p.getJointState(body, index,
                                                   physicsClientId=client)[0])
        centre[side] = [round(float(v), 4) for v in ik.arm_points(side)["upper"]]
    try:
        for _ in range(int(samples)):
            for side in ik.arm:
                for index, low, high in limits[side]:
                    if not (low == low and high == high) or high <= low:
                        low, high = -3.14, 3.14
                    p.resetJointState(body, index, float(rng.uniform(low, high)),
                                      physicsClientId=client)
                points = ik.arm_points(side)
                radius = float(np.linalg.norm(np.asarray(points["wrist"])
                                              - np.asarray(points["upper"])))
                best[side] = max(best[side], radius)
    finally:
        for index, value in neutral.items():
            p.resetJointState(body, index, value, physicsClientId=client)
    return {"reach": {side: round(value, 4) for side, value in best.items()},
            "centre": centre}



def measure_arm(robot: str) -> dict:
    """两肩中点 + 单臂臂长（上臂 + 前臂），**半径用 FK 采样量**（见 ``sample_reach``）。

    用**两肩中点**而不是某一侧：``pushcube`` 的方块在 y=-0.2，离左肩 0.4 m、离右肩 0.0 m，
    只取"第一个 shoulder_pitch"会把可达判成不可达（实测 dz 被逼到 +1.00 m，台面抬到肩高）。
    """
    cached = _ARM_CACHE.get(str(robot))
    if cached is not None:
        return dict(cached)
    from teleoperation.simulation import RobotLoader


    client = p.connect(p.DIRECT)
    try:
        audit.fresh(client, ground=False)
        body = RobotLoader(client).load_robot(robot)["robot"]
        points = audit.link_points(client, body)
        sampled = sample_reach(client, body, robot)
    finally:
        p.disconnect(client)

    low = {name.lower(): point for name, point in points.items()}
    shoulders = {name: point for name, point in low.items()
                 if "shoulder" in name and "pitch" in name}
    if not shoulders:
        shoulders = {name: point for name, point in low.items() if "shoulder" in name}
    elbows = {name: point for name, point in low.items() if "elbow" in name}
    wrists = {name: point for name, point in low.items() if "wrist" in name}
    if not shoulders or not elbows or not wrists:
        return {"robot": robot, "reach_m": None, "shoulder_m": None}
    upper = fore = 0.0
    for side in ("left", "right"):
        near_shoulder = [point for name, point in shoulders.items() if side in name]
        near_elbow = [point for name, point in elbows.items() if side in name]
        near_wrist = [point for name, point in wrists.items() if side in name]
        if near_shoulder and near_elbow and near_wrist:
            length = (float(np.linalg.norm(near_elbow[0] - near_shoulder[0]))
                      + float(np.linalg.norm(near_wrist[0] - near_elbow[0])))
            if length > upper + fore:
                upper = float(np.linalg.norm(near_elbow[0] - near_shoulder[0]))
                fore = float(np.linalg.norm(near_wrist[0] - near_elbow[0]))
    if upper + fore <= 0.0:
        first_shoulder = next(iter(shoulders.values()))
        first_elbow = next(iter(elbows.values()))
        first_wrist = next(iter(wrists.values()))
        upper = float(np.linalg.norm(first_elbow - first_shoulder))
        fore = float(np.linalg.norm(first_wrist - first_elbow))
    centre = np.mean(np.stack(list(shoulders.values())), axis=0)
    reach_sampled = max(sampled["reach"].values()) if sampled["reach"] else 0.0
    centres = [np.asarray(point, dtype=float) for point in sampled["centre"].values()]
    if centres:
        # 采样半径是**从肩关节轴**量出来的，中心必须用同一个点（不是名字匹配到的肩 link）
        centre = np.mean(np.stack(centres), axis=0)
    result = {"robot": robot,
              "reach_m": round(reach_sampled, 4) if reach_sampled > 0.0
              else round(upper + fore, 4),
              "reach_sampled_m": sampled["reach"],
              "reach_link_sum_m": round(upper + fore, 4),
              "upper_m": round(upper, 4),
              "fore_m": round(fore, 4),
              "shoulder_m": [round(float(v), 4) for v in centre],
              "shoulders": {name: [round(float(v), 4) for v in point]
                            for name, point in shoulders.items()}}
    _ARM_CACHE[str(robot)] = dict(result)
    return result



#: ``measure_arm`` 每次要跑一遍 FK 采样（~2 s），同一个进程里同一台机器人只量一次
_ARM_CACHE: dict = {}



#: 腕部可达半径小于它就按「短臂」处理（g1 实测 0.266 m；h1_2 0.408 / gr1_t2 0.429）。
#: 相机场景里的「容器目标」：它们不参与抓取，但手要能伸到上面把东西放进去。
#: 摆场时若超出腕可达带，就整组（目标 + 桌子）往机器人这边拉一次（见
#: ``_pull_target_into_reach``）；运行时不再移动。盘/目标区不在这里 —— 它们是
#: 地面标记，位置本来就贴着手，拉它们只会白白改变任务几何。
CAMERA_TARGET_KEYS = ("trashcan", "mug", "pot", "tray")
#: 目标物体拉近后，中心在 x 上不许越过这条线（米），免得被拉到机器人怀里。
CAMERA_TARGET_MIN_X_M = 0.16
#: 只在「差得足够多」时才拉（米）：残差 20-30 mm 的标记物不值得改几何。
TARGET_PULL_MIN_SHORTFALL_M = 0.05
#: 相机场景里容器目标（托盘/锅/桶/杯）离桌边的位置：**和前面任务的目标一样**。
#: 任务 1 的目标区实测 x=0.274、任务 3 的盘子 0.321，取 0.27 作为统一值；
#: 长臂机器人（h1_2 / gr1_t2）沿用原来的固定坐标，行为不变。
CAMERA_TARGET_X_M = 0.27
#: 所有相机场景统一的桌面参数（2026-12-06 现场：30 个任务的桌距/桌高必须一致）。
#: 顶面 = 肩 - 0.18 m；近沿 x = 0.29 m（有物体比这更靠前时，台面跟着延长到物体后面）。
CAMERA_TABLE_DROP_M = 0.18
CAMERA_TABLE_NEAR_EDGE_M = 0.29
CAMERA_TABLE_OBJECT_MARGIN_M = 0.05
#: 目标物体被拉近之后，桌子的近沿至少留在这里（米），免得台面切进机器人身体。
TARGET_TABLE_MIN_EDGE_M = 0.12
#: 短臂机器人的 ``pickplacecube`` 目标盘要按比例往里收，否则腕根本够不到盘心。
SHORT_ARM_REACH_M = 0.30
#: 摄像头帧率的名义值（`frame_dt` 拿不到真实间隔时才用）：媒体管道实测 19-21 fps
CAMERA_NOMINAL_FPS = 20.0
#: 一个摄像头帧对应多少个物理步（12 步 = 0.05 s 仿真，与 20 fps 的相机同节奏）
CAMERA_SUBSTEPS = 12
#: 抓起来多少米之后补一张「物体已经离台」的过程图（``process/lift/``）。
#:
#: 为什么需要（2026-12-06 现场）：``process/grasp/`` 那张是在**接触/焊接建立的那一帧**
#: 拍的，那时物体还躺在台面上；论文要的是「拿起来了」那张。所以抓取建立后按高度再补一张，
#: 每个 trial 一张（每个物体只拍第一次离台）。
LIFT_SNAPSHOT_M = 0.05


def camera_first_pass_orientation(hand_frame, orientation, robot=""):
    """Keep H1/GR1 position-first, but use G1's working quickcheck order."""
    return (None if hand_frame is not None and robot != "g1"
            else orientation)


class CameraPolicy:
    """摄像头 -> 手 18D + pose 手臂 -> 原装手关节 + PyBulletArmIK -> 原生动作向量。

    一条正在用的链路一行都不重写，只把它们接在 ``SimulationEnv`` 上::

        CameraFrameSource.next_frame()      # MediaPipe 手 21 点 + pose 肩/肘/腕
          -> RealtimeArmBridge.update()     # 相对重定向（默认 posture 方向口径）
          -> PyBulletArmIK.solve()          # 每侧 7 个臂关节角
          -> 按 env.action_joint_names 落位 -> env.task.apply_action()

    为什么每 ``substeps`` 步才读一次摄像头：MediaPipe 一帧要 30-50 ms，而 DIRECT 模式的
    物理步是 0.1 ms 级；每步读一次摄像头会把"你手的 1 秒"变成机器人的 0.02 秒。12 步 =
    0.05 s 仿真/帧，正好与 20 fps 的相机同节奏（实测 19.2 fps）。

    手部默认接到原生手：``MediaPipePalmLocalPipeline`` 的三帧窗口 -> L21 18D ->
    ``NativeHandAdapter`` -> H1-2 / GR1-T2 / G1 原装手。``hand_enabled=False`` 保留
    历史上“只驱动手臂、手指保持 reset 角度”的 A/B 行为。
    """

    def __init__(self, env, side: str = "right", camera_index: int = 0,
                 camera_width: int = 640, camera_height: int = 480,
                 camera_backend: str = "dshow",
                 input_npz: str = None,
                 source=None,
                 telemetry_path: str = None,
                 event_snapshot_dir: str = None,
                 substeps: int = CAMERA_SUBSTEPS, calibrate_frames: int = 30,
                 arm_calibrate_mode: str = "track",
                 arm_map: str = "posture", hand_model=None, pose_model=None,
                 preview: bool = False, hand_enabled: bool = True,
                 hand_backend: str = "dex", hand_checkpoint=None,
                 hand_smoothing: float = 0.50, hand_limit_mode: str = "clamp",
                 pinch_correction: bool = True,
                 hand_device: str = "cpu", table_clearance_m: float = 0.06,
                 table_guard: bool = False,
                 grasp_assist: bool = True,
                 grasp_min_contacts: int = 2,
                 grasp_pinch_threshold: float = 0.35,
                 manual_grasp: bool = False,
                 arm_force: float = 200.0, hand_force: float = 200.0,
                 ik_mode: str = "pose", wrist_pose: bool = True,
                 ik_solver: str = "paper",
                 mouse_setup: bool = False,
                 camera_view_path: str = None,
                 target_speed_m_s: float = 0.60,
                 startup_hold_frames: int = 12,
                 startup_motion_m: float = 0.05,
                 startup_orientation_deg: float = 15.0,
                 startup_confirm_frames: int = 3,
                 target_deadband_m: float = 0.002,
                 freeze_objects: bool = True):
        if bool(hand_enabled) and str(hand_backend) == "dex":
            # MediaPipe and PyTorch both bundle native math/runtime DLLs on
            # Windows. Load Torch before importing the camera/arm modules so
            # Dex can use its shared hand-target model later in the session.
            import torch  # noqa: F401
        from teleoperation.simulation.arm_ik import PyBulletArmIK
        from teleoperation.simulation.arm_profiles import profile_for
        from teleoperation.simulation.arm_realtime import RealtimeArmBridge
        from teleoperation.simulation.hand_mount import find_hand_base_link
        from teleoperation.simulation.realtime_teleop import (
            CameraFrameSource,
            ReplayFrameSource,
        )
        from teleoperation.paths import realtime_checkpoint
        from teleoperation.robots.native_hand import (
            NativeHandAdapter,
            PinchSignalStabilizer,
            pinch_signal_details,
        )
        from teleoperation.simulation.robot_loader import read_joint_ranges

        self.env = env
        self.side = str(side)
        self.owns_source = source is None
        self.substeps = max(1, int(substeps))
        self.input_npz = None if input_npz is None else str(input_npz)
        self.telemetry_path = None
        self._telemetry_file = None
        self._telemetry_error_reported = False
        self.event_snapshot_dir = (
            None if event_snapshot_dir is None
            else Path(event_snapshot_dir))
        self.event_snapshots = []
        if telemetry_path:
            base = Path(telemetry_path)
            base.parent.mkdir(parents=True, exist_ok=True)
            self.telemetry_path = base.with_name(
                "%s_%s%s" % (base.stem, self.side, base.suffix or ".jsonl"))
            self._telemetry_file = self.telemetry_path.open(
                "w", encoding="utf-8")
        self.arm_map = str(arm_map)
        self.arm_calibrate_mode = str(arm_calibrate_mode)
        self.preview = bool(preview)
        self.hand_enabled = bool(hand_enabled)
        self.hand_backend = str(hand_backend)
        self.hand_limit_mode = str(hand_limit_mode)
        self.pinch_correction_enabled = bool(pinch_correction)
        self.table_clearance_m = max(0.0, float(table_clearance_m))
        self.table_guard_enabled = bool(table_guard)
        self.grasp_assist_enabled = bool(grasp_assist)
        self.grasp_min_contacts = max(0, int(grasp_min_contacts))
        self.grasp_pinch_threshold = float(grasp_pinch_threshold)
        self.manual_grasp = bool(manual_grasp)
        self.grasp_constraint_mode = (
            "manual_proxy" if self.manual_grasp
            else "contact_finger_proxy" if self.grasp_assist_enabled
            else "off")
        self.grasp_constraint_parent_link = None
        self.grasp_constraint_parent_name = None
        self.grasp_constraint_collision_links = []
        self.grasp_constraint_anchor_world = None
        self.grasp_assist_excluded = grasp_assist_excluded(
            str(getattr(env, "task_name", "")))
        task_name = str(getattr(env, "task_name", ""))
        self.delayed_physics_object = (
            "cup" if task_name == "uprearcup"
            else "cube" if task_name in ("pickcube", "pickplacecube")
            else "ball" if task_name == "balltrashcan"
            else None)
        self.arm_force = max(1.0, float(arm_force))
        self.hand_force = max(1.0, float(hand_force))
        self.hand_smoothing = min(1.0, max(0.0, float(hand_smoothing)))
        self._last_dex_positions = None
        if ik_mode not in ("position", "pose"):
            raise ValueError("camera ik_mode must be 'position' or 'pose'")
        self.ik_mode = str(ik_mode)
        self.wrist_pose = bool(wrist_pose)
        self.ik_solver = str(ik_solver)
        self.mouse_setup = bool(mouse_setup)
        self.mouse_picking_closed = False
        self.camera_view_path = (
            None if camera_view_path is None else Path(camera_view_path))
        self._camera_view_save_count = 0
        self.target_speed_m_s = max(0.0, float(target_speed_m_s))
        self.startup_hold_frames = max(0, int(startup_hold_frames))
        self.startup_motion_m = max(0.0, float(startup_motion_m))
        self.startup_orientation_deg = max(
            0.0, float(startup_orientation_deg))
        self.startup_confirm_frames = max(1, int(startup_confirm_frames))
        self.target_deadband_m = max(0.0, float(target_deadband_m))
        self.tracking_frames = 0
        self.tracking_started = False
        self.startup_target_position = None
        self.startup_hand_frame = None
        self.startup_motion_frames = 0
        self.startup_target_motion_max_m = 0.0
        self.startup_orientation_error_deg = 0.0
        self.startup_orientation_max_deg = 0.0
        self.startup_arm_drift_max_m = 0.0
        self.startup_arm_drift_samples = 0
        self.freeze_objects = bool(freeze_objects)
        self.frozen_objects = {}
        self.last_frame_dt = 1.0 / float(CAMERA_NOMINAL_FPS)
        self.last_commanded_target = None
        self.target_slew_limited = 0
        self._tracking_recovery_frames = 0
        self.solution_rejected_frames = 0
        self.table_guard_count = 0
        self.last_table_guard = {}
        self._window = "task_eval camera (q/Esc quits)"
        missing_names = []
        hand_model = Path(hand_model or (ROOT / "datasets" / "hand_landmarker.task"))
        pose_model = Path(pose_model or (ROOT / "datasets" / "pose_landmarker_lite.task"))
        hand_input_profile = None
        if self.hand_enabled and self.hand_backend == "dex":
            from teleoperation.contracts.native_coordinates import PALM_LENGTH_PROFILE

            hand_input_profile = PALM_LENGTH_PROFILE
        if source is not None:
            self.source = source
        elif self.input_npz is not None:
            self.source = ReplayFrameSource(
                self.input_npz, "world",
                hand_input_profile=hand_input_profile)
        else:
            self.source = CameraFrameSource(
                model_asset_path=hand_model, camera_index=int(camera_index),
                width=max(160, int(camera_width)),
                height=max(120, int(camera_height)),
                fps=30, landmark_space="world",
                pose_model_asset_path=pose_model if pose_model.is_file() else None,
                hand_input_profile=hand_input_profile)
            if str(camera_backend) == "dshow":
                import cv2

                cap = self.source._input._cap
                cap.release()
                cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,
                        max(160, int(camera_width)))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT,
                        max(120, int(camera_height)))
                cap.set(cv2.CAP_PROP_FPS, 30)
                if not cap.isOpened():
                    raise RuntimeError(
                        "Cannot open camera %d with DirectShow"
                        % int(camera_index))
                self.source._input._cap = cap
        self.camera_resolution = [
            max(160, int(camera_width)), max(120, int(camera_height))]
        self.camera_backend = str(camera_backend)
        profile = profile_for(env.robot_type)
        self.adapter = PyBulletArmIK(env.robot_id, env.client,
                                     robot_type=env.robot_type, sides=(self.side,),
                                     rest_poses="current", ik_mode=self.ik_mode,
                                     orientation_scope="wrist",
                                     max_wrist_joint_step_deg=20.0,
                                     lock_others=True,
                                     arm_force=self.arm_force,
                                     ik_solver=self.ik_solver)
        prepose_frame = self.adapter.hand_geometry_base(self.side)
        self.ball_prepose_hand_frame_base = (
            None if prepose_frame is None
            else np.asarray(prepose_frame, dtype=np.float64).copy())
        # 方向口径要的「机器人自己的量」：连杆长 + 加载时的肩/肘/腕（基座系）
        points = self.adapter.arm_points(self.side)
        self.startup_position = np.asarray(
            self.adapter.to_base(points["wrist"]), dtype=np.float64)
        shoulder = np.asarray(points["upper"], dtype=np.float64)
        elbow = np.asarray(points["elbow"], dtype=np.float64)
        wrist = np.asarray(points["wrist"], dtype=np.float64)
        links = {env.robot_type: {self.side: {
            "upper": float(np.linalg.norm(elbow - shoulder)),
            "fore": float(np.linalg.norm(wrist - elbow))}}}
        anchors = {env.robot_type: {self.side: {
            "shoulder": list(self.adapter.to_base(shoulder)),
            "elbow": list(self.adapter.to_base(elbow)),
            "wrist": list(self.adapter.to_base(wrist))}}}
        self.arm_anchor_base = np.asarray(
            anchors[env.robot_type][self.side]["shoulder"], dtype=np.float64)
        self.bridge = RealtimeArmBridge(
            [profile], sides=(self.side,), map_mode=self.arm_map,
            robot_links=links, anchors=anchors,
            orientation=("on" if self.wrist_pose else "off"),
            orientation_mode="hand_base", hand_roll_deg=180.0,
            calibration_frames=int(calibrate_frames),
            calibrate_mode=self.arm_calibrate_mode,
            jitter_filter=True)
        self.names = {name: index for index, name in enumerate(env.action_joint_names)}
        self.arm_names = set(env.robot_loader.arm_joints.get(self.side, []))
        for name in self.adapter.joint_values(self.side):
            if name not in self.names:
                missing_names.append(name)
        self.action = joint_positions(env)
        self.last_arm_target_world = None
        self.last_arm_world = None
        self.last_arm_error_mm = None
        self.hand_names = list(env.robot_loader.hand_joints.get(self.side, []))
        self.grasp_link, self.grasp_link_name = find_hand_base_link(
            env.robot_id, env.robot_type, self.side, env.client)
        self.grasp_constraint = None
        self.grasped_object = None
        self.grasp_attach_count = 0
        self.grasp_release_count = 0
        self._deferred_collision_body = None
        self._deferred_collision_links = []
        self._deferred_collision_steps = 0
        # Confirm on camera-frame time, not one 240 Hz physics frame.  Hand
        # classification commonly flickers for a frame while the fist stays closed.
        self.grasp_attach_confirm_steps = max(12, self.substeps * 2)
        # Two camera-frame open confirmation already rejects flicker.  Remove
        # the weld on the next physics step; any additional hold moves the ball
        # with the closing fingers and creates a visible release jump.
        self.grasp_release_confirm_steps = 1
        self.grasp_max_attach_gap_m = 0.12
        self.grasp_candidate_steps = 0
        self.grasp_candidate_key = None
        self.grasp_candidate_anchor_link = None
        self.grasp_candidate_anchor_world = None
        self.grasp_candidate_anchor_local = None
        self.grasp_candidate_anchor_object_local = None
        self.grasp_hold_targets = {}
        self.grasp_open_steps = 0
        self.grasp_rejected_distance = 0
        self.grasp_feedback = {
            "state": "none", "object": None, "contacts": 0,
            "normal_force_n": 0.0}
        self._last_grasp_feedback_state = None
        self.contact_grip_active = False
        self.contact_grip_object = None
        self.contact_grip_targets = {}
        self.contact_grip_links = []
        self.contact_grip_count = 0
        self.contact_grip_open_steps = 0
        self._grasp_settle_frames = 0
        self._grasp_settle_hand_frame = None
        self._ball_grasp_lift_z = None
        self._ball_force_closure = False
        self._ball_slip_ratio = None
        self._ball_slip_margin_ok = False
        self._ball_closure_streak = 0
        self._ball_closure_streak_frame = -1
        self._ball_sidewall_assist = set()
        self._ball_enclosure_assist = set()
        self._ball_thumb_gate_open = False
        self._ball_capture_until_frame = -1
        self._ball_capture_started_frame = -1
        self._ball_capture_trigger_reason = None
        self._ball_capture_trigger_contacts = None
        self._ball_capture_hand_frame = None
        self._ball_capture_target_position = None
        self._ball_capture_exit_reason = None
        self._ball_center_hold_until_frame = -1
        self._ball_alignment_error_m = None
        self._ball_pending_center_hold = False
        self._ball_finger_holds = {}
        self._ball_finger_held_groups = set()
        self._ball_finger_servo = {}
        self._ball_finger_forces = {}
        self._ball_finger_commands = {}
        self._ball_finger_servo_frame = -1
        self.cup_velocity_clamp_count = 0
        self.hand_adapter = None
        self.hand_retargeter = None
        self.native_hand_spec = None
        self.pinch_contact_poses = {}
        self.sphere_cage_pose = None
        self.sphere_cage_center_local = None
        self.sphere_cage_gap_m = 0.12
        self._sphere_cage_active = False
        self.ball_pinch_pose = None
        self.ball_pinch_center_local = None
        self.ball_enclosure_targets = {}
        self.ball_open_targets = {}
        self._ball_pinch_active = False
        self.pinch_correction_alpha = 0.0
        self.pinch_correction_frames = 0
        self.open_guard_alpha = 0.0
        self._last_correction_gesture = None
        self._fist_hold_frames = 0
        self._fist_target_strength = 0.0
        self._grasp_intent_hold_frames = 0
        self._stabilized_hand_positions = None
        self._hand_motion_gate = LandmarkStationaryGate(
            threshold=0.040, frames=3)
        self._arm_motion_gate = LandmarkStationaryGate(
            threshold=0.025, frames=3)
        self._raw_fist_streak = 0
        self._hand_stationary = False
        self._arm_stationary = False
        self.max_dex_raw_closure = 0.0
        self.max_dex_corrected_closure = 0.0
        self.hand_backend_name = "off"
        self.hand_backend_note = "hand mapping disabled"
        self._pinch_signal = pinch_signal_details
        self._pinch_stabilizer = PinchSignalStabilizer(
            hold_frames=8, decay=0.85, confirm_frames=1)
        self.hand_valid_frames = 0
        self.hand_invalid_frames = 0
        self.hand_clipped = 0
        self.last_valid_hand = {}
        self.pinch_finger_frames = {}
        self.last_pinch = None
        self.last_raw_pinch = None
        self.max_pinch_strength = 0.0
        self.max_fist_strength = 0.0
        self.hand_calibration_status = {}
        self.ball_tip_collision_indices = set()
        if self.hand_enabled:
            checkpoint = Path(hand_checkpoint) if hand_checkpoint else realtime_checkpoint("world")
            if self.hand_backend == "dex":
                from teleoperation.applications.hand_backend import build_camera_retargeter
                specs, self.hand_retargeter = build_camera_retargeter(
                    (env.robot_type,), (self.side,), "dex")
                self.native_hand_spec = specs[(env.robot_type, self.side)]
                self.hand_names = list(self.native_hand_spec.joint_names)
                self.hand_backend_name = "dex"
                self.hand_backend_note = (
                    "normalized vector retargeting; palm-length normalized targets")
                if self.pinch_correction_enabled:
                    from teleoperation.retargeting.hand.pinch_contact import (
                        independent_fist_pose,
                        independent_pinch_pose,
                    )

                    # Dex optimizes every fingertip jointly.  These cached
                    # poses make the selected robot fingertip actually meet
                    # the thumb only while the operator's pinch is detected.
                    for finger in ("index", "middle"):
                        try:
                            self.pinch_contact_poses[finger] = (
                                independent_pinch_pose(
                                    self.native_hand_spec, finger,
                                    tolerance_m=(
                                        0.001 if finger == "index" else 0.015)))
                        except RuntimeError:
                            # Index opposition is the required pick gesture.
                            # A nonconverged auxiliary pose must not prevent
                            # the arm and index hand from starting.
                            continue
                    self.pinch_contact_poses["fist"] = (
                        independent_fist_pose(self.native_hand_spec))
                    if (task_name in ("balltrashcan", "ballmug", "ballbimanual")
                            and env.robot_type == "h1_2"
                            and self.side == "right"):
                        # Contact-validated five-finger cage.  The pose and
                        # palm-local sphere centre were measured by searching
                        # the H1-2 collision model, not chosen by eye.
                        self.ball_pinch_pose = np.asarray(
                            MEASURED_BALL_CAGE_POSE,
                            dtype=np.float64)
                        self.ball_pinch_center_local = np.asarray(
                            MEASURED_BALL_CAGE_CENTER,
                            dtype=np.float64)
                        enclosure_pose = self.ball_pinch_pose.copy()
                        enclosure_pose[0] = BALL_THUMB_OPPOSITION_YAW
                        enclosure_pose[5] = BALL_THUMB_OPPOSITION_PITCH
                        enclosure = self.native_hand_spec.expand(
                            enclosure_pose)
                        self.ball_enclosure_targets = {
                            name: float(value)
                            for name, value in enclosure.items()}
                        open_pose = np.asarray(
                            self.native_hand_spec.q_reference,
                            dtype=np.float64)
                        self.ball_open_targets = {
                            name: float(value)
                            for name, value in
                            self.native_hand_spec.expand(open_pose).items()}
            else:
                from teleoperation.applications.realtime_hand_sim import build_retargeter
                self.hand_retargeter, self.hand_backend_name, self.hand_backend_note = \
                    build_retargeter(self.hand_backend, checkpoint, str(hand_device),
                                     int(calibrate_frames), float(hand_smoothing), "world")
                ranges, _names = read_joint_ranges(env.robot_id, env.client)
                self.hand_adapter = NativeHandAdapter(
                    env.robot_type, self.side, ranges, limit_mode=self.hand_limit_mode)
        proxy_key = ("ball" if task_name.startswith("ball")
                     else "cube" if task_name in CUBE_GRASP_TASKS else None)
        if (proxy_key is not None and self.grasp_assist_enabled
                and not self.manual_grasp):
            proxy_object = env.task.objects.get(proxy_key)
            if proxy_object is not None:
                disabled = 0
                for name in self.hand_names:
                    index = env.robot_loader.all_joints.get(name)
                    if index is None:
                        continue
                    enabled = (cube_two_finger_tip_link(name, env.robot_type)
                               if proxy_key == "cube"
                               else ball_hand_collision_link(
                                   env.robot_type, name))
                    if enabled:
                        self.ball_tip_collision_indices.add(int(index))
                    else:
                        p.setCollisionFilterPair(
                            env.robot_id, proxy_object, int(index), -1, 0,
                            physicsClientId=env.client)
                        disabled += 1
                if self.grasp_link is not None:
                    if proxy_key == "ball" and env.robot_type == "gr1_t2":
                        self.ball_tip_collision_indices.add(
                            int(self.grasp_link))
                    else:
                        p.setCollisionFilterPair(
                            env.robot_id, proxy_object, int(self.grasp_link),
                            -1, 0, physicsClientId=env.client)
                        disabled += 1
                print(
                    "[contact] %s %s collisions: %d hand links kept, "
                    "%d palm/proximal/side-finger links disabled"
                    % (proxy_key,
                       "two-finger" if proxy_key == "cube" else "three-finger",
                       len(self.ball_tip_collision_indices), disabled),
                    flush=True)
        self.steps = 0
        self.frames = 0
        self.hand_frames = {"left": 0, "right": 0}
        self.bad_sides = 0
        self.last_target = None
        self.last_info = {}
        self.last_hand = {}
        self.last_frame_at = None
        self.unmapped = missing_names
        self.stopped = False
        self.calibrated = False
        self._freeze_unattended_objects(env)
        print("[camera] 机器人这一侧臂由你的右手驱动（--side 可换）："
              "手往画面右侧移 = 机器人往它自己左边移（方块在它左边，y 从 -0.20 到 +0.30）；"
              "手往镜头方向收 = 机器人往前伸。看 PyBullet 窗口跟，别盯着字", flush=True)
        if self.hand_enabled:
            backend = (self.hand_backend_name
                       if self.hand_retargeter is not None else "unavailable")
            print("[camera] hand -> native joints: %s (%s), %d mapped joints, limits=%s"
                  % (backend, self.hand_backend_note, len(self.hand_names),
                     self.hand_limit_mode), flush=True)
            if self.hand_backend_name == "dex":
                print("[camera] Dex uses palm-length normalized 25-point windows; "
                      "no checkpoint or operator joint calibration", flush=True)
                if self.pinch_contact_poses:
                    print("[camera] Dex pinch contact poses ready: %s"
                          % ", ".join(sorted(self.pinch_contact_poses)), flush=True)
            else:
                print("[camera] hold this side's hand OPEN and fully visible during the first "
                      "%d frames: that is the hand-retargeter zero pose" % calibrate_frames,
                      flush=True)
        else:
            print("[camera] native hand mapping OFF: hand joints keep their reset angles",
                  flush=True)

    # ------------------------------------------------------------------ #
    def _freeze_unattended_objects(self, env) -> None:
        """Keep task objects still while the camera is calibrating or unattended."""
        if not self.freeze_objects:
            return
        for key, body in env.task.objects.items():
            if key == TABLE_KEY:
                continue
            try:
                mass = float(p.getDynamicsInfo(
                    body, -1, physicsClientId=env.client)[0])
                if mass <= 0.0:
                    continue
                p.resetBaseVelocity(
                    body, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                    physicsClientId=env.client)
                p.changeDynamics(
                    body, -1, mass=0.0, physicsClientId=env.client)
                self.frozen_objects[key] = (body, mass)
            except p.error:
                continue

    def _unfreeze_task_objects(self, env, only=None) -> None:
        if not self.frozen_objects:
            return
        selected = set(only) if only is not None else None
        for key, (body, mass) in list(self.frozen_objects.items()):
            if selected is not None and key not in selected:
                continue
            try:
                p.changeDynamics(
                    body, -1, mass=float(mass), physicsClientId=env.client)
                p.resetBaseVelocity(
                    body, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                    physicsClientId=env.client)
            except p.error:
                continue
            self.frozen_objects.pop(key, None)

    # ------------------------------------------------------------------ #
    def _draw_preview(self, raw, upper, target) -> bool:
        """现场对位窗口：手点 + 肩/肘/腕 + 目标是否解出来。返回 False = 用户按了 q。"""
        import cv2

        bgr = getattr(getattr(self.source, "_input", None), "last_bgr", None)
        if bgr is None:
            return True
        image = np.array(bgr, copy=True)
        height, width = image.shape[:2]
        for side, color in (("left", (0, 255, 0)), (self.side, (255, 0, 255))):
            points = (raw or {}).get(side)
            if points is None:
                continue
            for x, y in np.asarray(points, dtype=np.float64)[:, :2]:
                cv2.circle(image, (int(x * width), int(y * height)), 3, color, -1)
        arms = getattr(upper, "arms", {}) or {}
        for side in ("left", "right"):
            points = arms.get(side)
            if points is None:
                continue
            xy = np.asarray(points, dtype=np.float64)
            for index in range(2):
                cv2.line(image,
                         (int(xy[index, 0] * width), int(xy[index, 1] * height)),
                         (int(xy[index + 1, 0] * width), int(xy[index + 1, 1] * height)),
                         (0, 255, 255), 2)
        hits = {side: int((raw or {}).get(side) is not None) for side in ("left", "right")}
        pinch = self.last_pinch or {}
        pinch_text = "-"
        if pinch.get("finger") is not None:
            pinch_text = "%s/%.2f" % (
                pinch["finger"], float(pinch.get("strength", 0.0)))
        text = "L=%d R=%d hand=%s target=%s" % (
            hits["left"], hits["right"],
            "ok" if self.last_hand.get("valid") else self.last_hand.get("reason", "-"),
            "ok" if (target is not None and target.position is not None)
            else (target.reason if target is not None else "none"))
        pinch_line = "pinch=%s (raw %s)" % (
            pinch_text,
            "-" if not self.last_raw_pinch
            else "%s/%s" % (self.last_raw_pinch.get("finger"),
                            self.last_raw_pinch.get("strength")))
        if self.last_hand.get("dex_raw_finger_closure") is not None:
            pinch_line += "  dex=%.2f/%.2f" % (
                float(self.last_hand["dex_raw_finger_closure"]),
                float(self.last_hand["dex_corrected_finger_closure"]))
        feedback = self.grasp_feedback
        grasp_text = "grasp=%s %s contacts=%d force=%.1fN" % (
            feedback.get("state", "none"),
            feedback.get("object") or "-",
            int(feedback.get("contacts", 0)),
            float(feedback.get("normal_force_n", 0.0)))
        ball_align = getattr(self, "_ball_alignment_error_m", None)
        ball_align_text = ("--" if ball_align is None
                           else "%.1f" % (1000.0 * float(ball_align)))
        capture_left = max(
            0, int(getattr(self, "_ball_capture_until_frame", -1))
            - int(getattr(self, "frames", 0)))
        ball_text = "ball align=%smm capture=%d thumb=%s side=pinky" % (
            ball_align_text, capture_left,
            "open" if getattr(self, "_ball_thumb_gate_open", False)
            else "wait")
        cv2.rectangle(image, (0, 0), (width, 96), (0, 0, 0), -1)
        cv2.putText(image, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                    (0, 255, 0) if (hits["left"] or hits["right"]) else (0, 0, 255), 1)
        cv2.putText(image, pinch_line, (6, 42), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (255, 255, 0), 1)
        grasp_color = ((0, 255, 255)
                       if feedback.get("state") == "attached"
                       else (0, 255, 0)
                       if feedback.get("state") == "contact"
                       else (180, 180, 180))
        cv2.putText(image, grasp_text, (6, 65), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, grasp_color, 1)
        cv2.putText(image, ball_text, (6, 88), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 220, 255), 1)
        cv2.putText(image, "stand ~1 m, palm to camera | q/Esc quits",
                    (6, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imshow(self._window, image)
        return (cv2.waitKey(1) & 0xFF) not in (ord("q"), 27)

    def _update_hand(self, window) -> None:
        """Retarget this side's hand and write native joint targets into ``action``."""
        if not self.hand_enabled or self.hand_retargeter is None:
            return
        if not getattr(self, "calibrated", False):
            # Hand retargeting may start as soon as the shared arm/hand
            # calibration finishes.  Requiring an intentional 5 cm arm move
            # made a stationary fist produce no finger command at all.
            self.last_hand = {"valid": False, "reason": "startup hold"}
            return
        if window is None:
            self.hand_invalid_frames += 1
            self.last_hand = {"valid": False, "reason": "hand window is not ready"}
            return
        result = self.hand_retargeter.retarget(window)
        angles = None
        native_result = None
        if self.hand_backend_name == "dex":
            native_result = (result or {}).get((self.env.robot_type, self.side))
            valid = bool(native_result is not None and native_result.valid)
        else:
            angles = getattr(result, self.side + "_angles")
            valid = bool(getattr(result, self.side + "_valid"))
        status = getattr(self.hand_retargeter, "calibration_status", None)
        if isinstance(status, dict):
            self.hand_calibration_status = {
                str(key): bool(value) for key, value in status.items()}
        if not valid or (self.hand_backend_name != "dex" and angles is None):
            self.hand_invalid_frames += 1
            self.last_hand = {"valid": False, "reason": "hand landmarks unusable"}
            return
        raw_frame = (getattr(getattr(self, "source", None), "last_raw_frame", None)
                     or {})
        raw_hand = raw_frame.get(f"world_{self.side}")
        image_hand = raw_frame.get(self.side)
        hand_gate = getattr(self, "_hand_motion_gate", None)
        self._hand_stationary = (
            bool(hand_gate.update(raw_hand)) if hand_gate is not None else False)
        raw_details = self._pinch_signal(raw_hand, image_hand)
        measured_pinch = raw_details["selected"]
        raw_pinch = measured_pinch
        suppressed_fist = False
        if raw_pinch[0] == "fist":
            self._raw_fist_streak = int(getattr(
                self, "_raw_fist_streak", 0)) + 1
            required = (1 if float(raw_pinch[1]) >= 0.75
                        else 2 if float(raw_pinch[1]) >= 0.60 else 4)
            if self._raw_fist_streak < required:
                suppressed_fist = True
        else:
            self._raw_fist_streak = 0
        if suppressed_fist:
            raw_pinch = (None, 0.0, raw_pinch[2])
        pinch = self._pinch_stabilizer.update(raw_pinch)
        self.last_raw_pinch = {
            "finger": measured_pinch[0],
            "strength": round(float(measured_pinch[1]), 3),
            "ratio": (None if measured_pinch[2] is None
                      else round(float(measured_pinch[2]), 3)),
            "source": raw_details["source"],
            "world": raw_details["world"],
            "image": raw_details["image"],
            "suppressed_fist": bool(suppressed_fist),
        }
        correction_gesture = None
        raw_closure = None
        corrected_closure = None
        selected_finger_closure = None
        sphere_near = False
        sphere_cage_triggered = False
        sphere_ball_gap_m = None
        self._sphere_cage_active = False
        ball_pinch_triggered = False
        ball_pinch_gap_m = None
        self._ball_reference_gap_m = None
        self._ball_pinch_active = False
        grasp_near_candidate = False
        grasp_release_requested = False
        explicit_open = False
        previous_grasp_hold = int(getattr(
            self, "_grasp_intent_hold_frames", 0))
        if self.hand_backend_name == "dex":
            from teleoperation.retargeting.hand.pinch_contact import (
                normalized_finger_closure,
                normalized_joint_closure,
            )

            positions = np.asarray(native_result.positions, dtype=np.float64)
            smoothing = float(getattr(self, "hand_smoothing", 0.0))
            previous = getattr(self, "_last_dex_positions", None)
            if smoothing > 0.0:
                if previous is not None and previous.shape == positions.shape:
                    positions = previous + smoothing * (positions - previous)
                self._last_dex_positions = positions.copy()
            if (getattr(self, "_hand_stationary", False)
                    and getattr(self, "_stabilized_hand_positions", None)
                    is not None):
                positions = np.asarray(
                    self._stabilized_hand_positions, dtype=np.float64).copy()
            # dex 求解器在 g1 的大拇指上会「越过接触姿势继续收」（实测 fist 的 4 倍、
            # 单帧 48°）。限的是**每帧速率**而不是行程：慢一点跟，但一直跟到操作者的
            # 满行程（按比例压缩会让「握拳也合不拢」，2026-12-06 现场第二次反馈）。
            if hasattr(self.native_hand_spec, "independent_joint_names"):
                from teleoperation.robots.native_hand import (
                    gate_thumb_by_pinch, limit_native_slew,
                    scale_native_travel)

                positions = scale_native_travel(
                    self.env.robot_type, self.side, self.native_hand_spec,
                    positions)
                # 操作者还张着手时，dex 解出来的 g1 拇指已经收到 -0.34（fist -0.249）：
                # 用 pinch 强度把关，手张开时拇指停在张开姿势（2026-12-06 现场）。
                positions = gate_thumb_by_pinch(
                    self.env.robot_type, self.side, self.native_hand_spec,
                    positions,
                    float((self.last_pinch or {}).get("strength") or 0.0),
                    float(getattr(self, "grasp_pinch_threshold", 0.35)))
                positions = limit_native_slew(
                    self.env.robot_type, self.side, self.native_hand_spec,
                    positions,
                    getattr(self, "_native_slew_positions", None))
                self._native_slew_positions = positions.copy()
                if smoothing > 0.0:
                    self._last_dex_positions = positions.copy()
            if (hasattr(self.native_hand_spec, "bounds")
                    and hasattr(self.native_hand_spec, "q_reference")):
                raw_closure = normalized_finger_closure(
                    self.native_hand_spec, positions)
                selected_finger_closure = normalized_joint_closure(
                    self.native_hand_spec, positions, pinch[0])
                self.max_dex_raw_closure = max(
                    float(getattr(self, "max_dex_raw_closure", 0.0)),
                    raw_closure)
                strong_index_pinch = (
                    pinch[0] in ("index", "middle")
                    and float(pinch[1]) >= 0.45
                    and pinch[2] is not None
                    and float(pinch[2]) <= 0.45
                    and selected_finger_closure >= 0.25)
                strong_fist = (
                    pinch[0] == "fist" and float(pinch[1]) >= 0.45
                    and raw_closure >= 0.0)
                if strong_fist or (
                        strong_index_pinch and raw_closure >= 0.85):
                    correction_gesture = "fist"
                elif strong_index_pinch:
                    correction_gesture = pinch[0]
                hold_closure = max(
                    float(raw_closure or 0.0),
                    float(pinch[1]) if pinch[0] == "fist" else 0.0)
                correction_gesture, self._fist_hold_frames = (
                    hold_fist_gesture(
                        correction_gesture, hold_closure,
                        getattr(self, "_fist_hold_frames", 0)))
                explicit_open = explicit_open_requested(
                    measured_pinch[0], raw_closure)
                self._open_hand_streak = (
                    int(getattr(self, "_open_hand_streak", 0)) + 1
                    if explicit_open else 0)
                grasp_release_requested = self._open_hand_streak >= 2
                if grasp_release_requested:
                    # User intent to open wins over the grasp latch.  Waiting
                    # for the old long release window made the robot appear
                    # stuck closed after a failed grasp.
                    previous_grasp_hold = 0
                    self._grasp_intent_hold_frames = 0
                    self._ball_pinch_active = False
                    self._fist_hold_frames = 0
                    correction_gesture = None
                    correction_pose = None
            correction_pose = getattr(
                self, "pinch_contact_poses", {}).get(correction_gesture)
            if str(getattr(self.env, "task_name", "")).startswith("ball"):
                # The ball task uses the operator's Dex closure directly and
                # regulates contact force afterwards.  Snapping to a fixed
                # five-finger pose changes the feel and adds a large impulsive
                # joint step exactly at contact.
                correction_pose = None
            grasp_near_candidate = bool(
                not grasp_release_requested
                and ball_grasp_intent_from_hand(
                    pinch[0], pinch[1], raw_closure,
                    raw_details["source"]))
            if (getattr(self, "ball_pinch_pose", None) is not None
                    and bool((getattr(self, "last_hand", None) or {}).get(
                        "valid", False))):
                try:
                    ball = self.env.task.objects.get("ball")
                    hand_state = p.getLinkState(
                        self.env.robot_id, self.grasp_link,
                        computeForwardKinematics=True,
                        physicsClientId=self.env.client)
                    ball_position = p.getBasePositionAndOrientation(
                        ball, physicsClientId=self.env.client)[0]
                    reference_position, _ = p.multiplyTransforms(
                        hand_state[4], hand_state[5],
                        self.ball_pinch_center_local,
                        [0.0, 0.0, 0.0, 1.0],
                        physicsClientId=self.env.client)
                    reference_position = np.asarray(
                        reference_position, dtype=np.float64)
                    ball_pinch_gap_m = float(np.linalg.norm(
                        reference_position
                        - np.asarray(ball_position, dtype=np.float64)))
                except (AttributeError, TypeError, p.error):
                    ball_pinch_gap_m = None
            self._ball_reference_gap_m = ball_pinch_gap_m
            if ((grasp_near_candidate or previous_grasp_hold > 0)
                    and getattr(self, "ball_pinch_pose", None) is not None
                    and ball_pinch_gap_m is not None
                    and ball_pinch_gap_m <= 0.18):
                ball_pinch_triggered = True
                self._ball_pinch_active = True
                self._grasp_intent_hold_frames = 24
            else:
                self._grasp_intent_hold_frames = max(
                    0, previous_grasp_hold - 1)
            previous_alpha = float(getattr(
                self, "pinch_correction_alpha", 0.0))
            if correction_gesture == "fist":
                wanted_strength = fist_target_strength(
                    pinch[1], raw_closure)
                if pinch[0] != "fist":
                    wanted_strength = max(
                        wanted_strength,
                        0.85 * float(getattr(
                            self, "_fist_target_strength", 0.0)))
                self._fist_target_strength = wanted_strength
            elif correction_gesture:
                wanted_strength = max(float(pinch[1]), raw_closure or 0.0)
                self._fist_target_strength = 0.0
            else:
                wanted_strength = 0.0
                self._fist_target_strength = 0.0
            bounds = getattr(self.native_hand_spec, "bounds", None)
            if bounds is not None and self.pinch_contact_poses:
                if str(getattr(self.env, "task_name", "")).startswith("ball"):
                    self.open_guard_alpha = 0.0
                else:
                    guard_target = (
                        1.0 if (correction_pose is None
                                and float(raw_closure or 0.0) >= 0.20) else 0.0)
                    previous_guard = float(getattr(
                        self, "open_guard_alpha", 0.0))
                    guard_limit = (
                        0.7 if guard_target > previous_guard else 0.35)
                    guard_step = min(guard_limit, max(
                        -guard_limit, guard_target - previous_guard))
                    self.open_guard_alpha = min(
                        1.0, max(0.0, previous_guard + guard_step))
                    if self.open_guard_alpha > 0.0:
                        reference = getattr(
                            self.native_hand_spec, "q_reference", positions)
                        positions = apply_open_guard(
                            positions, np.asarray(
                                reference, dtype=np.float64),
                            self.native_hand_spec.independent_joint_names,
                            self.open_guard_alpha)
            if (correction_pose is not None and wanted_strength > 0.0):
                wanted_alpha = min(1.0, max(0.0, wanted_strength))
                step = min(0.25, max(-0.70, wanted_alpha
                                    - previous_alpha))
                self.pinch_correction_alpha = previous_alpha + step
                self.pinch_correction_frames = (
                    getattr(self, "pinch_correction_frames", 0) + 1)
                positions = (
                    positions + self.pinch_correction_alpha
                    * (correction_pose - positions))
            else:
                self.pinch_correction_alpha = max(
                    0.0, previous_alpha - 0.70)
            if bounds is not None:
                reference = getattr(
                    self.native_hand_spec, "q_reference", positions)
                positions = stabilize_hand_targets(
                    getattr(self, "_stabilized_hand_positions", None),
                    positions, raw_closure, pinch[0], reference)
                self._stabilized_hand_positions = positions.copy()
                positions = np.clip(positions, *bounds.T)
                corrected_closure = normalized_finger_closure(
                    self.native_hand_spec, positions)
                self.max_dex_corrected_closure = max(
                    float(getattr(
                        self, "max_dex_corrected_closure", 0.0)),
                    corrected_closure)
            targets = self.native_hand_spec.expand(positions)
            clipped = 0
            if (getattr(self, "_last_correction_gesture", None)
                    != correction_gesture):
                print("[camera:%s] dex grip -> %s  raw=%.2f corrected=%.2f"
                      % (self.side,
                         "open" if correction_gesture is None
                         else correction_gesture,
                         float(raw_closure or 0.0),
                         float(corrected_closure or 0.0)), flush=True)
                self._last_correction_gesture = correction_gesture
        else:
            targets, clipped = self.hand_adapter.map(
                angles.native_mapping_dofs(), pinch=pinch)
        action = np.array(self.action, dtype=np.float64, copy=True)
        written = {}
        for name, value in targets.items():
            slot = self.names.get(name)
            if slot is None:
                continue
            action[slot] = float(value)
            written[name] = float(value)
        if not written:
            self.hand_invalid_frames += 1
            self.last_hand = {
                "valid": False,
                "reason": "native hand mapping produced no joints in this action vector"}
            return
        self.action = action
        self.hand_valid_frames += 1
        self.hand_clipped += int(clipped)
        self.last_hand = {
            "valid": True,
            "backend": self.hand_backend_name,
            "limit_mode": self.hand_limit_mode,
            "mapped_joints": sorted(written),
            "clipped": int(clipped),
            "pinch_finger": pinch[0],
            "pinch_strength": round(float(pinch[1]), 3),
            "pinch_ratio": (None if pinch[2] is None
                            else round(float(pinch[2]), 3)),
            "calibrated": bool(getattr(
                self, "hand_calibration_status", {}).get(self.side, True)),
            "l21_angles": (None if angles is None else
                           [round(float(value), 5)
                            for value in np.asarray(angles.values, dtype=np.float64)]),
            "native_positions": {name: round(float(value), 6)
                                 for name, value in sorted(written.items())},
            "pinch_correction_alpha": round(
                float(getattr(self, "pinch_correction_alpha", 0.0)), 3),
            "pinch_correction_gesture": correction_gesture,
            "fist_hold_frames_remaining": int(
                getattr(self, "_fist_hold_frames", 0)),
            "fist_target_strength": round(float(getattr(
                self, "_fist_target_strength", 0.0)), 3),
            "grasp_intent_hold_frames_remaining": int(getattr(
                self, "_grasp_intent_hold_frames", 0)),
            "explicit_open_requested": bool(explicit_open),
            "grasp_release_requested": bool(grasp_release_requested),
            "open_hand_streak": int(getattr(
                self, "_open_hand_streak", 0)),
            "hand_landmark_stationary": bool(
                getattr(self, "_hand_stationary", False)),
            "hand_landmark_motion": (
                None if getattr(self, "_hand_motion_gate", None) is None
                or self._hand_motion_gate.motion is None
                else round(float(self._hand_motion_gate.motion), 5)),
            "sphere_cage_triggered": bool(sphere_cage_triggered),
            "ball_pinch_triggered": bool(ball_pinch_triggered),
            "ball_grasp_near_candidate": bool(grasp_near_candidate),
            "ball_pinch_gap_mm": (
                None if ball_pinch_gap_m is None
                else round(float(ball_pinch_gap_m) * 1000.0, 2)),
            "sphere_ball_gap_mm": (
                None if sphere_ball_gap_m is None
                else round(float(sphere_ball_gap_m) * 1000.0, 2)),
            "open_guard_alpha": round(
                float(getattr(self, "open_guard_alpha", 0.0)), 3),
            "dex_raw_finger_closure": (
                None if raw_closure is None else round(raw_closure, 3)),
            "dex_corrected_finger_closure": (
                None if corrected_closure is None
                else round(corrected_closure, 3)),
            "pinch_selected_finger_closure": (
                None if raw_closure is None else round(
                    float(selected_finger_closure), 3)),
            "solve_ms": (None if native_result is None
                         else round(float(native_result.solve_ms), 3)),
        }
        self.last_valid_hand = dict(self.last_hand)
        finger, strength, ratio = pinch
        if finger is not None:
            self.pinch_finger_frames[finger] = (
                self.pinch_finger_frames.get(finger, 0) + 1)
            self.max_pinch_strength = max(
                self.max_pinch_strength, float(strength))
            if finger == "fist":
                self.max_fist_strength = max(
                    self.max_fist_strength, float(strength))
        self.last_pinch = {
            "finger": finger,
            "strength": round(float(strength), 3),
            "ratio": None if ratio is None else round(float(ratio), 3),
        }

    def _guard_target_above_table(self, position):
        """Reject wrist commands below the tabletop while over the table footprint."""
        if not self.table_guard_enabled:
            self.last_table_guard = {}
            return position, False
        table = self.env.task.objects.get(TABLE_KEY)
        if table is None or position is None:
            self.last_table_guard = {}
            return position, False
        world = np.asarray(self.adapter.target_in_world(position, "base"),
                           dtype=np.float64)
        low, high = aabb(self.env.client, table)
        guarded, active = guard_table_target(
            world, (low, high), self.table_clearance_m, margin_m=0.05)
        if not active:
            self.last_table_guard = {}
            return position, False
        self.table_guard_count += 1
        self.last_table_guard = {
            "original_world": [round(float(value), 4) for value in world],
            "guarded_world": [round(float(value), 4) for value in guarded],
            "table_top_m": round(float(high[2]), 4),
            "clearance_m": self.table_clearance_m,
        }
        return tuple(float(value) for value in self.adapter.to_base(guarded)), True

    def _slew_target(self, position, start_position=None, recovering=False):
        """Limit one camera-frame wrist move to the configured Cartesian speed."""
        wanted = np.asarray(position, dtype=np.float64)
        if self.last_commanded_target is None:
            # The bridge has no command history before the first tracking frame.
            # Start from the robot's measured wrist, never from an arbitrary first
            # operator target: that first-frame jump is what swept objects off the
            # table in the live cup trial.
            self.last_commanded_target = np.asarray(
                wanted if start_position is None else start_position,
                dtype=np.float64).copy()
            return tuple(float(value) for value in self.last_commanded_target), False
        if self.target_speed_m_s <= 0.0:
            self.last_commanded_target = wanted.copy()
            return tuple(float(value) for value in wanted), False
        previous = np.asarray(self.last_commanded_target, dtype=np.float64)
        offset = wanted - previous
        distance = float(np.linalg.norm(offset))
        if distance <= self.target_deadband_m:
            return tuple(float(value) for value in previous), False
        limit = min(0.04, self.target_speed_m_s * self.last_frame_dt)
        if recovering:
            limit = min(limit, ARM_TRACKING_RECOVERY_STEP_M)
        changed = distance > limit and limit > 0.0
        if changed:
            wanted = previous + offset * (limit / distance)
            self.target_slew_limited += 1
        self.last_commanded_target = wanted.copy()
        return tuple(float(value) for value in wanted), changed

    def _update_startup_gate(self, target_position, hand_frame=None,
                             actual_hand_frame=None):
        """Return whether intentional post-calibration motion has been confirmed."""
        target_position = np.asarray(target_position, dtype=np.float64)
        if self.startup_target_position is None:
            # The robot's load-time wrist and the bridge's calibrated neutral
            # are not guaranteed to coincide.  Use the first post-calibration
            # target as the zero the operator must intentionally leave.
            self.startup_target_position = target_position.copy()
            self.startup_hand_frame = (
                None if hand_frame is None
                else np.asarray(hand_frame, dtype=np.float64).copy())
        displacement = float(np.linalg.norm(
            target_position - self.startup_target_position))
        orientation_error = max(
            hand_frame_axis_error_deg(hand_frame, actual_hand_frame),
            hand_frame_axis_error_deg(hand_frame, self.startup_hand_frame))
        self.startup_orientation_error_deg = orientation_error
        self.startup_orientation_max_deg = max(
            self.startup_orientation_max_deg, orientation_error)
        if not self.tracking_started:
            self.startup_target_motion_max_m = max(
                self.startup_target_motion_max_m, displacement)
        if self.tracking_started:
            return True, displacement
        if self.tracking_frames <= self.startup_hold_frames:
            self.startup_motion_frames = 0
        elif (displacement >= self.startup_motion_m
              or orientation_error >= self.startup_orientation_deg):
            self.startup_motion_frames += 1
        else:
            self.startup_motion_frames = 0
        if (self.tracking_frames > self.startup_hold_frames
                and self.startup_motion_frames >= self.startup_confirm_frames):
            self.tracking_started = True
        return self.tracking_started, displacement

    def _write_telemetry_frame(self, raw, upper) -> None:
        if self._telemetry_file is None:
            return
        try:
            actual_hand = {}
            for name in self.hand_names:
                joint = self.env.robot_loader.all_joints.get(name)
                if joint is not None:
                    actual_hand[name] = round(float(p.getJointState(
                        self.env.robot_id, joint,
                        physicsClientId=self.env.client)[0]), 5)
            ball = self.env.task.objects.get("ball")
            ball_data = None
            grasp_key = next(
                (key for key in ("ball", "cube", "cup")
                 if self.env.task.objects.get(key) is not None),
                None)
            grasp_body = self.env.task.objects.get(grasp_key)
            grasp_data = None
            contacts = []
            if grasp_body is not None:
                position, orientation = p.getBasePositionAndOrientation(
                    grasp_body, physicsClientId=self.env.client)
                linear, angular = p.getBaseVelocity(
                    grasp_body, physicsClientId=self.env.client)
                grasp_data = {
                    "key": grasp_key,
                    "position": [round(float(value), 6) for value in position],
                    "orientation": [round(float(value), 6) for value in orientation],
                    "linear_velocity": [round(float(value), 6) for value in linear],
                    "angular_velocity": [round(float(value), 6) for value in angular],
                }
                if grasp_key == "ball":
                    ball_data = dict(grasp_data)
                for contact in p.getContactPoints(
                        bodyA=self.env.robot_id, bodyB=grasp_body,
                        physicsClientId=self.env.client):
                    link = int(contact[3])
                    info = p.getJointInfo(
                        self.env.robot_id, link,
                        physicsClientId=self.env.client)
                    link_name = info[12]
                    if isinstance(link_name, bytes):
                        link_name = link_name.decode("utf-8", errors="ignore")
                    contacts.append({
                        "link": str(link_name),
                        "distance_m": round(float(contact[8]), 6),
                        "normal_force_n": round(float(contact[9]), 4),
                        "tangential_force_n": round(
                            contact_tangential_force(contact), 4),
                        "slip_ratio": round(
                            contact_slip_ratio(contact), 4),
                    })
            hand_state = p.getLinkState(
                self.env.robot_id, self.grasp_link,
                computeForwardKinematics=True,
                physicsClientId=self.env.client)
            arm_world = getattr(upper, "world_arms", {}) or {}
            payload = {
                "frame": self.frames,
                "side": self.side,
                "raw_pinch": self.last_raw_pinch,
                "selected_pinch": self.last_pinch,
                "last_hand": self.last_hand,
                "actual_hand_joints": actual_hand,
                "hand_base_position": [
                    round(float(value), 6) for value in hand_state[4]],
                "hand_base_orientation": [
                    round(float(value), 6) for value in hand_state[5]],
                "arm_world": (None if arm_world.get(self.side) is None else
                              np.asarray(arm_world[self.side]).round(6).tolist()),
                "target_world": self.last_arm_target_world,
                "actual_wrist_world": self.last_arm_world,
                "arm_info": self.last_info,
                "ball": ball_data,
                "grasp_object": grasp_data,
                "task_success": bool(self.env.task.check_success()),
                "contacts": contacts,
                "ball_force_closure": bool(getattr(
                    self, "_ball_force_closure", False)),
                "ball_slip_ratio": (
                    None if getattr(self, "_ball_slip_ratio", None) is None
                    else round(float(self._ball_slip_ratio), 4)),
                "ball_slip_margin_ok": bool(getattr(
                    self, "_ball_slip_margin_ok", False)),
                "ball_closure_streak": int(getattr(
                    self, "_ball_closure_streak", 0)),
                "ball_sidewall_assist": sorted(
                    getattr(self, "_ball_sidewall_assist", set())),
                "ball_enclosure_assist": sorted(
                    getattr(self, "_ball_enclosure_assist", set())),
                "ball_thumb_gate_open": bool(getattr(
                    self, "_ball_thumb_gate_open", False)),
                "ball_capture_frames_remaining": max(
                    0, int(getattr(
                        self, "_ball_capture_until_frame", -1))
                    - int(getattr(self, "frames", 0))),
                "ball_capture_active": ball_capture_is_active(
                    getattr(self, "frames", 0),
                    getattr(self, "_ball_capture_until_frame", -1)),
                "ball_capture_started_frame": int(getattr(
                    self, "_ball_capture_started_frame", -1)),
                "ball_capture_trigger_reason": getattr(
                    self, "_ball_capture_trigger_reason", None),
                "ball_capture_trigger_contacts": getattr(
                    self, "_ball_capture_trigger_contacts", None),
                "ball_capture_target_position": (
                    None if getattr(
                        self, "_ball_capture_target_position", None) is None
                    else [round(float(value), 6) for value in
                          self._ball_capture_target_position]),
                "ball_capture_hand_frame_locked": bool(
                    getattr(self, "_ball_capture_hand_frame", None)
                    is not None),
                "ball_capture_exit_reason": getattr(
                    self, "_ball_capture_exit_reason", None),
                "ball_grasp_alignment_error_mm": (
                    None if getattr(
                        self, "_ball_alignment_error_m", None) is None
                    else round(1000.0 * float(
                        self._ball_alignment_error_m), 2)),
                "ball_pending_center_hold": bool(getattr(
                    self, "_ball_pending_center_hold", False)),
                "ball_center_hold_frames_remaining": max(
                    0, int(getattr(
                        self, "_ball_center_hold_until_frame", -1))
                    - int(getattr(self, "frames", 0))),
                "ball_finger_held_groups": sorted(
                    getattr(self, "_ball_finger_held_groups", set())),
                "ball_finger_forces_n": {
                    name: round(float(value), 4)
                    for name, value in getattr(
                        self, "_ball_finger_forces", {}).items()},
                "ball_finger_tangents_n": {
                    finger: round(float(state.get(
                        "filtered_tangent_n", 0.0)), 4)
                    for finger, state in getattr(
                        self, "_ball_finger_servo", {}).items()},
                "ball_finger_servo_targets": {
                    finger: {
                        name: round(float(value), 5)
                        for name, value in state.get(
                            "targets", {}).items()}
                    for finger, state in getattr(
                        self, "_ball_finger_servo", {}).items()},
                "grasp_weld_confirm_steps": (
                    BALL_GRASP_WELD_CONFIRM_STEPS),
                "grasp_candidate_steps": int(getattr(
                    self, "grasp_candidate_steps", 0)),
                "grasp_candidate_parent_link": getattr(
                    self, "grasp_candidate_anchor_link", None),
                "grasp_candidate_anchor_world": (
                    None if getattr(
                        self, "grasp_candidate_anchor_world", None) is None
                    else [round(float(value), 6) for value in
                          self.grasp_candidate_anchor_world]),
                "grasp_candidate_anchor_local": (
                    None if getattr(
                        self, "grasp_candidate_anchor_local", None) is None
                    else [round(float(value), 6) for value in
                          self.grasp_candidate_anchor_local]),
                "grasp_candidate_anchor_object_local": (
                    None if getattr(
                        self, "grasp_candidate_anchor_object_local", None)
                    is None else [round(float(value), 6) for value in
                                  self.grasp_candidate_anchor_object_local]),
                "grasp_constraint_active": bool(
                    self.grasp_constraint is not None),
                "grasp_constraint_parent_link": getattr(
                    self, "grasp_constraint_parent_link", None),
                "grasp_constraint_parent_name": getattr(
                    self, "grasp_constraint_parent_name", None),
                "grasp_constraint_anchor_world": (
                    None if getattr(
                        self, "grasp_constraint_anchor_world", None) is None
                    else [round(float(value), 6) for value in
                          self.grasp_constraint_anchor_world]),
                "grasp_constraint_proxy": bool(
                    self.grasp_assist_enabled),
                "grasp_constraint_anchor_valid": bool(
                    self.grasp_constraint is not None
                    and grasp_anchor_link_valid(
                        getattr(self, "grasp_constraint_parent_name", None),
                        str(getattr(
                            getattr(self, "env", None), "task_name", "")))
                    and getattr(
                        self, "grasp_constraint_anchor_world", None)
                    is not None),
                "grasp_release_requested": bool(
                    (self.last_hand or {}).get(
                        "grasp_release_requested", False)),
                "release_collision_restore_steps": int(getattr(
                    self, "_deferred_collision_steps", 0)),
            }
            self._telemetry_file.write(json.dumps(
                payload, ensure_ascii=False, separators=(",", ":"),
                default=telemetry_json_default) + "\n")
            self._telemetry_file.flush()
        except (AttributeError, TypeError, ValueError, p.error) as error:
            if not getattr(self, "_telemetry_error_reported", False):
                print("[camera] telemetry write failed: %s: %s"
                      % (type(error).__name__, error), flush=True)
                self._telemetry_error_reported = True
            return

    def _read_frame(self, window=_FRAME_UNSET, upper=None, raw=None) -> None:
        """读一帧摄像头 -> 重定向 -> IK -> 写进 ``self.action``。"""
        actual_before = None
        try:
            self.adapter.record_posture(self.side)
            actual_before = np.asarray(
                self.adapter.measure(self.side)[0], dtype=np.float64)
        except Exception:  # noqa: BLE001 - disconnect / first frame
            pass
        if window is _FRAME_UNSET:
            window = self.source.next_frame()
            upper = self.source.arms()
            raw = self.source.last_raw_frame or {}
        if getattr(self.source, "exhausted", False):
            self.stopped = True
        self.frames += 1
        if (self.camera_view_path is not None
                and (self.frames % 30) == 0
                and save_camera_view(
                    self.env, str(self.env.robot_type),
                    self.camera_view_path)):
            self._camera_view_save_count += 1
        raw = raw or {}
        self._update_hand(window)
        self._write_telemetry_frame(raw, upper)
        for side in ("left", "right"):
            self.hand_frames[side] += int(raw.get(side) is not None)
        now = time.time()
        delta = None if self.last_frame_at is None else max(now - self.last_frame_at, 1e-3)
        self.last_frame_at = now
        if delta is not None:
            self.last_frame_dt = delta
        targets = self.bridge.update(arms_world=upper, hands=raw, frame_dt=delta)
        target = targets[self.env.robot_type][self.side]
        self.last_target = target.describe()
        self._note_progress(raw, target)
        if self.preview and not self._draw_preview(raw, upper, target):
            self.stopped = True
        if target.position is None:
            self.bad_sides += 1
            self._tracking_recovery_frames = ARM_TRACKING_RECOVERY_FRAMES
            if actual_before is not None:
                self.last_commanded_target = np.asarray(
                    self.adapter.to_base(actual_before),
                    dtype=np.float64).copy()
            self.last_info = {
                "valid": bool(target.valid),
                "held": bool(target.held),
                "reason": target.reason,
                "source": target.source,
                "tracking_recovery_frames": self._tracking_recovery_frames,
            }
            return
        arm_world = getattr(upper, "world_arms", {}) or {}
        arm_gate = getattr(self, "_arm_motion_gate", None)
        self._arm_stationary = (
            bool(arm_gate.update(arm_world.get(self.side)))
            if arm_gate is not None else False)
        hand_frame = self.bridge.hand_frame_target()[self.side]
        if self.calibrated:
            self.tracking_frames += 1
            was_tracking = self.tracking_started
            try:
                actual_hand_frame = self.adapter.hand_geometry_base(self.side)
            except (AttributeError, p.error):
                actual_hand_frame = None
            gate_open, displacement = self._update_startup_gate(
                target.position, hand_frame, actual_hand_frame)
            if not gate_open:
                if actual_before is not None:
                    actual_base = np.asarray(
                        self.adapter.to_base(actual_before), dtype=np.float64)
                    self.startup_arm_drift_max_m = max(
                        self.startup_arm_drift_max_m,
                        float(np.linalg.norm(actual_base - self.startup_position)))
                    self.startup_arm_drift_samples += 1
                self.last_info = {
                    "valid": True,
                    "held": True,
                    "reason": "post-calibration startup hold",
                    "startup_motion_mm": round(displacement * 1000.0, 2),
                    "startup_motion_threshold_mm": round(
                        self.startup_motion_m * 1000.0, 2),
                    "startup_orientation_error_deg": round(
                        self.startup_orientation_error_deg, 2),
                    "startup_orientation_threshold_deg": round(
                        self.startup_orientation_deg, 2),
                    "startup_orientation_max_deg": round(
                        self.startup_orientation_max_deg, 2),
                    "startup_hand_frame_available": hand_frame is not None,
                    "startup_actual_hand_frame_available": (
                        actual_hand_frame is not None),
                    "startup_motion_confirm_frames": self.startup_motion_frames,
                    "startup_motion_confirm_required": self.startup_confirm_frames,
                    "startup_target_motion_max_mm": round(
                        self.startup_target_motion_max_m * 1000.0, 2),
                    "startup_arm_drift_max_mm": round(
                        self.startup_arm_drift_max_m * 1000.0, 2),
                    "startup_target_position": [
                        round(float(value), 4)
                        for value in self.startup_target_position],
                    "startup_pose": "strong motor hold",
                }
                return
            if not was_tracking:
                if self.mouse_setup and not self.mouse_picking_closed:
                    p.configureDebugVisualizer(
                        p.COV_ENABLE_MOUSE_PICKING, 0,
                        physicsClientId=self.env.client)
                    self.mouse_picking_closed = True
                    print("[camera] setup mouse picking OFF; the robot must now "
                          "complete the task by contact", flush=True)
                self._unfreeze_task_objects(
                    self.env, only=((self.delayed_physics_object,)
                                    if self.delayed_physics_object else None))
        start_base = (None if actual_before is None
                      else self.adapter.to_base(actual_before))
        frame_start_command = (
            None if self.last_commanded_target is None
            else np.asarray(
                self.last_commanded_target, dtype=np.float64).copy())
        grasp_settle_frames = int(getattr(
            self, "_grasp_settle_frames", 0))
        grasp_settle_hold = bool(
            grasp_settle_frames > 0
            and self.last_commanded_target is not None)
        ball_capture_hold = bool(
            not bool((getattr(self, "last_hand", None) or {}).get(
                "grasp_release_requested", False))
            and self.frames
            <= int(getattr(self, "_ball_capture_until_frame", -1))
            and self.last_commanded_target is not None)
        ball_center_hold = bool(
            not bool((getattr(self, "last_hand", None) or {}).get(
                "grasp_release_requested", False))
            and self.frames
            <= int(getattr(self, "_ball_center_hold_until_frame", -1))
            and self.last_commanded_target is not None)
        if grasp_settle_frames > 0:
            self._grasp_settle_frames = grasp_settle_frames - 1
        if (grasp_settle_hold
                and self.last_commanded_target is not None):
            wanted = tuple(float(value) for value in self.last_commanded_target)
            target_slew_limited = False
        else:
            recovering = self._tracking_recovery_frames > 0
            wanted, target_slew_limited = self._slew_target(
                target.position, start_position=start_base,
                recovering=recovering)
            if self._tracking_recovery_frames > 0:
                self._tracking_recovery_frames -= 1
        wanted, table_guarded = self._guard_target_above_table(wanted)
        if table_guarded:
            self.last_commanded_target = np.asarray(wanted, dtype=np.float64)
        grasp_alignment_m = 0.0
        ball_reference_gap_m = getattr(
            self, "_ball_reference_gap_m", None)
        if (not bool((getattr(self, "last_hand", None) or {}).get(
                    "grasp_release_requested", False))
                and ball_reference_gap_m is not None
                and ball_reference_gap_m
                <= BALL_PREGRASP_ALIGNMENT_DISTANCE_M
                and getattr(self, "ball_pinch_center_local", None) is not None):
            try:
                ball = self.env.task.objects.get("ball")
                hand_state = p.getLinkState(
                    self.env.robot_id, self.grasp_link,
                    computeForwardKinematics=True,
                    physicsClientId=self.env.client)
                observed_ball_position = np.asarray(p.getBasePositionAndOrientation(
                    ball, physicsClientId=self.env.client)[0],
                    dtype=np.float64)
                ball_position = ball_capture_target_position(
                    observed_ball_position,
                    getattr(self, "_ball_capture_target_position", None))
                local_offset, _ = p.multiplyTransforms(
                    [0.0, 0.0, 0.0], hand_state[5],
                    self.ball_pinch_center_local, [0.0, 0.0, 0.0, 1.0],
                    physicsClientId=self.env.client)
                desired_hand = ball_position - np.asarray(
                    local_offset, dtype=np.float64)
                delta = desired_hand - np.asarray(
                    hand_state[4], dtype=np.float64)
                distance = float(np.linalg.norm(delta))
                if distance > BALL_GRASP_ALIGNMENT_STEP_M:
                    delta *= BALL_GRASP_ALIGNMENT_STEP_M / distance
                grasp_alignment_m = float(np.linalg.norm(delta))
                wanted = tuple(
                    float(value + change)
                    for value, change in zip(wanted, delta))
                self.last_commanded_target = np.asarray(
                    wanted, dtype=np.float64)
            except (AttributeError, TypeError, p.error):
                grasp_alignment_m = 0.0
        proxy_ball_constraint = bool(
            self.grasp_constraint is not None
            and self.grasped_object == "ball"
            and self.grasp_constraint_mode in (
                "contact_finger_proxy", "manual_proxy"))
        if (not proxy_ball_constraint
                and ball_reference_gap_m is not None
                and ball_reference_gap_m
                <= BALL_PREGRASP_ALIGNMENT_DISTANCE_M
                and frame_start_command is not None):
            wanted_array, near_ball_limited = limit_pose_step(
                frame_start_command, wanted, BALL_NEAR_WRIST_STEP_M)
            if near_ball_limited:
                wanted = tuple(float(value) for value in wanted_array)
                self.last_commanded_target = wanted_array.copy()
                self.target_slew_limited += 1
        lift_slow_limited = False
        lift_start_z = getattr(self, "_ball_grasp_lift_z", None)
        ball_lift_load_ok = bool(
            getattr(self, "_ball_force_closure", False)
            and getattr(self, "_ball_slip_margin_ok", False)) or (
                proxy_ball_constraint)
        ball_hold_active = bool(
            (self.contact_grip_active
             and self.contact_grip_object == "ball")
            or proxy_ball_constraint)
        if (ball_hold_active
                and not proxy_ball_constraint
                and ball_lift_load_ok
                and frame_start_command is not None
                and lift_start_z is not None):
            try:
                ball_z = float(p.getBasePositionAndOrientation(
                    self.env.task.objects["ball"],
                    physicsClientId=self.env.client)[0][2])
            except (KeyError, TypeError, p.error):
                ball_z = float(lift_start_z)
            if ball_z < float(lift_start_z) + BALL_LIFT_CLEARANCE_M:
                wanted_array, lift_slow_limited = limit_pose_step(
                    frame_start_command, wanted, BALL_LIFT_SLOW_STEP_M)
                wanted = tuple(float(value) for value in wanted_array)
                self.last_commanded_target = wanted_array.copy()
                if lift_slow_limited:
                    self.target_slew_limited += 1
        elif (ball_hold_active
              and not ball_lift_load_ok
              and frame_start_command is not None):
            # Do not pull away from a contact that is slipping or no longer
            # force-closed.  Keep the wrist still while the hand controller
            # raises preload and waits for the friction margin to recover.
            wanted = tuple(float(value) for value in frame_start_command)
        current_shoulder = np.asarray(
            self.adapter.to_base(self.adapter.arm_points(self.side)["upper"]),
            dtype=np.float64)
        shoulder_shift = current_shoulder - self.arm_anchor_base
        wanted = tuple(float(value + shift) for value, shift in zip(wanted, shoulder_shift))
        elbow = (None if target.elbow is None else
                 tuple(float(value + shift) for value, shift in zip(target.elbow, shoulder_shift)))
        target_world = np.asarray(
            self.adapter.target_in_world(wanted, "base"), dtype=np.float64)
        orientation = None
        orientation_frame = "absolute"
        settle_frame = getattr(self, "_grasp_settle_hand_frame", None)
        capture_frame = getattr(self, "_ball_capture_hand_frame", None)
        hand_frame = ball_capture_hand_frame(
            hand_frame, capture_frame, ball_capture_hold)
        if grasp_settle_hold and settle_frame is not None:
            hand_frame = np.asarray(settle_frame, dtype=np.float64).copy()
        if self.wrist_pose and hand_frame is not None:
            orientation = self.adapter.hand_target_orientation(
                self.side, hand_frame, source="base")
        elif self.wrist_pose:
            orientation = self.bridge.orientation_target()[self.side]
            orientation_frame = "neutral"
        bend = self.bridge.elbow_bend_target()[self.side]
        posture = (None if bend is None
                   else self.adapter.posture_from_bend(self.side, bend))
        # Every hand-base task uses the same order: wrist+elbow position first,
        # then palm orientation on the fixed arm posture.  Mixing the two
        # objectives lets the palm target trap a cross-body arm in the wrong
        # elbow branch, while threshold-based switching adds task-dependent
        # branch chatter.
        hand_orientation_in_first_pass = (
            hand_frame is not None and self.env.robot_type == "g1")
        solve_orientation = camera_first_pass_orientation(
            hand_frame, orientation, self.env.robot_type)
        arm_state_before = {
            int(index): float(p.getJointState(
                self.env.robot_id, int(index),
                physicsClientId=self.env.client)[0])
            for index, _name in self.adapter.arm[self.side]}
        arm_action_before = {
            name: float(self.action[self.names[name]])
            for _index, name in self.adapter.arm[self.side]
            if name in self.names}
        values = self.adapter.solve(
            self.side, wanted, source="base", elbow=elbow,
            orientation=solve_orientation, orientation_frame=orientation_frame,
            posture=posture, elbow_pass="last")
        if hand_frame is not None:
            self.adapter.last_hand_frame_base[self.side] = np.asarray(
                hand_frame, dtype=np.float64).copy()
        if orientation is not None and not hand_orientation_in_first_pass:
            values = self.adapter.refine_orientation(
                self.side, wanted, orientation, source="base",
                orientation_frame=orientation_frame, arm_values=values)
        solution_residual_mm = float(self.adapter.residual_mm(self.side))
        solution_rejected = not arm_solution_acceptable(solution_residual_mm)
        if solution_rejected:
            self.solution_rejected_frames += 1
            for index, value in arm_state_before.items():
                p.resetJointState(
                    self.env.robot_id, index, value,
                    physicsClientId=self.env.client)
            if actual_before is not None:
                self.last_commanded_target = np.asarray(
                    self.adapter.to_base(actual_before),
                    dtype=np.float64).copy()
            self._tracking_recovery_frames = ARM_TRACKING_RECOVERY_FRAMES
            values = arm_action_before
        if actual_before is not None and self.last_arm_target_world is not None:
            self.last_arm_error_mm = round(1000.0 * float(np.linalg.norm(
                actual_before - np.asarray(self.last_arm_target_world))), 2)
            if self.frames % 20 == 0:
                print("[camera] wrist target=%s actual=%s lag=%.1f mm"
                      % ([round(float(v), 3) for v in self.last_arm_target_world],
                         [round(float(v), 3) for v in actual_before],
                         self.last_arm_error_mm), flush=True)
        self.last_arm_world = actual_before
        self.last_arm_target_world = target_world
        action = np.array(self.action, dtype=np.float64, copy=True)
        for name, value in values.items():
            slot = self.names.get(name)
            if slot is not None and slot < action.size:
                action[slot] = float(value)
        self.action = action
        world_hand_frame = self.bridge.hand_frame_world_target()[self.side]
        try:
            solved_hand_frame = self.adapter.hand_geometry_base(self.side)
        except (AttributeError, p.error):
            solved_hand_frame = None

        def _frame_column(frame, column):
            return (None if frame is None else [
                round(float(value), 5)
                for value in np.asarray(frame, dtype=np.float64)[:, column]])

        self.last_info = {
            "valid": bool(target.valid), "held": bool(target.held),
            "reason": target.reason, "source": target.source,
            "arm_landmark_stationary": bool(
                getattr(self, "_arm_stationary", False)),
            "arm_landmark_motion": (
                None if getattr(self, "_arm_motion_gate", None) is None
                or self._arm_motion_gate.motion is None
                else round(float(self._arm_motion_gate.motion), 5)),
            "left_ratio": round(self.hand_frames["left"] / max(self.frames, 1), 3),
            "right_ratio": round(self.hand_frames["right"] / max(self.frames, 1), 3),
            "hand_valid": bool(self.last_hand.get("valid")),
            "table_guard": table_guarded,
            "table_guard_count": self.table_guard_count,
            "grasp_alignment_mm": round(grasp_alignment_m * 1000.0, 2),
            "grasp_settle_frames_remaining": int(getattr(
                self, "_grasp_settle_frames", 0)),
            "ball_lift_slow_limited": bool(lift_slow_limited),
            "ball_capture_hold": bool(ball_capture_hold),
            "target_slew_limited": target_slew_limited,
            "target_slew_limited_frames": self.target_slew_limited,
            "tracking_recovery_frames": self._tracking_recovery_frames,
            "solution_rejected": bool(solution_rejected),
            "solution_rejected_frames": self.solution_rejected_frames,
            "solution_residual_limit_mm": ARM_SOLUTION_REJECT_MM,
            "arm_solve_order": (
                "position_then_orientation"
                if hand_frame is not None and not hand_orientation_in_first_pass
                else "combined"),
            "wrist_pose": self.wrist_pose,
            "hand_frame_source": ("hand_base" if hand_frame is not None
                                  else "wrist_relative"),
            "hand_world_fingers": _frame_column(world_hand_frame, 0),
            "hand_world_thumb": _frame_column(world_hand_frame, 1),
            "hand_world_normal": _frame_column(world_hand_frame, 2),
            "hand_target_fingers": _frame_column(hand_frame, 0),
            "hand_target_thumb": _frame_column(hand_frame, 1),
            "hand_target_normal": _frame_column(hand_frame, 2),
            "hand_solved_fingers": _frame_column(solved_hand_frame, 0),
            "hand_solved_thumb": _frame_column(solved_hand_frame, 1),
            "hand_solved_normal": _frame_column(solved_hand_frame, 2),
            "hand_frame_error_deg": round(
                float(self.adapter.hand_frame_error_deg(self.side)), 2),
            "wrist_joints_rad": {
                name: round(float(p.getJointState(
                    self.env.robot_id, index,
                    physicsClientId=self.env.client)[0]), 5)
                for index, name in self.adapter.wrist.get(self.side, ())
            },
            "shoulder_shift_mm": round(
                1000.0 * float(np.linalg.norm(shoulder_shift)), 2),
            "solution_residual_mm": round(solution_residual_mm, 2),
            "unmapped_joints": list(self.unmapped),
        }

    def _note_progress(self, raw, target) -> None:
        """现场提示：第一帧说清怎么站，标定中报进度，标定好之后只在掉线时提示。"""
        if self.frames == 1:
            print("[camera] 站到摄像头前约 1.0-1.5 m，上半身（肩到指尖）完整入镜；"
                  "手举到胸前别乱动，等下面出现 cal=ok 再开始动", flush=True)
        status = self.bridge.status()
        if status != "cal=ok":
            if self.frames % 5 == 0:
                print("[camera] %s  %d frames  hands L=%d R=%d" % (
                    status, self.frames,
                    int(raw.get("left") is not None),
                    int(raw.get("right") is not None)), flush=True)
            return
        if not self.calibrated:
            self.calibrated = True
            print("[camera] cal=ok（%d 帧标定完成）-> 机器人这一侧臂开始跟手" % self.frames,
                  flush=True)
        if target.position is None and (self.frames % 10) == 0:
            print("[camera] 这一帧没跟手：%s（%d 帧里 %d 次）" % (
                target.reason, self.frames, self.bad_sides), flush=True)

    def apply_action(self, env) -> None:
        """Apply arm and hand targets with separate motor-force budgets."""
        if (self.tracking_started
                and contact_grip_update_due(
                    getattr(env, "task_name", ""),
                    getattr(self, "steps", 0),
                    BALL_CONTACT_SERVO_DECIMATION)):
            self._update_contact_grip(env)
        ball_servo_names = {
            name
            for state in getattr(
                self, "_ball_finger_servo", {}).values()
            for name in state.get("targets", {})}
        for slot, (name, joint) in enumerate(zip(env.action_joint_names,
                                                 env.action_joint_indices)):
            if slot >= len(self.action):
                break
            # Position servos at the normal 200 N budget sag under gravity and
            # contact before the operator has intentionally started.  Lock the
            # unchanged startup pose firmly until the action gate opens.
            if not self.tracking_started:
                force = (2000.0 if name in self.arm_names
                         else self.hand_force)
            elif name in ball_servo_names:
                force = ball_finger_motor_force(name, self.hand_force)
            else:
                force = self.arm_force if name in self.arm_names else self.hand_force
            p.setJointMotorControl2(
                env.robot_id, int(joint), p.POSITION_CONTROL,
                targetPosition=float(self.action[slot]), force=force,
                physicsClientId=env.client)
        if self.tracking_started:
            self._update_grasp_assist(env)
            self._maybe_capture_lift_snapshot(env)

    def _maybe_capture_lift_snapshot(self, env) -> None:
        """抓取建立之后再补一张「物体已经离台」的过程图（每个 trial 一张）。

        ``process/grasp/`` 拍在接触/焊接建立的那一帧，物体那时还在台面上；
        ``process/lift/`` 拍在它离台 ``LIFT_SNAPSHOT_M`` 之后，才是「拿起来了」。
        """
        if getattr(self, "_lift_snapshot_taken", False):
            return
        if getattr(self, "event_snapshot_dir", None) is None:
            return
        key = getattr(self, "grasped_object", None)
        if not key:
            return
        body = getattr(getattr(env, "task", None), "objects", {}).get(key)
        if body is None:
            return
        try:
            position = p.getBasePositionAndOrientation(
                body, physicsClientId=env.client)[0]
        except p.error:
            return
        base_z = getattr(self, "_grasp_attach_object_z", None)
        if base_z is None:
            self._grasp_attach_object_z = float(position[2])
            return
        if float(position[2]) - float(base_z) < LIFT_SNAPSHOT_M:
            return
        self._lift_snapshot_taken = True
        self._capture_event_snapshot(env, "lift", position)

    def _update_contact_grip(self, env) -> None:
        """Apply contact-aware finger compliance without attaching the object.

        The ball task uses a bounded preload servo: shallow contact continues
        closing by millimetres of joint travel, the desired normal-force band
        holds, and excessive force backs the target away.  Other object types
        retain the previous measured-joint contact hold.
        """
        last_pinch = getattr(self, "last_pinch", None) or {}
        finger = last_pinch.get("finger")
        strength = float(last_pinch.get("strength") or 0.0)
        if (getattr(self, "last_hand", None) or {}).get(
                "grasp_release_requested", False):
            self.contact_grip_active = False
            self.contact_grip_object = None
            self.contact_grip_targets = {}
            self.contact_grip_links = []
            self.contact_grip_open_steps = 0
            self._grasp_settle_frames = 0
            self._grasp_settle_hand_frame = None
            self._ball_grasp_lift_z = None
            self._ball_force_closure = False
            self._ball_slip_ratio = None
            self._ball_slip_margin_ok = False
            self._ball_sidewall_assist = set()
            self._ball_enclosure_assist = set()
            self._ball_thumb_gate_open = False
            self._ball_capture_until_frame = -1
            self._ball_capture_exit_reason = "release requested"
            self._ball_capture_hand_frame = None
            self._ball_capture_target_position = None
            self._ball_alignment_error_m = None
            self._ball_pending_center_hold = False
            self._ball_closure_streak = 0
            self._ball_closure_streak_frame = -1
            self._ball_finger_holds = {}
            self._ball_finger_held_groups = set()
            self._ball_finger_servo = {}
            self._ball_finger_forces = {}
            self._ball_finger_commands = {}
            self._ball_finger_servo_frame = -1
            return
        task_name = str(getattr(env, "task_name", ""))
        if (task_name in WELD_TASKS_WITHOUT_CONTACT_GRIP
                and getattr(self, "grasp_assist_enabled", False)
                and not getattr(self, "manual_grasp", False)
                and getattr(self, "grasp_constraint", None) is None):
            # Cube and cup welds need the fingers to keep closing after first
            # touch.  The generic two-contact stop below would freeze them
            # before a stable enclosure exists.
            self.contact_grip_active = False
            self.contact_grip_object = None
            self.contact_grip_targets = {}
            self.contact_grip_links = []
            self.contact_grip_open_steps = 0
            return
        if getattr(self, "grasp_constraint", None) is not None:
            if str(getattr(env, "task_name", "")).startswith("ball"):
                # The pre-weld contact servo is the only source that has all
                # three fingertips in the validated opposition shape.  The
                # raw Dex fist can re-open the thumb immediately after the
                # weld; preserve the verified targets until explicit release.
                action = np.array(self.action, dtype=np.float64, copy=True)
                for state in getattr(
                        self, "_ball_finger_servo", {}).values():
                    for name, value in state.get("targets", {}).items():
                        slot = self.names.get(name)
                        if slot is not None and slot < action.size:
                            action[slot] = float(value)
                self.action = action
            elif getattr(self, "grasp_hold_targets", None):
                action = np.array(self.action, dtype=np.float64, copy=True)
                for name, value in self.grasp_hold_targets.items():
                    slot = self.names.get(name)
                    if slot is not None and slot < action.size:
                        action[slot] = float(value)
                self.action = action
            return
        if str(getattr(env, "task_name", "")).startswith("ball"):
            self._ball_force_closure = False
            self._ball_slip_ratio = None
            self._ball_slip_margin_ok = False
            self._ball_sidewall_assist = set()
            self._ball_enclosure_assist = set()
            self._ball_alignment_error_m = None
            self._ball_pending_center_hold = False
        ball_contact_held = bool(
            getattr(self, "contact_grip_active", False)
            and getattr(self, "contact_grip_object", None) == "ball")
        ball_hand_intent = bool(
            (finger in ("fist", "index", "middle") and strength >= 0.25)
            or float((getattr(self, "last_hand", None) or {}).get(
                "dex_raw_finger_closure", 0.0) or 0.0) >= 0.35
            or bool((getattr(self, "last_hand", None) or {}).get(
                "ball_grasp_near_candidate", False)))
        ball_gap_mm = (getattr(self, "last_hand", None) or {}).get(
            "ball_pinch_gap_mm")
        capture_active = ball_capture_is_active(
            getattr(self, "frames", 0),
            getattr(self, "_ball_capture_until_frame", -1))
        ball_three_finger = bool(
            (capture_active
             or getattr(self, "_ball_pinch_active", False)
             or ball_contact_held
             or (str(getattr(env, "task_name", "")).startswith("ball")
                 and ball_hand_intent
                 and ball_gap_mm is not None
                 and float(ball_gap_mm) <= 200.0))
            and env.task.objects.get("ball") is not None)
        assist_sidewalls = bool(
            ball_three_finger
            and (finger == "fist"
                 or getattr(self, "_ball_pinch_active", False)
                 or capture_active
                 or float((getattr(self, "last_hand", None) or {}).get(
                     "dex_raw_finger_closure", 0.0) or 0.0) >= 0.35))
        if finger == "fist" and not ball_three_finger and not capture_active:
            # An explicit fist must keep closing all four fingers. Contact
            # stopping is a pinch-compliance aid, not a way to freeze a fist
            # halfway closed against the ball or an obstacle.
            self.contact_grip_active = False
            self.contact_grip_object = None
            self.contact_grip_targets = {}
            self.contact_grip_links = []
            self.contact_grip_open_steps = 0
            self._grasp_settle_frames = 0
            self._grasp_settle_hand_frame = None
            self._ball_grasp_lift_z = None
            self._ball_force_closure = False
            self._ball_slip_ratio = None
            self._ball_slip_margin_ok = False
            self._ball_closure_streak = 0
            self._ball_closure_streak_frame = -1
            self._ball_sidewall_assist = set()
            self._ball_enclosure_assist = set()
            self._ball_thumb_gate_open = False
            self._ball_capture_until_frame = -1
            self._ball_capture_exit_reason = "explicit fist without ball"
            self._ball_capture_hand_frame = None
            self._ball_capture_target_position = None
            self._ball_center_hold_until_frame = -1
            self._ball_alignment_error_m = None
            self._ball_pending_center_hold = False
            self._ball_finger_holds = {}
            self._ball_finger_held_groups = set()
            self._ball_finger_servo = {}
            self._ball_finger_forces = {}
            self._ball_finger_commands = {}
            self._ball_finger_servo_frame = -1
            return
        pinching = (ball_three_finger
                    or (finger in ("index", "middle") and strength >= 0.25))

        if getattr(self, "contact_grip_active", False):
            if pinching:
                self.contact_grip_open_steps = 0
            else:
                self.contact_grip_open_steps += 1
                release_steps = getattr(self, "grasp_release_confirm_steps", 96)
                if self.contact_grip_open_steps >= release_steps:
                    self.contact_grip_active = False
                    self.contact_grip_object = None
                    self.contact_grip_targets = {}
                    self.contact_grip_links = []
                    self.contact_grip_open_steps = 0
                    self._grasp_settle_frames = 0
                    self._grasp_settle_hand_frame = None
                    self._ball_grasp_lift_z = None
                    self._ball_force_closure = False
                    self._ball_slip_ratio = None
                    self._ball_slip_margin_ok = False
                    self._ball_closure_streak = 0
                    self._ball_closure_streak_frame = -1
                    self._ball_sidewall_assist = set()
                    self._ball_enclosure_assist = set()
                    self._ball_thumb_gate_open = False
                    self._ball_capture_until_frame = -1
                    self._ball_capture_exit_reason = "grip released"
                    self._ball_capture_hand_frame = None
                    self._ball_capture_target_position = None
                    self._ball_center_hold_until_frame = -1
                    self._ball_alignment_error_m = None
                    self._ball_pending_center_hold = False
                    self._ball_finger_holds = {}
                    self._ball_finger_held_groups = set()
                    self._ball_finger_servo = {}
                    self._ball_finger_forces = {}
                    self._ball_finger_commands = {}
                    self._ball_finger_servo_frame = -1
            if self.contact_grip_active and not ball_three_finger:
                action = np.array(self.action, dtype=np.float64, copy=True)
                targets = dict(getattr(
                    self, "_ball_finger_holds", {}) or {})
                targets.update(self.contact_grip_targets)
                for name, value in targets.items():
                    slot = self.names.get(name)
                    if slot is not None and slot < action.size:
                        action[slot] = float(value)
                self.action = action
                return

        if not pinching:
            return
        key = ("ball" if ball_three_finger else
               (getattr(self, "grasp_feedback", None) or {}).get("object"))
        if not key or key == TABLE_KEY:
            return
        if not contact_grip_object_allowed(
                getattr(env, "task_name", ""), key):
            # Nearby receptacles are task geometry, not part of the grasp.
            # A trashcan contact must never freeze the hand controls.
            return
        body = env.task.objects.get(key)
        if body is None:
            return
        try:
            contacts = p.getContactPoints(
                bodyA=env.robot_id, bodyB=body,
                physicsClientId=env.client)
        except p.error:
            return
        links = {int(contact[3]) for contact in contacts}
        names = []
        for link in links:
            info = p.getJointInfo(
                env.robot_id, link, physicsClientId=env.client)
            raw = info[12]
            names.append(raw.decode("utf-8", "ignore")
                         if isinstance(raw, bytes) else str(raw))
        lowered = [name.lower() for name in names]
        has_thumb = any("thumb" in name for name in lowered)
        has_finger = any(any(part in name for part in
                             ("index", "middle", "ring", "pinky"))
                         for name in lowered)
        contacted_fingers = {
            part
            for name in lowered
            for part in ("index", "middle", "ring", "pinky")
            if part in name
        }
        thumb_opposed = has_thumb_opposition(lowered)
        thumb_pose_opposed = False
        try:
            thumb_yaw_joint = env.robot_loader.all_joints[
                "R_thumb_proximal_yaw_joint"]
            thumb_pitch_joint = env.robot_loader.all_joints[
                "R_thumb_proximal_pitch_joint"]
            thumb_yaw = float(p.getJointState(
                env.robot_id, thumb_yaw_joint,
                physicsClientId=env.client)[0])
            thumb_pitch = float(p.getJointState(
                env.robot_id, thumb_pitch_joint,
                physicsClientId=env.client)[0])
            thumb_pose_opposed = thumb_opposition_pose_ready(
                thumb_yaw, thumb_pitch)
        except (AttributeError, KeyError, TypeError, p.error):
            thumb_pose_opposed = not bool(
                getattr(self, "ball_enclosure_targets", {}))
        ball_alignment_error_m = None
        if (ball_three_finger
                and getattr(self, "ball_pinch_center_local", None) is not None
                and getattr(self, "grasp_link", None) is not None):
            try:
                ball_body = env.task.objects.get("ball")
                hand_state = p.getLinkState(
                    env.robot_id, self.grasp_link,
                    computeForwardKinematics=True,
                    physicsClientId=env.client)
                ball_position = np.asarray(
                    p.getBasePositionAndOrientation(
                        ball_body, physicsClientId=env.client)[0],
                    dtype=np.float64)
                sphere_center, _ = p.multiplyTransforms(
                    hand_state[4], hand_state[5],
                    np.asarray(
                        self.ball_pinch_center_local,
                        dtype=np.float64).tolist(),
                    [0, 0, 0, 1], physicsClientId=env.client)
                ball_alignment_error_m = float(np.linalg.norm(
                    ball_position - np.asarray(
                        sphere_center, dtype=np.float64)))
            except (AttributeError, KeyError, TypeError, p.error):
                ball_alignment_error_m = None
        if ball_three_finger:
            self._ball_alignment_error_m = ball_alignment_error_m
        if ball_three_finger:
            action = np.array(self.action, dtype=np.float64, copy=True)
            frame_index = int(getattr(self, "frames", 0))
            capture_active = bool(
                frame_index
                <= int(getattr(self, "_ball_capture_until_frame", -1)))
            if len(links) >= 2:
                self._ball_center_hold_until_frame = max(
                    int(getattr(
                        self, "_ball_center_hold_until_frame", -1)),
                    frame_index + 20)
            try:
                capture_ball_position = np.asarray(
                    p.getBasePositionAndOrientation(
                        body, physicsClientId=env.client)[0],
                    dtype=np.float64)
            except p.error:
                capture_ball_position = None
            self._latch_ball_capture(
                frame_index, ball_alignment_error_m, len(links),
                ball_position=capture_ball_position)
            self._ball_pending_center_hold = bool(
                len(links) >= 2
                and ball_alignment_error_m is not None
                and ball_alignment_error_m
                > BALL_GRASP_CENTER_TOLERANCE_M)
            if getattr(self, "_ball_finger_servo_frame", -1) != frame_index:
                self._ball_finger_commands = {}
                for name in self.hand_names:
                    slot = self.names.get(name)
                    if slot is not None and slot < action.size:
                        self._ball_finger_commands[name] = float(action[slot])
                self._ball_finger_servo_frame = frame_index

            servo = dict(getattr(self, "_ball_finger_servo", {}) or {})
            for finger_name in (
                    "thumb", "index", "middle", "ring", "pinky"):
                state = servo.get(finger_name)
                if state is None:
                    state = {
                        "targets": {},
                        "filtered_force_n": 0.0,
                        "filtered_tangent_n": 0.0,
                        "contact_engaged": False,
                        "contact_hold_updates": 0,
                    }
                    for name in self.hand_names:
                        if finger_name not in name.lower():
                            continue
                        slot = self.names.get(name)
                        if (slot is None
                                or slot >= len(env.action_joint_indices)):
                            continue
                        joint = int(env.action_joint_indices[slot])
                        state["targets"][name] = float(p.getJointState(
                            env.robot_id, joint,
                            physicsClientId=env.client)[0])
                    servo[finger_name] = state

            force_groups = {}
            tangent_groups = {}
            penetration_groups = {}
            slip_ratios = []
            for contact in contacts:
                link = int(contact[3])
                if link < 0:
                    continue
                link_name = p.getJointInfo(
                    env.robot_id, link,
                    physicsClientId=env.client)[12]
                link_name = link_name.decode(
                    "utf-8", errors="ignore").lower()
                penetration = contact_penetration_m(contact)
                for finger_name in (
                        "thumb", "index", "middle", "ring", "pinky"):
                    if finger_name in link_name:
                        penetration_groups[finger_name] = max(
                            penetration_groups.get(finger_name, 0.0),
                            penetration)
                try:
                    normal_force = max(0.0, float(contact[9]))
                except (IndexError, KeyError, TypeError):
                    normal_force = 0.0
                if normal_force <= 0.05:
                    continue
                tangential_force = contact_tangential_force(contact)
                slip_ratios.append(contact_slip_ratio(contact))
                for finger_name in (
                        "thumb", "index", "middle", "ring", "pinky"):
                    if finger_name in link_name:
                        force_groups[finger_name] = (
                            force_groups.get(finger_name, 0.0)
                            + normal_force)
                        tangent_groups[finger_name] = (
                            tangent_groups.get(finger_name, 0.0)
                            + tangential_force)

            sidewall_assist = set()
            enclosure_assist = set()
            thumb_capture_targets = {
                name: float(value)
                for name, value in getattr(
                    self, "ball_enclosure_targets", {}).items()
                if "thumb" in name.lower()}
            ring_capture_values = [
                float(value)
                for name, value in getattr(
                    self, "ball_enclosure_targets", {}).items()
                if "ring" in name.lower()]
            envelope_complete = bool(
                thumb_opposed
                and thumb_pose_opposed
                and {"index", "middle"} <= contacted_fingers
                and has_pinky_side_support(lowered))
            capture_centered = bool(
                ball_alignment_error_m is not None
                and ball_alignment_error_m
                <= BALL_GRASP_CENTER_TOLERANCE_M)
            thumb_gate_open = latched_ball_thumb_gate(
                getattr(self, "_ball_thumb_gate_open", False),
                capture_active,
                thumb_opposed, thumb_pose_opposed)
            preclosure_active = bool(
                assist_sidewalls
                and bool(force_groups)
                and capture_centered)
            for finger_name, state in servo.items():
                observed = float(force_groups.get(finger_name, 0.0))
                penetration = float(
                    penetration_groups.get(finger_name, 0.0))
                filtered = filter_contact_force(
                    state.get("filtered_force_n", 0.0), observed)
                state["filtered_force_n"] = filtered
                observed_tangent = float(
                    tangent_groups.get(finger_name, 0.0))
                filtered_tangent = float(
                    state.get("filtered_tangent_n", 0.0))
                filtered_tangent = filter_contact_force(
                    filtered_tangent, observed_tangent)
                state["filtered_tangent_n"] = filtered_tangent
                finger_supported = (
                    force_groups.get(finger_name, 0.0) > 0.05
                    or penetration > BALL_CONTACT_DEPTH_LIMIT_M)
                if finger_name == "thumb":
                    finger_supported = (
                        finger_supported and thumb_opposed)
                if finger_supported and not state.get(
                        "contact_engaged", False) and (
                            penetration <= BALL_CONTACT_DEPTH_LIMIT_M):
                    # On the first real contact, pull the command target back
                    # to the measured joint angle and hold it. This removes the
                    # "keep closing while the ball blocks" conflict.
                    for name in state.get("targets", {}):
                        slot = self.names.get(name)
                        if (slot is None or slot < 0
                                or slot >= len(env.action_joint_indices)):
                            continue
                        joint = int(env.action_joint_indices[slot])
                        state["targets"][name] = float(p.getJointState(
                            env.robot_id, joint,
                            physicsClientId=env.client)[0])
                    state["contact_engaged"] = True
                    state["contact_hold_updates"] = (
                        BALL_CONTACT_ENGAGE_HOLD_UPDATES)
                contact_hold = int(state.get(
                    "contact_hold_updates", 0)) > 0
                if penetration > BALL_CONTACT_DEPTH_LIMIT_M:
                    contact_hold = False
                if capture_active and not capture_centered:
                    contact_hold = False
                    state["contact_engaged"] = False
                if not finger_supported and not contact_hold:
                    state["contact_engaged"] = False
                for name, previous in state.get("targets", {}).items():
                    slot = self.names.get(name)
                    if slot is None or slot < 0 or slot >= action.size:
                        continue
                    desired = self._ball_finger_commands.get(name, previous)
                    needs_enclosure = not finger_supported
                    if finger_name == "thumb":
                        needs_enclosure = bool(
                            needs_enclosure or not thumb_pose_opposed)
                    if preclosure_active:
                        needs_enclosure = True
                    assist_finger = ball_enclosure_finger_assist(
                        finger_name,
                        needs_enclosure=needs_enclosure,
                        assist_sidewalls=assist_sidewalls,
                        capture_active=capture_active,
                        pinch_active=bool(getattr(
                            self, "_ball_pinch_active", False)),
                        has_contact=bool(force_groups),
                        capture_centered=bool(
                            ball_alignment_error_m is not None
                            and ball_alignment_error_m
                            <= BALL_GRASP_CENTER_TOLERANCE_M))
                    if (capture_active and not capture_centered
                            and finger_name not in (
                                "thumb", "index", "middle")):
                        # Keep the sidewall fingers conservative while the
                        # wrist centers, but the three gripping fingers must
                        # continue closing or they miss the short contact
                        # window entirely.
                        assist_finger = False
                    if assist_finger:
                        enclosure_values = [
                            float(value)
                            for target_name, value in getattr(
                                self, "ball_enclosure_targets", {}).items()
                            if finger_name in target_name.lower()]
                        if enclosure_values:
                            desired = max(
                                float(desired), max(enclosure_values))
                            enclosure_assist.add(finger_name)
                            if finger_name == "pinky":
                                sidewall_assist.add("pinky")
                    if (capture_active and finger_name == "thumb"
                            and name in thumb_capture_targets):
                        # Apply after enclosure assistance: max(operator, cage)
                        # must not re-expand the validated opposition pose.
                        desired = ball_thumb_capture_target(
                            desired, thumb_capture_targets[name],
                            capture_active)
                    if capture_active and finger_name == "ring":
                        desired = ball_ring_gentle_target(
                            ring_capture_values)
                    required_force = (
                        filtered_tangent
                        / max(
                            BALL_CONTACT_SLIP_MARGIN
                            * BALL_CONTACT_FRICTION_COEFFICIENT,
                            0.20))
                    preload_force = float(np.clip(
                        max(BALL_CONTACT_MIN_FORCE_N, required_force),
                        BALL_CONTACT_MIN_FORCE_N,
                        BALL_CONTACT_MAX_FORCE_N))
                    servo_force = filtered
                    if finger_name == "thumb" and not thumb_gate_open:
                        # Move the thumb off the web at approach speed. Its
                        # proximal contact must not freeze the opposition move.
                        servo_force = 0.0
                    elif preclosure_active and not finger_supported:
                        servo_force = 0.0
                    target = previous if contact_hold else contact_servo_target(
                        previous, desired, servo_force,
                        target_force=preload_force,
                        penetration_m=penetration)
                    state["targets"][name] = float(target)
                    action[slot] = float(target)
                if contact_hold:
                    state["contact_hold_updates"] = max(
                        0, int(state["contact_hold_updates"]) - 1)
            self._ball_finger_servo = servo
            self._ball_finger_forces = {
                finger_name: float(state.get("filtered_force_n", 0.0))
                for finger_name, state in servo.items()}
            self._ball_finger_held_groups = {
                finger_name for finger_name, force in force_groups.items()
                if force > 0.05}
            self._ball_sidewall_assist = sidewall_assist
            self._ball_enclosure_assist = enclosure_assist
            self._ball_thumb_gate_open = thumb_gate_open
            self._ball_slip_ratio = (
                max(slip_ratios) if slip_ratios else None)
            self._ball_slip_margin_ok = bool(
                slip_ratios
                and self._ball_slip_ratio
                <= BALL_CONTACT_SLIP_MARGIN
                * BALL_CONTACT_FRICTION_COEFFICIENT)
            self.action = action

            if (len(links) < 4 or not has_thumb
                    or not thumb_opposed
                    or not thumb_pose_opposed
                    or not {"index", "middle"} <= contacted_fingers
                    or not has_pinky_side_support(lowered)):
                self._ball_force_closure = False
                self._ball_closure_streak = 0
                return
            try:
                ball_position = p.getBasePositionAndOrientation(
                    body, physicsClientId=env.client)[0]
                self._ball_force_closure = contact_wrench_force_closure(
                    contacts, ball_position,
                    friction_coefficient=(
                        BALL_CONTACT_FRICTION_COEFFICIENT),
                    moment_scale_m=BALL_FORCE_CLOSURE_MOMENT_M)
            except p.error:
                self._ball_force_closure = False
            closure_frame = int(getattr(self, "frames", 0))
            if getattr(
                    self, "_ball_closure_streak_frame", -1) != closure_frame:
                closure_ready = bool(
                    self._ball_force_closure
                    and self._ball_slip_margin_ok
                    and {"thumb", "index", "middle", "pinky"}
                    <= set(force_groups))
                self._ball_closure_streak = (
                    int(getattr(self, "_ball_closure_streak", 0)) + 1
                    if closure_ready else 0)
                self._ball_closure_streak_frame = closure_frame
            if (not self._ball_force_closure
                    or not self._ball_slip_margin_ok
                    or not {"thumb", "index", "middle", "pinky"}
                    <= set(force_groups)
                    or self._ball_closure_streak
                    < BALL_CLOSURE_CONFIRM_FRAMES):
                return
            if not getattr(self, "contact_grip_active", False):
                self.contact_grip_active = True
                self.contact_grip_object = str(key)
                self.contact_grip_targets = {}
                self.contact_grip_links = list(names)
                self.contact_grip_count += 1
                self.contact_grip_open_steps = 0
                self._grasp_settle_frames = BALL_GRASP_SETTLE_FRAMES
                self._ball_capture_until_frame = -1
                self._ball_capture_hand_frame = None
                self._ball_capture_target_position = None
                self._ball_capture_exit_reason = "force closure confirmed"
                try:
                    self._grasp_settle_hand_frame = np.asarray(
                        self.bridge.hand_frame_target()[self.side],
                        dtype=np.float64).copy()
                except (AttributeError, TypeError):
                    self._grasp_settle_hand_frame = None
                try:
                    self._ball_grasp_lift_z = float(
                        p.getBasePositionAndOrientation(
                            body, physicsClientId=env.client)[0][2])
                except p.error:
                    self._ball_grasp_lift_z = None
                print(
                    "[camera:%s] ball enclosure engaged; "
                    "contact-force preload active"
                    % getattr(self, "side", "?"), flush=True)
            return
        elif len(links) < 2 or not (has_thumb and has_finger):
            return

        targets = {}
        for name in self.hand_names:
            slot = self.names.get(name)
            if slot is None or slot >= len(env.action_joint_indices):
                continue
            joint = int(env.action_joint_indices[slot])
            targets[name] = float(p.getJointState(
                env.robot_id, joint, physicsClientId=env.client)[0])
        if not targets:
            return
        self.contact_grip_active = True
        self.contact_grip_object = str(key)
        self.contact_grip_targets = targets
        self.contact_grip_links = list(names)
        self.contact_grip_count += 1
        self.contact_grip_open_steps = 0
        print("[camera:%s] contact grip stop: %s on %d hand links"
              % (getattr(self, "side", "?"), key, len(links)), flush=True)
        action = np.array(self.action, dtype=np.float64, copy=True)
        for name, value in self.contact_grip_targets.items():
            slot = self.names.get(name)
            if slot is not None and slot < action.size:
                action[slot] = float(value)
        self.action = action

    def _latch_ball_capture(self, frame_index, alignment_error_m,
                            contact_count, ball_position=None) -> bool:
        """Latch a centered palm before contact count has fully developed.

        Finger contacts arrive at different times. Requiring two contacts at
        the exact frame the ball enters the palm centre misses the capture and
        lets the operator move the hand away while the cage is still closing.
        Once latched, position and palm orientation stay fixed for a bounded
        window; force closure still has to pass before any lift is allowed.
        """
        if getattr(self, "contact_grip_active", False):
            return False
        if (getattr(self, "last_hand", None) or {}).get(
                "grasp_release_requested", False):
            return False
        frame = int(frame_index)
        until = int(getattr(self, "_ball_capture_until_frame", -1))
        if frame <= until:
            return True
        if not ball_capture_entered(alignment_error_m, contact_count):
            return False
        current_frame = None
        try:
            # Freeze the hand frame that actually exists at the capture
            # instant.  The build-time pre-grasp frame can point in a
            # different wrist branch; latching it caused a 113-degree
            # one-frame snap in v75 and threw the ball out of the palm.
            adapter = getattr(self, "adapter", None)
            if adapter is not None:
                current_frame = adapter.hand_geometry_base(self.side)
            if current_frame is None:
                current_frame = self.bridge.hand_frame_target()[self.side]
            if current_frame is None:
                current_frame = getattr(
                    self, "ball_prepose_hand_frame_base", None)
        except (AttributeError, KeyError, TypeError):
            current_frame = None
        self._ball_capture_started_frame = frame
        self._ball_capture_until_frame = frame + BALL_CAPTURE_LATCH_FRAMES
        self._ball_capture_trigger_reason = "palm center entered capture zone"
        self._ball_capture_trigger_contacts = int(contact_count)
        self._ball_capture_hand_frame = (
            None if current_frame is None
            else np.asarray(current_frame, dtype=np.float64).copy())
        self._ball_capture_target_position = ball_capture_target_position(
            None, ball_position)
        self._ball_capture_exit_reason = None
        print("[camera:%s] ball capture latched at %.1f mm with %d contact(s)"
              % (getattr(self, "side", "?"),
                 1000.0 * float(alignment_error_m), int(contact_count)),
              flush=True)
        return True

    def _update_grasp_assist(self, env) -> None:
        """Latch a physically contacted object only while the operator is closing."""
        self._update_contact_feedback(env)
        if not self.grasp_assist_enabled or self.grasp_link is None:
            return
        task_name = str(getattr(env, "task_name", ""))
        if (task_name == "potbimanual"
                and not getattr(self, "manual_grasp", False)):
            # The dual camera policy owns this task's bilateral clamp.  The
            # generic path would weld the pot to a single hand-base link.
            return
        strength = float((self.last_pinch or {}).get("strength") or 0.0)
        if self.grasp_constraint is not None:
            hand_valid = bool((self.last_hand or {}).get("valid"))
            # Missing pinch classification while the ball occludes the hand is
            # not an open-hand command.  Release only after the hand pipeline
            # has positively observed an open hand for two camera frames.
            open_hand = (
                cup_weld_open_confirmed(self.last_hand)
                if self.grasped_object == "cup"
                else bool(
                    hand_valid
                    and (self.last_hand or {}).get(
                        "grasp_release_requested", False)))
            if open_hand:
                self.grasp_open_steps += 1
                release_steps = weld_release_confirm_steps(
                    self.grasped_object, self.grasp_release_confirm_steps)
                if self.grasp_open_steps >= release_steps:
                    released_key = self.grasped_object
                    p.removeConstraint(self.grasp_constraint,
                                       physicsClientId=env.client)
                    released_body = env.task.objects.get(released_key)
                    release_target = None
                    if released_body is not None:
                        try:
                            release_target = p.getBasePositionAndOrientation(
                                released_body,
                                physicsClientId=env.client)[0]
                        except p.error:
                            release_target = None
                    self._capture_event_snapshot(
                        env, "release", release_target)
                    released_links = list(getattr(
                        self, "grasp_constraint_collision_links", []))
                    if (released_body is not None
                            and released_key in CONTACT_WELD_OBJECTS):
                        try:
                            linear, _angular = p.getBaseVelocity(
                                released_body, physicsClientId=env.client)
                            p.resetBaseVelocity(
                                released_body,
                                gravity_only_release_velocity(
                                    linear).tolist(),
                                [0.0, 0.0, 0.0],
                                physicsClientId=env.client)
                        except p.error:
                            pass
                        # Keep hand-ball collision off while the still-closed
                        # fingers open.  Re-enabling it on the release step
                        # converts the proxy overlap into a sideways impulse.
                        self._deferred_collision_body = int(released_body)
                        self._deferred_collision_links = released_links
                        self._deferred_collision_steps = max(
                            RELEASED_COLLISION_HOLD_STEPS,
                            self.substeps * 4)
                    elif released_body is not None:
                        for link in released_links:
                            p.setCollisionFilterPair(
                                env.robot_id, released_body,
                                int(link), -1,
                                (1 if int(link) in getattr(
                                    self, "ball_tip_collision_indices", set())
                                 else 0),
                                physicsClientId=env.client)
                    self.grasp_constraint_collision_links = []
                    self.grasp_constraint = None
                    self.grasped_object = None
                    self.grasp_constraint_parent_link = None
                    self.grasp_constraint_parent_name = None
                    self.grasp_constraint_anchor_world = None
                    self.grasp_hold_targets = {}
                    self.grasp_open_steps = 0
                    self.grasp_release_count += 1
                    print("[camera] grasp released: sustained open hand detected",
                          flush=True)
            else:
                self.grasp_open_steps = 0
            return
        if (not task_name.startswith("ball")
                and task_name not in CUBE_GRASP_TASKS
                and strength < getattr(
                    self, "grasp_pinch_threshold", 0.35)
                and not getattr(self, "contact_grip_active", False)):
            self.grasp_candidate_steps = 0
            self.grasp_candidate_key = None
            self.grasp_candidate_anchor_link = None
            self.grasp_candidate_anchor_world = None
            self.grasp_candidate_anchor_local = None
            self.grasp_candidate_anchor_object_local = None
            return
        candidates = []
        for key, body in env.task.objects.items():
            if key == TABLE_KEY or key in self.grasp_assist_excluded:
                continue
            try:
                if float(p.getDynamicsInfo(
                        body, -1, physicsClientId=env.client)[0]) <= 0.0:
                    continue
                contacts = p.getContactPoints(
                    bodyA=env.robot_id, bodyB=body,
                    physicsClientId=env.client)
            except p.error:
                continue
            if len(contacts) < getattr(self, "grasp_min_contacts", 2):
                continue
            parent_link = self.grasp_link
            anchor_world = None
            anchor_local = None
            object_anchor_local = None
            contact_links = []
            link_names = []
            support_names = []
            if not getattr(self, "manual_grasp", False):
                anchor_priority = (
                    cup_grasp_anchor_priority if key == "cup"
                    else ball_grasp_anchor_priority)
                anchor_depth = anchor_depth_limit_m(key)
                for contact in contacts:
                    link = int(contact[3])
                    if link < 0:
                        continue
                    raw = p.getJointInfo(
                        env.robot_id, link,
                        physicsClientId=env.client)[12]
                    name = (raw.decode("utf-8", errors="ignore")
                            if isinstance(raw, bytes) else str(raw))
                    expected_side = getattr(self, "side", None)
                    if (expected_side is not None
                            and contact_link_side(name) != expected_side):
                        continue
                    contact_ready = (
                        "thumb" in name.lower()
                        or "index" in name.lower()
                        or "middle" in name.lower())
                    if contact_ready or key in CONTACT_WELD_OBJECTS:
                        link_names.append(name)
                    priority = (
                        anchor_priority(name)
                        if key in CONTACT_WELD_OBJECTS
                        else grasp_contact_link_priority(name))
                    minimum_priority = (
                        2 if key in CONTACT_WELD_OBJECTS
                        else grasp_min_link_priority(
                            str(getattr(env, "task_name", "")), key))
                    if priority < minimum_priority:
                        continue
                    penetration = contact_penetration_m(contact)
                    if penetration <= GRASP_SUPPORT_DEPTH_M:
                        # 「这根手指确实压在物体上」的证据：深度放宽到 8 mm。
                        # 夹紧时接触常压进几毫米，用 1 mm 的锚点闸门当证据会让
                        # 「明明夹住了却不焊」（2026-12-06 现场）。
                        support_names.append(name)
                    if penetration <= anchor_depth:
                        contact_links.append((
                            max(0.0, float(contact[9])), link, name,
                            np.asarray(contact[5], dtype=np.float64)))
                # cube 的「两根手指都搭上了」用 support（放宽深度）判定：单指搭在
                # 顶部时 thumb+index 判据不成立，物体不会被吸在一根指尖上。
                # ball / cup 维持原来的名字口径，不改那两类任务的触发。
                ready_names = (
                    support_names
                    if key == "cube" and CUBE_REQUIRE_BOTH_FINGERS
                    else link_names)
                contacts_ready = ((
                    two_finger_grasp_contact_ready(ready_names)
                    if key == "cube"
                    else cup_grasp_contact_ready(ready_names)
                    if key == "cup"
                    else ball_grasp_assist_contact_ready(ready_names))
                    if key in CONTACT_WELD_OBJECTS
                    else len(contact_links) >= self.grasp_min_contacts)
                if not contacts_ready:
                    continue
                if not contact_links:
                    continue
                priority = (
                    (lambda name: anchor_priority(name))
                    if key in CONTACT_WELD_OBJECTS
                    else grasp_contact_link_priority)
                best_priority = max(priority(item[2])
                                    for item in contact_links)
                previous_link = getattr(
                    self, "grasp_candidate_anchor_link", None)
                stable_contacts = [
                    item for item in contact_links
                    if (key == getattr(self, "grasp_candidate_key", None)
                        and int(item[1]) == previous_link
                        and priority(item[2]) == best_priority)]
                anchor_contact = max(
                    stable_contacts or contact_links,
                    key=lambda item: (priority(item[2]), item[0]))
                parent_link = anchor_contact[1]
                anchor_world = anchor_contact[3]
            parent_state = p.getLinkState(
                env.robot_id, parent_link, computeForwardKinematics=True,
                physicsClientId=env.client)
            object_position, object_orientation = (
                p.getBasePositionAndOrientation(
                    body, physicsClientId=env.client))
            position = np.asarray(object_position, dtype=np.float64)
            state = p.getLinkState(
                env.robot_id, self.grasp_link, computeForwardKinematics=True,
                physicsClientId=env.client)
            distance = float(np.linalg.norm(
                np.asarray(state[4], dtype=np.float64) - position))
            if not getattr(self, "manual_grasp", False):
                # A fingertip pinch legitimately leaves the object far from
                # the hand-base origin.  Measure from the actual contact link.
                distance = float(np.linalg.norm(
                    np.asarray(parent_state[4], dtype=np.float64) - position))
                inverse_parent_pos, inverse_parent_orn = p.invertTransform(
                    parent_state[4], parent_state[5],
                    physicsClientId=env.client)
                anchor_local, _ = p.multiplyTransforms(
                    inverse_parent_pos, inverse_parent_orn,
                    anchor_world.tolist(), [0, 0, 0, 1],
                    physicsClientId=env.client)
                inverse_object_pos, inverse_object_orn = p.invertTransform(
                    object_position, object_orientation,
                    physicsClientId=env.client)
                object_anchor_local, _ = p.multiplyTransforms(
                    inverse_object_pos, inverse_object_orn,
                    anchor_world.tolist(), [0, 0, 0, 1],
                    physicsClientId=env.client)
            if distance > self.grasp_max_attach_gap_m:
                self.grasp_rejected_distance += 1
                continue
            candidates.append((
                distance, key, body, state, parent_link, parent_state,
                anchor_world, anchor_local, object_anchor_local))
        if not candidates:
            if self.grasp_candidate_steps > 0:
                self.grasp_candidate_steps -= 1
                if self.grasp_candidate_steps == 0:
                    self.grasp_candidate_key = None
                    self.grasp_candidate_anchor_link = None
                    self.grasp_candidate_anchor_world = None
                    self.grasp_candidate_anchor_local = None
                    self.grasp_candidate_anchor_object_local = None
            return
        (_distance, key, body, hand_state, parent_link,
         parent_state, anchor_world, anchor_local,
         object_anchor_local) = min(
             candidates, key=lambda item: item[0])
        anchor_changed = False
        if not getattr(self, "manual_grasp", False):
            previous_anchor = getattr(
                self, "grasp_candidate_anchor_local", None)
            previous_object_anchor = getattr(
                self, "grasp_candidate_anchor_object_local", None)
            if previous_anchor is not None:
                anchor_changed = bool(
                    int(parent_link) != int(getattr(
                        self, "grasp_candidate_anchor_link", -1))
                    or float(np.linalg.norm(
                        np.asarray(anchor_local, dtype=np.float64)
                        - np.asarray(previous_anchor, dtype=np.float64)))
                    > BALL_GRASP_ANCHOR_DRIFT_M
                    or (
                        previous_object_anchor is not None
                        and float(np.linalg.norm(
                            np.asarray(
                                object_anchor_local, dtype=np.float64)
                            - np.asarray(
                                previous_object_anchor,
                                dtype=np.float64)))
                    > BALL_GRASP_ANCHOR_DRIFT_M)
                    )
            self.grasp_candidate_anchor_link = int(parent_link)
            self.grasp_candidate_anchor_world = np.asarray(
                anchor_world, dtype=np.float64).copy()
            self.grasp_candidate_anchor_local = np.asarray(
                anchor_local, dtype=np.float64).copy()
            self.grasp_candidate_anchor_object_local = np.asarray(
                object_anchor_local, dtype=np.float64).copy()
        if key == self.grasp_candidate_key and not anchor_changed:
            self.grasp_candidate_steps += 1
        else:
            self.grasp_candidate_key = key
            self.grasp_candidate_steps = 1
        confirm_steps = self.grasp_attach_confirm_steps
        if not getattr(self, "manual_grasp", False):
            # Reject one-frame impacts, then latch the three-finger pinch at
            # one physical contact point without waiting for a full camera
            # frame (the contact solver can expel the ball before that).
            confirm_steps = fast_grasp_confirm_steps(
                str(getattr(env, "task_name", "")), key, confirm_steps)
        if self.grasp_candidate_steps < confirm_steps:
            return
        obj_pos, obj_orn = p.getBasePositionAndOrientation(
            body, physicsClientId=env.client)
        inverse_pos, inverse_orn = p.invertTransform(
            parent_state[4], parent_state[5], physicsClientId=env.client)
        inverse_obj_pos, inverse_obj_orn = p.invertTransform(
            obj_pos, obj_orn, physicsClientId=env.client)
        if anchor_world is None:
            parent_frame_pos, _ = p.multiplyTransforms(
                inverse_pos, inverse_orn, obj_pos, obj_orn,
                physicsClientId=env.client)
            child_frame_pos, child_frame_orn = p.multiplyTransforms(
                inverse_obj_pos, inverse_obj_orn, parent_state[4],
                parent_state[5], physicsClientId=env.client)
        else:
            parent_frame_pos, _ = p.multiplyTransforms(
                inverse_pos, inverse_orn, anchor_world.tolist(),
                [0, 0, 0, 1], physicsClientId=env.client)
            child_frame_pos, _ = p.multiplyTransforms(
                inverse_obj_pos, inverse_obj_orn, anchor_world.tolist(),
                [0, 0, 0, 1], physicsClientId=env.client)
            _, child_frame_orn = p.multiplyTransforms(
                [0, 0, 0], inverse_obj_orn, [0, 0, 0],
                parent_state[5], physicsClientId=env.client)
        self.grasp_constraint = p.createConstraint(
            env.robot_id, parent_link, body, -1, p.JOINT_FIXED,
            [0, 0, 0], parentFramePosition=list(parent_frame_pos),
            childFramePosition=list(child_frame_pos),
            parentFrameOrientation=[0, 0, 0, 1],
            childFrameOrientation=list(child_frame_orn),
            physicsClientId=env.client)
        self.grasped_object = key
        #: 抓取建立那一刻物体的高度：``process/lift/`` 那张「拿起来了」的图按这个基准比。
        try:
            self._grasp_attach_object_z = float(p.getBasePositionAndOrientation(
                body, physicsClientId=env.client)[0][2])
        except p.error:
            self._grasp_attach_object_z = None
        self._lift_snapshot_taken = False
        self.grasp_constraint_parent_link = int(parent_link)
        self.grasp_constraint_anchor_world = (
            None if anchor_world is None else
            np.asarray(anchor_world, dtype=np.float64).copy())
        if (key in CONTACT_WELD_OBJECTS
                and not getattr(self, "manual_grasp", False)):
            if key == "ball":
                primary_targets = {
                    name: float(value)
                    for name, value in getattr(
                        self, "ball_enclosure_targets", {}).items()
                    if any(finger in name.lower()
                           for finger in ("thumb", "index", "middle"))}
                for state in getattr(
                        self, "_ball_finger_servo", {}).values():
                    for name in state.get("targets", {}):
                        if name in primary_targets:
                            state["targets"][name] = primary_targets[name]
                self._ball_capture_until_frame = -1
                self._ball_capture_exit_reason = "finger contact proxy attached"
                self._ball_capture_hand_frame = None
                self._ball_capture_target_position = None
            elif key == "cube":
                self.grasp_hold_targets = {}
                for name in getattr(self, "hand_names", ()):
                    if not cube_two_finger_tip_link(name, env.robot_type):
                        continue
                    slot = self.names.get(name)
                    if (slot is None
                            or slot >= len(env.action_joint_indices)):
                        continue
                    joint = int(env.action_joint_indices[slot])
                    self.grasp_hold_targets[name] = float(p.getJointState(
                        env.robot_id, joint,
                        physicsClientId=env.client)[0])
            else:
                # A welded cup turns with the wrist as one rigid hand+cup
                # assembly.  Freeze the complete measured hand shape so Dex
                # cannot keep closing fingers into the already-attached cup.
                self.grasp_hold_targets = {}
                for name in getattr(self, "hand_names", ()):
                    slot = self.names.get(name)
                    if (slot is None
                            or slot >= len(env.action_joint_indices)):
                        continue
                    joint = int(env.action_joint_indices[slot])
                    self.grasp_hold_targets[name] = float(p.getJointState(
                        env.robot_id, joint,
                        physicsClientId=env.client)[0])
            links = {
                int(index)
                for name, index in getattr(
                    getattr(env, "robot_loader", None),
                    "all_joints", {}).items()
                if name in set(getattr(self, "hand_names", ()))}
            if self.grasp_link is not None:
                links.add(int(self.grasp_link))
            for link in links:
                p.setCollisionFilterPair(
                    env.robot_id, body, int(link), -1, 0,
                    physicsClientId=env.client)
            self.grasp_constraint_collision_links = sorted(links)
            if (key == "ball"
                    and getattr(self, "_ball_grasp_lift_z", None) is None):
                self._ball_grasp_lift_z = float(obj_pos[2])
        if parent_link == self.grasp_link:
            self.grasp_constraint_parent_name = getattr(
                self, "grasp_link_name", None)
        else:
            raw_parent = p.getJointInfo(
                env.robot_id, parent_link,
                physicsClientId=env.client)[12]
            self.grasp_constraint_parent_name = (
                raw_parent.decode("utf-8", errors="ignore")
                if isinstance(raw_parent, bytes) else str(raw_parent))
        self.grasp_attach_count += 1
        self.grasp_candidate_steps = 0
        self.grasp_candidate_key = None
        self.grasp_candidate_anchor_link = None
        self.grasp_candidate_anchor_world = None
        self.grasp_candidate_anchor_local = None
        self.grasp_candidate_anchor_object_local = None
        self.grasp_open_steps = 0
        print("[camera] grasp attached: %s -> %s (hand gap %.0f mm)"
              % (key, self.grasp_constraint_parent_name,
                 _distance * 1000.0), flush=True)
        self._capture_event_snapshot(env, "grasp", obj_pos)

    def _update_contact_feedback(self, env) -> None:
        """Expose real hand-object contacts in both the preview and the terminal."""
        if not getattr(self, "tracking_started", False) or not p.isConnected(env.client):
            return
        best = None
        for key, body in env.task.objects.items():
            if key == TABLE_KEY:
                continue
            try:
                contacts = p.getContactPoints(
                    bodyA=env.robot_id, bodyB=body,
                    physicsClientId=env.client)
            except p.error:
                continue
            if not contacts:
                continue
            force = sum(float(contact[9]) for contact in contacts)
            score = (len(contacts), force)
            if best is None or score > best[0]:
                best = (score, key, len(contacts), force)
        state = "attached" if self.grasp_constraint is not None else (
            "contact" if best is not None else "none")
        if best is None and self.grasped_object is not None:
            key, count, force = self.grasped_object, 0, 0.0
        elif best is None:
            key, count, force = None, 0, 0.0
        else:
            _score, key, count, force = best
        feedback = {
            "state": state,
            "object": key,
            "contacts": int(count),
            "normal_force_n": round(float(force), 2),
        }
        self.grasp_feedback = feedback
        transition = (state, key)
        if transition != self._last_grasp_feedback_state:
            self._last_grasp_feedback_state = transition
            print("[camera] grasp feedback: %s object=%s contacts=%d force=%.1f N"
                  % (state, key, int(count), float(force)), flush=True)

    def _capture_event_snapshot(self, env, event: str, target) -> None:
        """Save an offscreen process image at a grasp/release transition."""
        event_snapshot_dir = getattr(self, "event_snapshot_dir", None)
        if event_snapshot_dir is None:
            return
        snapshots = getattr(self, "event_snapshots", None)
        if snapshots is None:
            self.event_snapshots = snapshots = []
        task_name = str(getattr(env, "task_name", "task"))
        robot = str(getattr(env, "robot_type", "robot"))
        index = len(snapshots) + 1
        path = event_snapshot_dir / event / (
            f"{task_name}_{robot}_{self.side}_{event}_{index:02d}"
            f"_f{int(self.frames):04d}.png")
        try:
            saved = snapshot(
                env, path, target=target, yaw=55.0, pitch=-22.0,
                distance=1.2, width=640, height=480)
        except Exception as error:  # noqa: BLE001 - evidence must not stop task
            snapshots.append({
                "event": event, "frame": int(self.frames),
                "error": f"{type(error).__name__}: {error}"})
            return
        snapshots.append({
            "event": event, "frame": int(self.frames),
            "path": str(path) if saved else None,
            "saved": bool(saved)})

    def __call__(self, step: int):
        """``run_trial`` 每步调一次；每 ``substeps`` 步读一帧摄像头。"""
        self.steps = int(step) + 1
        if (int(step) % self.substeps) == 0:
            self._read_frame()
        return self.action

    def _update_deferred_release_collisions(self, env) -> None:
        """Restore hand-ball collisions after the opening fingers clear."""
        if self._deferred_collision_body is None:
            return
        if self._deferred_collision_steps > 0:
            self._deferred_collision_steps -= 1
            return
        for link in self._deferred_collision_links:
            p.setCollisionFilterPair(
                env.robot_id, self._deferred_collision_body,
                int(link), -1,
                (1 if int(link) in getattr(
                    self, "ball_tip_collision_indices", set())
                 else 0),
                physicsClientId=env.client)
        self._deferred_collision_body = None
        self._deferred_collision_links = []

    def post_step(self, env) -> None:
        """Damp only high-speed table contacts; never constrain a grasped cup."""
        self._update_deferred_release_collisions(env)
        if not self.tracking_started:
            return
        key = self.delayed_physics_object
        if key and key in self.frozen_objects:
            body = env.task.objects.get(key)
            if body is None:
                return
            strength = float((self.last_pinch or {}).get("strength") or 0.0)
            contacts = p.getContactPoints(
                bodyA=env.robot_id, bodyB=body,
                physicsClientId=env.client)
            if strength >= 0.35 and len(contacts) >= 2:
                self._unfreeze_task_objects(env, only=(key,))
                print("[camera] %s released to physics after confirmed hand contact"
                      % key, flush=True)
            return
        if str(getattr(env, "task_name", "")) != "uprearcup":
            return
        cup = env.task.objects.get("cup")
        if cup is None:
            return
        if (self.grasp_constraint is None and clamp_horizontal_velocity(
                env.client, cup, max_linear_m_s=0.30,
                max_angular_rad_s=1.5)):
            self.cup_velocity_clamp_count += 1

    def success_allowed(self, env):
        """Reject Task 09 success unless a real finger/palm proxy is active."""
        task_name = str(getattr(env, "task_name", ""))
        if task_name == "pickplacecube":
            # 2026-12-06 现场：「放下去」才算成功 —— 手里还焊着方块（举在盘上方）
            # 不算。静置高度/速度由任务自己的 ``check_success`` 判。
            if self.grasp_constraint is not None:
                return False, "pickplacecube success requires the cube to be released"
            return True, ""
        if task_name != "pottomato":
            return True, ""
        if not self.tracking_started:
            return False, "camera hand is not tracking"
        if self.grasp_constraint is None:
            return False, "pottomato success requires an active grasp proxy"
        if self.grasped_object != "tomato":
            return False, "pottomato grasp proxy is not attached to tomato"
        parent_name = getattr(self, "grasp_constraint_parent_name", None)
        if not grasp_anchor_link_valid(parent_name, task_name):
            return False, "tomato grasp parent is not a finger or palm"
        anchor = getattr(self, "grasp_constraint_anchor_world", None)
        if anchor is None:
            return False, "tomato grasp has no real contact anchor"
        if not np.isfinite(np.asarray(anchor, dtype=np.float64)).all():
            return False, "tomato grasp contact anchor is invalid"
        return True, ""

    def meta(self) -> dict:
        return {"camera": {"side": self.side, "substeps": self.substeps,
                           "input_npz": self.input_npz,
                           "telemetry_path": (
                               None if self.telemetry_path is None
                               else str(self.telemetry_path)),
                           "arm_map": self.arm_map,
                           "calibration_frames": self.bridge.calibration_frames,
                           "calibrate_mode": self.arm_calibrate_mode,
                           "hand_enabled": self.hand_enabled,
                           "hand_backend": self.hand_backend_name,
                           "hand_backend_note": self.hand_backend_note,
                           "hand_limit_mode": self.hand_limit_mode,
                           "camera_resolution": list(self.camera_resolution),
                           "camera_backend": self.camera_backend,
                           "pinch_correction": self.pinch_correction_enabled,
                           "mouse_setup": self.mouse_setup,
                           "hand_joints": self.hand_names,
                           "table_clearance_m": self.table_clearance_m,
                           "table_guard": self.table_guard_enabled,
                           "grasp_assist": self.grasp_assist_enabled,
                           "manual_grasp": self.manual_grasp,
                            "grasp_constraint_mode": getattr(
                                self, "grasp_constraint_mode", "off"),
                            "grasp_constraint_proxy": bool(
                                self.grasp_assist_enabled),
                            "ball_tip_collision_links": len(getattr(
                                self, "ball_tip_collision_indices", set())),
                           "sphere_cage_gap_m": self.sphere_cage_gap_m,
                           "grasp_min_contacts": self.grasp_min_contacts,
                           "grasp_pinch_threshold": self.grasp_pinch_threshold,
                           "grasp_assist_excluded": sorted(
                               self.grasp_assist_excluded),
                           "arm_force": self.arm_force,
                           "hand_force": self.hand_force,
                           "hand_smoothing": self.hand_smoothing,
                           "ik_mode": self.ik_mode,
                           "ik_solver": self.ik_solver,
                           "wrist_pose": self.wrist_pose,
                           "target_speed_m_s": self.target_speed_m_s,
                           "startup_hold_frames": self.startup_hold_frames,
                           "startup_motion_m": self.startup_motion_m,
                           "startup_confirm_frames": self.startup_confirm_frames,
                           "target_deadband_m": self.target_deadband_m,
                           "freeze_objects": self.freeze_objects,
                           "unmapped_joints": list(self.unmapped)}}

    def report(self) -> dict:
        """trial 结束时落盘的摄像头侧证据（判据之外，用来解释失败）。"""
        connected = bool(p.isConnected(self.env.client))
        actual_hand = {}
        for name in self.hand_names:
            index = self.names.get(name)
            if index is None:
                continue
            try:
                actual_hand[name] = round(float(p.getJointState(
                    self.env.robot_id, self.env.action_joint_indices[index],
                    physicsClientId=self.env.client)[0]), 5)
            except Exception:
                break
        try:
            arm_posture = (self.adapter.posture_summary(self.side)
                           if connected else None)
        except p.error:
            arm_posture = None
        return {"frames": self.frames, "steps": self.steps,
                "camera_view_path": (
                    None if self.camera_view_path is None
                    else str(self.camera_view_path)),
                "camera_view_saves": self._camera_view_save_count,
                "event_snapshots": list(self.event_snapshots),
                "hand_frames": dict(self.hand_frames),
                "hand_valid_frames": self.hand_valid_frames,
                "hand_invalid_frames": self.hand_invalid_frames,
                "hand_clipped_joints": self.hand_clipped,
                "pinch_contact_correction": {
                    "enabled": getattr(
                        self, "pinch_correction_enabled", False),
                    "poses_ready": sorted(getattr(
                        self, "pinch_contact_poses", {})),
                    "frames": getattr(self, "pinch_correction_frames", 0),
                    "last_alpha": round(
                        float(getattr(
                            self, "pinch_correction_alpha", 0.0)), 3),
                    "max_raw_finger_closure": round(
                        float(getattr(
                            self, "max_dex_raw_closure", 0.0)), 3),
                    "max_corrected_finger_closure": round(
                        float(getattr(
                            self, "max_dex_corrected_closure", 0.0)), 3),
                    "open_guard_alpha": round(
                        float(getattr(self, "open_guard_alpha", 0.0)), 3),
                },
                "mouse_setup": self.mouse_setup,
                "mouse_picking_closed": self.mouse_picking_closed,
                "hand_calibration_status": dict(self.hand_calibration_status),
                "last_hand": self.last_hand,
                "last_valid_hand": self.last_valid_hand,
                "pinch_finger_frames": dict(self.pinch_finger_frames),
                "last_pinch": self.last_pinch,
                "last_raw_pinch": self.last_raw_pinch,
                "max_pinch_strength": round(self.max_pinch_strength, 3),
                "max_fist_strength": round(self.max_fist_strength, 3),
                "actual_hand_joints": actual_hand,
                "table_guard_count": self.table_guard_count,
                "table_guard_enabled": self.table_guard_enabled,
                "grasp_assist": self.grasp_assist_enabled,
                "grasp_constraint_mode": getattr(
                    self, "grasp_constraint_mode", "off"),
                "grasp_constraint_proxy": bool(self.grasp_assist_enabled),
                "ball_tip_collision_links": len(getattr(
                    self, "ball_tip_collision_indices", set())),
                "grasp_constraint_parent_link": (
                    getattr(self, "grasp_constraint_parent_link", None)),
                "grasp_constraint_parent_name": (
                    getattr(self, "grasp_constraint_parent_name", None)),
                "grasp_constraint_anchor_world": (
                    None if getattr(
                        self, "grasp_constraint_anchor_world", None) is None
                    else [round(float(value), 5) for value in
                          self.grasp_constraint_anchor_world]),
                "grasp_constraint_anchor_valid": bool(
                    self.grasp_constraint is not None
                    and grasp_anchor_link_valid(
                        getattr(self, "grasp_constraint_parent_name", None),
                        str(getattr(
                            getattr(self, "env", None), "task_name", "")))
                    and getattr(
                        self, "grasp_constraint_anchor_world", None)
                    is not None),
                "grasp_assist_excluded": sorted(self.grasp_assist_excluded),
                "grasp_attach_count": self.grasp_attach_count,
                "grasp_release_count": self.grasp_release_count,
                "grasp_attach_confirm_steps": self.grasp_attach_confirm_steps,
                "grasp_release_confirm_steps": self.grasp_release_confirm_steps,
                "grasp_weld_confirm_steps": (
                    BALL_GRASP_WELD_CONFIRM_STEPS),
                "grasp_candidate_steps": int(getattr(
                    self, "grasp_candidate_steps", 0)),
                "grasp_candidate_parent_link": getattr(
                    self, "grasp_candidate_anchor_link", None),
                "grasp_candidate_anchor_world": (
                    None if getattr(
                        self, "grasp_candidate_anchor_world", None) is None
                    else [round(float(value), 6) for value in
                          self.grasp_candidate_anchor_world]),
                "grasp_candidate_anchor_local": (
                    None if getattr(
                        self, "grasp_candidate_anchor_local", None) is None
                    else [round(float(value), 6) for value in
                          self.grasp_candidate_anchor_local]),
                "grasp_candidate_anchor_object_local": (
                    None if getattr(
                        self, "grasp_candidate_anchor_object_local", None)
                    is None else [round(float(value), 6) for value in
                                  self.grasp_candidate_anchor_object_local]),
                "grasp_max_attach_gap_m": self.grasp_max_attach_gap_m,
                "grasp_rejected_distance": self.grasp_rejected_distance,
                "grasp_feedback": dict(self.grasp_feedback),
                "camera_resolution": list(self.camera_resolution),
                "camera_backend": str(getattr(
                    self, "camera_backend", "default")),
                "ball_capture": {
                    "started_frame": int(getattr(
                        self, "_ball_capture_started_frame", -1)),
                    "trigger_reason": getattr(
                        self, "_ball_capture_trigger_reason", None),
                    "trigger_contacts": getattr(
                        self, "_ball_capture_trigger_contacts", None),
                    "target_position": (
                        None if getattr(
                            self, "_ball_capture_target_position", None) is None
                        else [round(float(value), 6) for value in
                              self._ball_capture_target_position]),
                    "hand_frame_locked": bool(getattr(
                        self, "_ball_capture_hand_frame", None) is not None),
                    "exit_reason": getattr(
                        self, "_ball_capture_exit_reason", None),
                    "thumb_gate_open": bool(getattr(
                        self, "_ball_thumb_gate_open", False)),
                },
                "contact_grip_active": self.contact_grip_active,
                "contact_grip_object": self.contact_grip_object,
                "contact_grip_count": self.contact_grip_count,
                "contact_grip_targets": dict(self.contact_grip_targets),
                "contact_grip_links": list(
                    getattr(self, "contact_grip_links", [])),
                "cup_velocity_clamp_count": self.cup_velocity_clamp_count,
                "grasped_object": self.grasped_object,
                "last_table_guard": self.last_table_guard,
                "arm_force": self.arm_force,
                "hand_force": self.hand_force,
                "ik_mode": self.ik_mode,
                "ik_solver": self.ik_solver,
                "wrist_pose": self.wrist_pose,
                "target_speed_m_s": self.target_speed_m_s,
                "startup_hold_frames": self.startup_hold_frames,
                "startup_motion_m": self.startup_motion_m,
                "startup_confirm_frames": self.startup_confirm_frames,
                "target_deadband_m": self.target_deadband_m,
                "tracking_frames": self.tracking_frames,
                "tracking_started": self.tracking_started,
                "startup_motion_frames": self.startup_motion_frames,
                "startup_target_motion_max_mm": round(
                    self.startup_target_motion_max_m * 1000.0, 2),
                "startup_arm_drift_max_mm": round(
                    self.startup_arm_drift_max_m * 1000.0, 2),
                "startup_arm_drift_samples": self.startup_arm_drift_samples,
                "startup_target_position": (
                    None if self.startup_target_position is None else
                    [round(float(value), 4)
                     for value in self.startup_target_position]),
                "freeze_objects": self.freeze_objects,
                "frozen_objects_remaining": sorted(self.frozen_objects),
                "cup_waits_for_contact": (
                    self.delayed_physics_object is not None),
                "delayed_physics_object": self.delayed_physics_object,
                "target_slew_limited_frames": self.target_slew_limited,
                "solution_rejected_frames": self.solution_rejected_frames,
                "arm_solve_order": "position_then_orientation",
                "last_arm_target_world": (None if self.last_arm_target_world is None else
                                          [round(float(v), 4)
                                           for v in self.last_arm_target_world]),
                "last_arm_world": (None if self.last_arm_world is None else
                                   [round(float(v), 4) for v in self.last_arm_world]),
                "last_arm_error_mm": self.last_arm_error_mm,
                "hand_frame_source": self.last_info.get("hand_frame_source"),
                "hand_frame_error_deg": self.last_info.get("hand_frame_error_deg"),
                "shoulder_shift_mm": self.last_info.get("shoulder_shift_mm"),
                "solution_residual_mm": self.last_info.get(
                    "solution_residual_mm"),
                "solution_cost": dict(self.adapter.last_solution_cost.get(
                    self.side) or {}),
                "arm_posture": arm_posture,
                "held_frames": self.bad_sides,
                "left_ratio": round(self.hand_frames["left"] / max(self.frames, 1), 3),
                "right_ratio": round(self.hand_frames["right"] / max(self.frames, 1), 3),
                "bridge_counts": {key: (dict(value) if isinstance(value, dict) else value)
                                  for key, value in self.bridge.counts.items()},
                "last_target": self.last_target, "last_info": self.last_info}

    def close(self) -> None:
        try:
            if self.grasp_constraint is not None:
                p.removeConstraint(self.grasp_constraint,
                                   physicsClientId=self.env.client)
                for link in self.grasp_constraint_collision_links:
                    p.setCollisionFilterPair(
                        self.env.robot_id,
                        self.env.task.objects[self.grasped_object],
                        int(link), -1,
                        (1 if int(link) in getattr(
                            self, "ball_tip_collision_indices", set())
                         else 0),
                        physicsClientId=self.env.client)
                self.grasp_constraint_collision_links = []
                self.grasp_constraint = None
            if self._deferred_collision_body is not None:
                self._deferred_collision_steps = 0
                self._update_deferred_release_collisions(self.env)
            self._unfreeze_task_objects(self.env)
            if self.preview:
                import cv2

                cv2.destroyAllWindows()
                cv2.waitKey(1)
            if self.owns_source:
                self.source.release(close_landmarker=False)
            if self._telemetry_file is not None:
                self._telemetry_file.close()
                self._telemetry_file = None
        except Exception:  # noqa: BLE001 - 关摄像头失败不该盖住 trial 结果
            pass


class DualCameraPolicy:
    """Run the verified single-side camera policy independently on both arms.

    Both sides consume the same camera/pose observation and each keeps the
    exact ``RealtimeArmBridge``, wrist-orientation, IK, smoothing and command
    limits used by the already validated right-side task policy. Only the final
    joint targets are merged.
    """

    def __init__(self, env, **options):
        options = dict(options)
        options.pop("side", None)
        self.env = env
        right_options = dict(options)
        self.right = CameraPolicy(env, side="right", **right_options)
        left_options = dict(options)
        left_options.update(
            source=self.right.source,
            preview=False,
            camera_view_path=None,
            freeze_objects=False,
            mouse_setup=False,
        )
        self.left = CameraPolicy(env, side="left", **left_options)
        self.source = self.right.source
        self.substeps = max(1, min(self.left.substeps, self.right.substeps))
        self.steps = 0
        self.frames = 0
        self.stopped = False
        self.action = joint_positions(env)
        self.names = dict(self.right.names)
        self.last_hand = {}
        self.last_info = {}
        self.last_target = None
        self.mouse_setup = self.right.mouse_setup
        self.mouse_picking_closed = False
        self._startup_object_collision_gate = None
        self._pot_handle_success_gate = None
        if str(getattr(env, "task_name", "")) == "potbimanual":
            keys = tuple(
                key for key in ("pot", "handle_l", "handle_r")
                if key in env.task.objects)
            pairs = self._set_startup_object_collisions(
                env, keys, enabled=False)
            self._startup_object_collision_gate = {
                "active": True,
                "objects": list(keys),
                "pairs": pairs,
            }
            self._pot_handle_success_gate = {
                "required_recent_steps": 24,
                "left_last_contact_step": -10_000,
                "right_last_contact_step": -10_000,
                "left_contact_steps": 0,
                "right_contact_steps": 0,
                "left_links": set(),
                "right_links": set(),
                "handles": {
                    "left": env.task.objects.get("handle_l"),
                    "right": env.task.objects.get("handle_r"),
                },
            }
            for side, policy in (("left", self.left), ("right", self.right)):
                links = {
                    int(env.robot_loader.all_joints[name])
                    for name in policy.hand_names
                    if name in env.robot_loader.all_joints}
                self._pot_handle_success_gate[f"{side}_links"] = links
        self._pot_arm_clamp = {
            "pending_steps": 0,
            "active": False,
            "constraint": None,
            "object": None,
            "parent_link": None,
            "parent_name": None,
            "anchor_world": None,
            "left_contact": None,
            "right_contact": None,
            "release_steps": 0,
        } if str(getattr(env, "task_name", "")) == "potbimanual" else None

    @property
    def tracking_started(self):
        return bool(self.left.tracking_started and self.right.tracking_started)

    @property
    def calibrated(self):
        return bool(self.left.calibrated and self.right.calibrated)

    def _merged_action(self) -> np.ndarray:
        merged = np.asarray(self.action, dtype=np.float64).copy()
        for policy in (self.left, self.right):
            names = set(policy.arm_names) | set(policy.hand_names)
            for name in names:
                slot = policy.names.get(name)
                if slot is not None and slot < merged.size:
                    merged[slot] = float(policy.action[slot])
        return merged

    @staticmethod
    def _set_startup_object_collisions(env, keys, enabled):
        pairs = []
        links = [-1] + list(range(p.getNumJoints(
            env.robot_id, physicsClientId=env.client)))
        for key in keys:
            body = env.task.objects.get(key)
            if body is None:
                continue
            for link in links:
                try:
                    p.setCollisionFilterPair(
                        env.robot_id, body, int(link), -1,
                        int(bool(enabled)), physicsClientId=env.client)
                    pairs.append((int(link), int(body)))
                except p.error:
                    continue
        return pairs

    def _release_startup_object_collisions(self, env) -> None:
        gate = self._startup_object_collision_gate
        if not gate or not gate.get("active"):
            return
        if not (self.left.tracking_started and self.right.tracking_started):
            return
        for key in gate["objects"]:
            body = env.task.objects.get(key)
            if body is None:
                continue
            try:
                points = p.getClosestPoints(
                    env.robot_id, body, distance=0.005,
                    physicsClientId=env.client)
            except p.error:
                points = []
            if points:
                return
        self._set_startup_object_collisions(
            env, gate["objects"], enabled=True)
        gate.update({"active": False, "released_frame": int(self.frames)})

    def _update_pot_handle_contacts(self, env) -> None:
        gate = self._pot_handle_success_gate
        if gate is None:
            return
        for side in ("left", "right"):
            body = gate["handles"][side]
            if body is None:
                continue
            try:
                contacts = p.getContactPoints(
                    bodyA=env.robot_id, bodyB=body,
                    physicsClientId=env.client)
            except p.error:
                contacts = []
            links = gate[f"{side}_links"]
            if any(int(contact[3]) in links for contact in contacts):
                gate[f"{side}_last_contact_step"] = int(self.steps)
                gate[f"{side}_contact_steps"] += 1

    @staticmethod
    def _pot_contact_side(link_name: str):
        lowered = str(link_name).lower()
        if lowered.startswith("l_") or lowered.startswith("left_"):
            return "left"
        if lowered.startswith("r_") or lowered.startswith("right_"):
            return "right"
        return None

    @staticmethod
    def _pot_contact_priority(link_name: str) -> int:
        lowered = str(link_name).lower()
        if any(part in lowered for part in (
                "thumb", "index", "middle", "ring", "pinky")):
            return 4
        if "hand" in lowered or "palm" in lowered:
            return 3
        if "wrist" in lowered:
            return 2
        if "elbow" in lowered or "forearm" in lowered:
            return 1
        return 0

    def _pot_arm_contacts(self, env) -> dict:
        out = {"left": None, "right": None}
        for key in ("pot", "handle_l", "handle_r"):
            body = env.task.objects.get(key)
            if body is None:
                continue
            try:
                contacts = p.getContactPoints(
                    bodyA=env.robot_id, bodyB=body,
                    physicsClientId=env.client)
            except p.error:
                continue
            for contact in contacts:
                link = int(contact[3])
                if link < 0:
                    continue
                raw = p.getJointInfo(
                    env.robot_id, link,
                    physicsClientId=env.client)[12]
                name = (raw.decode("utf-8", errors="ignore")
                        if isinstance(raw, bytes) else str(raw))
                side = self._pot_contact_side(name)
                priority = self._pot_contact_priority(name)
                if side is None or priority <= 0:
                    continue
                force = max(0.0, float(contact[9]))
                candidate = {
                    "key": key,
                    "body": int(body),
                    "link": link,
                    "link_name": name,
                    "priority": priority,
                    "force": force,
                    "point": np.asarray(contact[5], dtype=np.float64),
                }
                current = out[side]
                score = (priority, force)
                if current is None or score > (
                        current["priority"], current["force"]):
                    out[side] = candidate
        return out

    def _attach_pot_arm_clamp(self, env, contacts) -> None:
        clamp = self._pot_arm_clamp
        candidate = max(
            (contacts["left"], contacts["right"]),
            key=lambda item: (item["priority"], item["force"]))
        body = candidate["body"]
        parent_link = candidate["link"]
        anchor = candidate["point"]
        object_pos, object_orn = p.getBasePositionAndOrientation(
            body, physicsClientId=env.client)
        parent_state = p.getLinkState(
            env.robot_id, parent_link, computeForwardKinematics=True,
            physicsClientId=env.client)
        inverse_parent_pos, inverse_parent_orn = p.invertTransform(
            parent_state[4], parent_state[5], physicsClientId=env.client)
        inverse_object_pos, inverse_object_orn = p.invertTransform(
            object_pos, object_orn, physicsClientId=env.client)
        parent_frame, _ = p.multiplyTransforms(
            inverse_parent_pos, inverse_parent_orn, anchor.tolist(),
            [0, 0, 0, 1], physicsClientId=env.client)
        child_frame, child_orn = p.multiplyTransforms(
            inverse_object_pos, inverse_object_orn, anchor.tolist(),
            parent_state[5], physicsClientId=env.client)
        constraint = p.createConstraint(
            env.robot_id, parent_link, body, -1, p.JOINT_FIXED,
            [0, 0, 0], parentFramePosition=list(parent_frame),
            childFramePosition=list(child_frame),
            parentFrameOrientation=[0, 0, 0, 1],
            childFrameOrientation=list(child_orn),
            physicsClientId=env.client)
        collision_pairs = self._set_startup_object_collisions(
            env, ("pot", "handle_l", "handle_r"), enabled=False)
        clamp.update({
            "active": True,
            "constraint": int(constraint),
            "object": candidate["key"],
            "parent_link": int(parent_link),
            "parent_name": candidate["link_name"],
            "anchor_world": anchor.tolist(),
            "left_contact": contacts["left"]["link_name"],
            "right_contact": contacts["right"]["link_name"],
            "collision_pairs": collision_pairs,
            "attached_step": int(self.steps),
        })
        self.right._capture_event_snapshot(env, "grasp", anchor.tolist())
        print(
            "[camera:bimanual] pot arm clamp attached: %s -> %s; "
            "left=%s right=%s"
            % (candidate["key"], candidate["link_name"],
               contacts["left"]["link_name"],
               contacts["right"]["link_name"]), flush=True)

    def _update_pot_arm_clamp(self, env) -> None:
        clamp = self._pot_arm_clamp
        if clamp is None or not self.tracking_started:
            return
        if clamp["active"]:
            return
        contacts = self._pot_arm_contacts(env)
        if contacts["left"] is not None and contacts["right"] is not None:
            clamp["pending_steps"] += 1
        else:
            clamp["pending_steps"] = 0
        if clamp["pending_steps"] >= 6:
            self._attach_pot_arm_clamp(env, contacts)

    def _release_pot_arm_clamp(self, env) -> None:
        clamp = self._pot_arm_clamp
        if clamp is None or not clamp["active"]:
            return
        if clamp.get("constraint") is not None:
            try:
                p.removeConstraint(
                    int(clamp["constraint"]), physicsClientId=env.client)
            except p.error:
                pass
        self._set_startup_object_collisions(
            env, ("pot", "handle_l", "handle_r"), enabled=True)
        clamp.update({"active": False, "constraint": None})

    def success_allowed(self, env):
        gate = self._pot_handle_success_gate
        if gate is None:
            return True, ""
        if not self.tracking_started:
            return False, "both camera arms are not tracking"
        if not self._pot_arm_clamp["active"]:
            return False, "pot success requires a bilateral arm clamp"
        return True, ""

    def __call__(self, step: int):
        self.steps = int(step) + 1
        if (int(step) % self.substeps) == 0:
            window = self.source.next_frame()
            if getattr(self.source, "exhausted", False):
                self.stopped = True
            upper = self.source.arms()
            raw = self.source.last_raw_frame or {}
            self.left._read_frame(window=window, upper=upper, raw=raw)
            self.right._read_frame(window=window, upper=upper, raw=raw)
            self.frames = max(self.left.frames, self.right.frames)
            self.stopped = bool(
                self.stopped or self.left.stopped or self.right.stopped)
            self.last_hand = {
                "left": dict(self.left.last_hand),
                "right": dict(self.right.last_hand),
            }
            self.last_info = {
                "left": dict(self.left.last_info),
                "right": dict(self.right.last_info),
            }
            self.last_target = {
                "left": self.left.last_target,
                "right": self.right.last_target,
            }
            self._release_startup_object_collisions(self.env)
            self.action = self._merged_action()
        return self.action

    def apply_action(self, env) -> None:
        if self.left.tracking_started:
            if contact_grip_update_due(
                    getattr(env, "task_name", ""),
                    getattr(self.left, "steps", 0),
                    BALL_CONTACT_SERVO_DECIMATION):
                self.left._update_contact_grip(env)
        if self.right.tracking_started:
            if contact_grip_update_due(
                    getattr(env, "task_name", ""),
                    getattr(self.right, "steps", 0),
                    BALL_CONTACT_SERVO_DECIMATION):
                self.right._update_contact_grip(env)
        self.action = self._merged_action()
        ball_servo_names = {
            (owner, name)
            for owner in (self.left, self.right)
            for state in getattr(
                owner, "_ball_finger_servo", {}).values()
            for name in state.get("targets", {})}
        for slot, (name, joint) in enumerate(zip(
                env.action_joint_names, env.action_joint_indices)):
            if slot >= len(self.action):
                break
            owner = None
            if name in self.left.arm_names or name in self.left.hand_names:
                owner = self.left
            elif name in self.right.arm_names or name in self.right.hand_names:
                owner = self.right
            if owner is None:
                force = 2000.0
            elif not owner.tracking_started:
                force = (2000.0 if name in owner.arm_names
                         else owner.hand_force)
            elif (owner, name) in ball_servo_names:
                force = ball_finger_motor_force(name, owner.hand_force)
            elif name in owner.arm_names:
                force = owner.arm_force
            else:
                force = owner.hand_force
            p.setJointMotorControl2(
                env.robot_id, int(joint), p.POSITION_CONTROL,
                targetPosition=float(self.action[slot]), force=force,
                physicsClientId=env.client)
        if self.left.tracking_started:
            self.left._update_grasp_assist(env)
        if self.right.tracking_started:
            self.right._update_grasp_assist(env)

    def post_step(self, env) -> None:
        self.left.post_step(env)
        self.right.post_step(env)
        self._update_pot_handle_contacts(env)
        self._update_pot_arm_clamp(env)

    def meta(self) -> dict:
        right = self.right.meta()["camera"]
        left = self.left.meta()["camera"]
        return {"camera": dict(
            right, side="both", sides=("left", "right"),
            left=left, right=right, dual_policy=True,
            startup_object_collision_gate=self._startup_object_collision_gate)}

    def report(self) -> dict:
        right = self.right.report()
        left = self.left.report()
        return dict(
            right, side="both", dual_policy=True,
            sides={"left": left, "right": right},
            startup_object_collision_gate=self._startup_object_collision_gate,
            pot_handle_success_gate={
                key: value for key, value in
                (self._pot_handle_success_gate or {}).items()
                if key not in ("left_links", "right_links")},
            pot_arm_clamp=dict(self._pot_arm_clamp or {}))

    def close(self) -> None:
        self._release_pot_arm_clamp(self.env)
        gate = getattr(self, "_startup_object_collision_gate", None)
        if gate and gate.get("active"):
            self._set_startup_object_collisions(
                self.env, gate["objects"], enabled=True)
            gate["active"] = False
        self.left.close()
        self.right.close()


def build_actions(policy: str, env, path: str = None, steps: int = None,
                  *, prepared_ffg=None, **options):
    """按 policy 造动作流；``None`` = 每步不下发动作（idle）。

    ``camera`` 返回的不是数组而是 ``CameraPolicy``（可调用对象）：它每读一帧摄像头就
    解一次 IK，动作在本步才算得出来，见 ``run_trial`` 对 callable 的支持。
    """
    if policy == "idle":
        return None, {"policy": "idle"}
    if policy == "camera":
        ffg = options.pop("ffg", None)
        if ffg is not None:
            from task_ffg import FFGTaskPolicy

            live = FFGTaskPolicy(env, ffg, arm_force=options["arm_force"],
                                 hand_force=options["hand_force"],
                                 telemetry_path=options.get("telemetry_path"),
                                 prepared=prepared_ffg)
            return live, {"policy": "camera", "source": "ffg_lta", "control_side": "both"}
        # VR 接口：数据采集层换成 Apple Vision Pro，下游（重定向/IK/抓取/判据/报告）不变。
        vr_ip = options.pop("vr_ip", None)
        vr_h5 = options.pop("vr_h5", None)
        if (vr_ip or vr_h5) and "source" not in options:
            from teleoperation.inputs.visionpro_frames import VisionProFrameSource

            side = str(options.get("side") or "right")
            # 手部归一化口径必须和摄像头链路一致（palm-length window 契约），
            # 否则 dex 手模型会拒收（coordinate_alignment 不匹配）。
            from teleoperation.contracts.native_coordinates import PALM_LENGTH_PROFILE

            profile = PALM_LENGTH_PROFILE
            if vr_h5:
                from teleoperation.inputs.visionpro import VisionProReplayInput

                options["source"] = VisionProFrameSource(
                    side=side, hand_input_profile=profile,
                    source=VisionProReplayInput(
                        str(vr_h5), side=("both" if side == "both" else side)))
            else:
                options["source"] = VisionProFrameSource(
                    ip=str(vr_ip), side=side, hand_input_profile=profile)
        live = (DualCameraPolicy(env, **options)
                if options.get("side") == "both"
                else CameraPolicy(env, **options))
        return live, dict({"policy": "camera",
                           "source": ("visionpro" if (vr_ip or vr_h5)
                                      else "mediapipe_pose")},
                          **live.meta())
    if policy == "scripted":
        from task_scripted import ScriptedPolicy
        options.pop("camera_view_path", None)
        live = ScriptedPolicy(env, task_name=env.task_name, **options)
        return live, dict({"policy": "scripted", "source": "waypoint+ik"}, **live.meta())

    from teleoperation.applications.replay.replay_actions import (
        make_dummy_actions, validate_dim)
    if policy == "dummy":
        actions = make_dummy_actions(env.action_dim, n_steps=int(steps or 480))
        validate_dim(actions, env.action_dim, env.robot_type)
        return actions, {"policy": "dummy", "source": "sine-wave"}
    if policy == "replay":
        if not path:
            raise ValueError("--policy replay 需要 --actions <契约H 动作文件>")
        from teleoperation.applications.replay.actions import load_action_file
        actions, meta = load_action_file(path)
        validate_dim(actions, env.action_dim, env.robot_type)
        return actions, dict(meta, policy="replay", file=str(path))
    raise ValueError("unknown policy: %r" % (policy,))


def joint_positions(env) -> np.ndarray:
    """按 action 顺序取机器人关节角（用来证明"动作真的送到关节上了"）。"""
    indices = getattr(env, "action_joint_indices", None) or []
    if not indices:
        return np.zeros(0)
    try:
        return np.array([float(p.getJointState(env.robot_id, int(index),
                                               physicsClientId=env.client)[0])
                         for index in indices])
    except p.error:
        return np.zeros(0)


def run_trial(env, actions, max_steps: int, max_wall_s: float = None,
              success_hold_steps: int = SUCCESS_HOLD_STEPS,
              stop_on_success: bool = True, after_step=None) -> dict:
    """逐步推进并每帧查判据；**自己算仿真时间**（baseline 用 time.time()，空转也要等 300 s）。

    ``actions`` 可以是动作数组，也可以是 ``callable(step) -> action``：摄像头策略的动作
    只能边走边算（``CameraPolicy``），所以这里不要求整段先算出来。
    """
    progress = max(1, int(max_steps) // 10)
    success = False
    completion = None
    step = 0
    wall_hit = False
    dropped_object = None
    success_streak = 0
    success_streak_max = 0
    success_rejected_reason = ""
    sphere_correction_steps = 0
    sphere_correction_total_m = 0.0
    before = joint_positions(env)
    t0 = time.time()
    advances_physics = getattr(actions, "advances_physics", False)
    for step in range(int(max_steps)):
        if callable(actions):
            try:
                action = actions(step)
            except p.error as error:
                if "Not connected" not in str(error):
                    raise
                wall_hit = True
                break
            if getattr(actions, "stopped", False):
                wall_hit = True
                break
        elif actions is not None:
            action = actions[min(step, len(actions) - 1)]
        else:
            action = None
        if action is not None:
            if hasattr(actions, "apply_action"):
                actions.apply_action(env)
            else:
                env.task.apply_action(action, joint_indices=env.action_joint_indices)
        if not advances_physics:
            p.stepSimulation(physicsClientId=env.client)
        dropped_object = task_object_touching_ground(env)
        if dropped_object is not None:
            success = False
            completion = None
            print(f"[FAIL] {dropped_object} hit the ground at {(step + 1) * DT:.3f} s",
                  flush=True)
            break
        if hasattr(actions, "post_step"):
            actions.post_step(env)
        if after_step is not None:
            after_step(step + 1)
        criterion = bool(env.task.check_success())
        criterion_allowed = True
        criterion_gate_reason = ""
        success_gate = getattr(actions, "success_allowed", None)
        if callable(success_gate):
            criterion_allowed, criterion_gate_reason = success_gate(env)
        supported, support_reason = task_objects_supported(env)
        if criterion and supported and criterion_allowed:
            success_streak += 1
            success_streak_max = max(success_streak_max, success_streak)
            if success_streak >= max(1, int(success_hold_steps)):
                success = True
                completion = (step + 1) * DT
                if stop_on_success:
                    break
                if success_streak == max(1, int(success_hold_steps)):
                    print("[DEMO] success reached at %.2f s; continuing until manual close"
                          % completion, flush=True)
        else:
            if criterion and support_reason:
                success_rejected_reason = support_reason
            elif criterion and criterion_gate_reason:
                success_rejected_reason = criterion_gate_reason
            success_streak = 0
        if max_wall_s is not None and (step % 24) == 23 and time.time() - t0 > max_wall_s:
            wall_hit = True
            break
        if env._render and not advances_physics and step % progress == 0:
            time.sleep(DT)
    after = joint_positions(env)
    travel = (float(np.abs(after - before).max())
              if before.size and after.size == before.size else 0.0)
    return {"success": bool(success),
            "completion_time_s": None if completion is None else round(completion, 3),
            "steps": int(step + 1),
            "sim_time_s": round((step + 1) * DT, 3),
            "joint_travel_rad": round(travel, 4),
            "wall_s": round(time.time() - t0, 2),
            "wall_limit_hit": bool(wall_hit),
            "failure_reason": "object_ground_contact" if dropped_object is not None else None,
            "dropped_object": dropped_object,
            "success_hold_steps": max(1, int(success_hold_steps)),
            "success_streak_max_steps": int(success_streak_max),
            "success_rejected_reason": success_rejected_reason or None,
            "sphere_contact_correction_steps": sphere_correction_steps,
            "sphere_contact_correction_total_mm": round(
                sphere_correction_total_m * 1000.0, 3)}


def object_positions(env) -> dict:
    out = {}
    for key, body in env.task.objects.items():
        try:
            out[key] = [round(float(v), 4) for v in body_pose(env.client, body)[0]]
        except p.error:
            continue
    return out


def task_object_touching_ground(env) -> str | None:
    """Return the name of a movable task object in contact with the floor."""
    ground = getattr(env, "ground_id", None)
    if ground is None:
        return None
    touching = {point[2] for point in p.getContactPoints(
        bodyA=ground, physicsClientId=env.client) if point[8] <= 0.0}
    for name, body in env.task.objects.items():
        if body in touching and p.getDynamicsInfo(body, -1, physicsClientId=env.client)[0] > 0:
            return name
    return None


def task_objects_supported(env) -> tuple:
    """Return ``(ok, reason)`` for dynamic objects still on the task bench."""
    table = env.task.objects.get(TABLE_KEY)
    if table is None:
        return True, ""
    try:
        _low, high = aabb(env.client, table)
    except p.error:
        return False, "table is not readable"
    floor = float(high[2]) - SUCCESS_TABLE_MARGIN_M
    for key, body in env.task.objects.items():
        if key == TABLE_KEY:
            continue
        try:
            if float(p.getDynamicsInfo(
                    body, -1, physicsClientId=env.client)[0]) <= 0.0:
                continue
            position = np.asarray(p.getBasePositionAndOrientation(
                body, physicsClientId=env.client)[0], dtype=np.float64)
        except p.error:
            return False, f"{key} is not readable"
        if float(position[2]) < floor:
            return False, f"{key} fell below the tabletop"
    return True, ""


def annotate_task_objects(env) -> list:
    """Draw object names and the cube -> target direction in the GUI."""
    if not getattr(env, "_render", False):
        return []
    ids = []
    for key, body in sorted(env.task.objects.items()):
        if key == TABLE_KEY:
            continue
        try:
            position = np.asarray(p.getBasePositionAndOrientation(
                body, physicsClientId=env.client)[0], dtype=np.float64)
            _low, high = aabb(env.client, body)
        except p.error:
            continue
        ids.append(p.addUserDebugText(
            key, [float(position[0]), float(position[1]), float(high[2] + 0.05)],
            textColorRGB=[1.0, 0.85, 0.2], textSize=1.1, lifeTime=0,
            physicsClientId=env.client))
    cube = env.task.objects.get("cube")
    target = env.task.objects.get("target")
    if cube is not None and target is not None:
        cube_pos = np.asarray(p.getBasePositionAndOrientation(
            cube, physicsClientId=env.client)[0], dtype=np.float64)
        target_pos = np.asarray(p.getBasePositionAndOrientation(
            target, physicsClientId=env.client)[0], dtype=np.float64)
        cube_pos[2] += 0.06
        target_pos[2] += 0.06
        ids.append(p.addUserDebugLine(
            cube_pos.tolist(), target_pos.tolist(),
            lineColorRGB=[0.1, 1.0, 0.25], lineWidth=4.0, lifeTime=0,
            physicsClientId=env.client))
    return ids


def park_unused_camera_arm(env, active_side: str) -> dict:
    """Park GR1's unused arm at its downward zero pose during one-hand tasks."""
    if (str(getattr(env, "robot_type", "")) != "gr1_t2"
            or active_side not in ("left", "right")):
        return {}
    inactive_side = "left" if active_side == "right" else "right"
    parked = []
    for name in env.robot_loader.arm_joints.get(inactive_side, []):
        index = env.robot_loader.all_joints.get(name)
        if index is None:
            continue
        p.resetJointState(
            env.robot_id, int(index), 0.0, physicsClientId=env.client)
        parked.append(name)
    details = {"side": inactive_side, "joints": parked, "pose": "zero"}
    if parked:
        print("[scene] unused %s arm parked at zero pose" % inactive_side,
              flush=True)
    return details


def robot_contact_summary(env) -> dict:
    """Robot link <-> task-object contacts at the end of a trial.

    The table contact is the diagnostic for "the arm is physically trapped":
    ``joint_travel_rad`` can be large while the wrist still cannot enter the
    requested point because a link is inside the table collider.
    """
    out = {}
    for key, body in env.task.objects.items():
        try:
            contacts = p.getContactPoints(
                bodyA=env.robot_id, bodyB=body, physicsClientId=env.client)
        except Exception:  # noqa: BLE001 - diagnostic only
            continue
        if not contacts:
            continue
        rows = []
        for contact in contacts:
            link = int(contact[3])
            try:
                info = p.getJointInfo(env.robot_id, link,
                                      physicsClientId=env.client)
                name = info[12].decode() if isinstance(info[12], bytes) else str(info[12])
            except Exception:  # noqa: BLE001 - base link / disconnected
                name = "base" if link < 0 else str(link)
            rows.append({"robot_link": name,
                         "normal_force": round(float(contact[9]), 3)})
        out[key] = rows
    return out


def enable_precise_contact_physics(env) -> dict:
    """Increase contact robustness for fast motorized finger links."""
    p.setPhysicsEngineParameter(
        numSubSteps=4,
        numSolverIterations=120,
        allowedCcdPenetration=1e-6,
        contactBreakingThreshold=0.01,
        physicsClientId=env.client)
    params = p.getPhysicsEngineParameters(physicsClientId=env.client)
    return {
        "num_substeps": int(params.get("numSubSteps", 1)),
        "num_solver_iterations": int(params.get("numSolverIterations", 0)),
        "allowed_ccd_penetration_m": 1e-5,
    }


def stabilize_sphere_hand_contact(env, key="ball") -> float:
    """Separate residual hand/sphere overlap without attaching the object."""
    body = env.task.objects.get(key)
    if body is None:
        return 0.0
    try:
        points = p.getClosestPoints(
            bodyA=env.robot_id, bodyB=body, distance=0.015,
            physicsClientId=env.client)
    except p.error:
        return 0.0
    penetrating = [
        point for point in points if float(point[8]) < -1e-5
    ]
    if not penetrating:
        return 0.0
    point = min(penetrating, key=lambda item: float(item[8]))
    link = int(point[3])
    try:
        ball_position, ball_orientation = p.getBasePositionAndOrientation(
            body, physicsClientId=env.client)
        hand_state = p.getLinkState(
            env.robot_id, link, computeForwardKinematics=True,
            physicsClientId=env.client)
    except p.error:
        return 0.0
    direction = np.asarray(ball_position, dtype=np.float64) - np.asarray(
        hand_state[4], dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-9:
        return 0.0
    direction /= norm
    correction = min(0.003, -float(point[8]))
    p.resetBasePositionAndOrientation(
        body,
        (np.asarray(ball_position, dtype=np.float64)
         + correction * direction).tolist(),
        ball_orientation, physicsClientId=env.client)
    velocity, angular = p.getBaseVelocity(
        body, physicsClientId=env.client)
    velocity = np.asarray(velocity, dtype=np.float64)
    inward = float(np.dot(velocity, direction))
    if inward < 0.0:
        velocity -= inward * direction
        p.resetBaseVelocity(
            body, velocity.tolist(), angular, physicsClientId=env.client)
    p.changeDynamics(
        body, -1, activationState=p.ACTIVATION_STATE_WAKE_UP,
        physicsClientId=env.client)
    return correction


def disable_robot_table_collision(env, key: str = TABLE_KEY,
                                  extra_bodies=()) -> int:
    """Keep task supports load-bearing without letting scene proxies trap the robot.

    The proxy table is one box spanning nearly the whole workspace. Its top is useful
    for supporting task objects, but collision with the robot arm blocks side raises.
    The added floor-to-table bench is another proxy collider and sits directly in the
    side-raise path, so it must be filtered too. Object/robot and ground/robot
    collisions remain enabled.
    """
    table = env.task.objects.get(key)
    if table is None:
        return 0
    scene_bodies = [table, *list(extra_bodies)]
    disabled = 0
    for link in range(-1, p.getNumJoints(env.robot_id, physicsClientId=env.client)):
        for body in scene_bodies:
            try:
                p.setCollisionFilterPair(
                    env.robot_id, body, int(link), -1, 0,
                    physicsClientId=env.client)
                disabled += 1
            except p.error:
                continue
    return disabled


def disable_robot_object_collision_except_hand(env, key: str,
                                               side: str = "right") -> int:
    """Disable arm/torso contacts with a delicate object while keeping finger contacts."""
    obj = env.task.objects.get(key)
    if obj is None:
        return 0
    sides = ("left", "right") if side == "both" else (side,)
    hand_names = {
        name for selected in sides
        for name in env.robot_loader.hand_joints.get(selected, [])
    }
    keep_links = set()
    all_links = []
    for index in range(p.getNumJoints(env.robot_id, physicsClientId=env.client)):
        info = p.getJointInfo(env.robot_id, index,
                              physicsClientId=env.client)
        joint_name = info[1].decode("utf-8", errors="ignore")
        link_index = int(index)
        all_links.append(link_index)
        if joint_name in hand_names:
            keep_links.add(link_index)
    disabled = 0
    for link in [-1] + all_links:
        if link in keep_links:
            continue
        try:
            p.setCollisionFilterPair(
                env.robot_id, obj, int(link), -1, 0,
                physicsClientId=env.client)
            disabled += 1
        except p.error:
            continue
    return disabled


def reinforce_hand_object_contacts(
        env, side: str = "right",
        friction: float = TASK05_OBJECT_LATERAL_FRICTION) -> dict:
    """Enable swept-sphere collision and explicit finger contact settings.

    A 4 cm cube can otherwise tunnel through a fast-moving finger link between
    two 240 Hz steps.  This does not attach the object: it only gives the real
    finger collision shapes a swept volume and a non-zero surface margin.
    """
    sides = ("left", "right") if side == "both" else (side,)
    hand_joints = {
        name for selected in sides
        for name in env.robot_loader.hand_joints.get(selected, [])
    }
    friction = max(0.0, float(friction))
    # Link-specific friction is not reported consistently by every PyBullet
    # build.  Keep the body-level fallback high as well.
    p.changeDynamics(
        env.robot_id, -1,
        lateralFriction=friction,
        spinningFriction=0.05,
        contactProcessingThreshold=0.0,
        physicsClientId=env.client)
    hand_links = []
    lighten_h1_hand = str(getattr(env, "robot_type", "")) == "h1_2"
    for index in range(p.getNumJoints(
            env.robot_id, physicsClientId=env.client)):
        info = p.getJointInfo(
            env.robot_id, index, physicsClientId=env.client)
        joint_name = info[1].decode("utf-8", errors="ignore")
        if joint_name not in hand_joints:
            continue
        link = int(index)
        try:
            p.changeDynamics(
                env.robot_id, link,
                collisionMargin=HAND_COLLISION_MARGIN_M,
                ccdSweptSphereRadius=HAND_CCD_RADIUS_M,
                jointDamping=0.35,
                lateralFriction=friction,
                spinningFriction=0.05,
                contactProcessingThreshold=0.0,
                physicsClientId=env.client)
            if lighten_h1_hand:
                # H1-2's URDF has no inertial blocks for finger links, so
                # PyBullet defaults every 10-30 g finger segment to 1 kg.
                # The resulting 12 kg hand produces hundreds of newtons of
                # contact impulse against a 30 g sphere.  Use a lightweight
                # physical finger mass for ball contact only.
                p.changeDynamics(
                    env.robot_id, link, mass=HAND_LINK_PHYSICAL_MASS_KG,
                    physicsClientId=env.client)
            hand_links.append(link)
        except p.error:
            continue

    objects = []
    static_objects = []
    for key, body in env.task.objects.items():
        if key == TABLE_KEY:
            continue
        try:
            mass = float(p.getDynamicsInfo(
                body, -1, physicsClientId=env.client)[0])
            if mass <= 0.0:
                p.changeDynamics(
                    body, -1,
                    lateralFriction=friction,
                    spinningFriction=TASK05_OBJECT_SPINNING_FRICTION,
                    rollingFriction=TASK05_OBJECT_ROLLING_FRICTION,
                    linearDamping=TASK05_OBJECT_LINEAR_DAMPING,
                    angularDamping=TASK05_OBJECT_ANGULAR_DAMPING,
                    restitution=0.0,
                    physicsClientId=env.client)
                static_objects.append(key)
                continue
            low, high = aabb(env.client, body)
            radius = max(0.001, 0.45 * float(
                np.min(np.asarray(high) - np.asarray(low))))
            dynamics = {
                "ccdSweptSphereRadius": radius,
                "collisionMargin": 0.001,
                "lateralFriction": friction,
                "spinningFriction": TASK05_OBJECT_SPINNING_FRICTION,
                "rollingFriction": TASK05_OBJECT_ROLLING_FRICTION,
                "linearDamping": TASK05_OBJECT_LINEAR_DAMPING,
                "angularDamping": TASK05_OBJECT_ANGULAR_DAMPING,
                "restitution": 0.0,
                "contactProcessingThreshold": 0.0,
            }
            p.changeDynamics(body, -1, **dynamics, physicsClientId=env.client)
            objects.append({
                "name": key,
                "ccd_radius_m": round(radius, 5),
                "lateral_friction": friction,
                "spinning_friction": TASK05_OBJECT_SPINNING_FRICTION,
                "rolling_friction": TASK05_OBJECT_ROLLING_FRICTION,
                "linear_damping": TASK05_OBJECT_LINEAR_DAMPING,
                "angular_damping": TASK05_OBJECT_ANGULAR_DAMPING,
            })
        except p.error:
            continue
    table = env.task.objects.get(TABLE_KEY)
    if table is not None:
        p.changeDynamics(
            table, -1,
            lateralFriction=friction,
            spinningFriction=TASK05_OBJECT_SPINNING_FRICTION,
            rollingFriction=TASK05_OBJECT_ROLLING_FRICTION,
            linearDamping=TASK05_OBJECT_LINEAR_DAMPING,
            angularDamping=TASK05_OBJECT_ANGULAR_DAMPING,
            restitution=0.0,
            physicsClientId=env.client)
    details = {"side": side, "hand_links": len(hand_links),
               "hand_link_indices": [int(link) for link in hand_links],
               "hand_collision_margin_m": HAND_COLLISION_MARGIN_M,
               "hand_ccd_radius_m": HAND_CCD_RADIUS_M,
               "hand_link_mass_kg": (
                   HAND_LINK_PHYSICAL_MASS_KG
                   if lighten_h1_hand else None),
               "lateral_friction": friction,
               "objects": objects,
               "static_objects": static_objects,
               "table_lateral_friction": friction}
    if hand_links or objects:
        print("[contact] hand collision reinforced: %d finger links, %s"
              % (len(hand_links), ", ".join(
                  "%s(ccd %.1f mm)" % (
                      item["name"], item["ccd_radius_m"] * 1000.0)
                  for item in objects)), flush=True)
    return details


def snapshot_focus_target(positions: dict):
    """Pick the task object rather than the tabletop as the camera focus."""
    for name in ("ball", "cube", "cup", "mug", "pot", "pan", "plate",
                 "bottle", "tomato", "target"):
        if name in positions:
            return positions[name]
    movable = [
        np.asarray(position, dtype=np.float64)
        for name, position in positions.items()
        if name != TABLE_KEY]
    if movable:
        return np.mean(movable, axis=0).tolist()
    return positions.get(TABLE_KEY) or [0.4, 0.0, 0.9]


def snapshot(env, path, target=None, yaw: float = 55.0, pitch: float = -22.0,
             distance: float = 1.9, width: int = 640, height: int = 480,
             use_window_view: bool = False) -> bool:
    """离屏渲染一张 PNG（与 ``verify_three_robot_scene.render`` 同一套取景参数）。

    现场看 GUI 窗口之外还要一份可以贴进文档/报告的静态图；``ER_TINY_RENDERER`` 在
    DIRECT 与 GUI 两个客户端上都能出图，所以 ``--render`` 与否都能拍。
    """
    import cv2
    if use_window_view and env._render:
        window = p.getDebugVisualizerCamera(physicsClientId=env.client)
        if window[0] > 0 and window[1] > 0:
            yaw, pitch, distance, target = window[8:12]

    if target is None:
        positions = object_positions(env)
        target = snapshot_focus_target(positions)
    view = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=list(target), distance=float(distance), yaw=float(yaw),
        pitch=float(pitch), roll=0, upAxisIndex=2)
    projection = p.computeProjectionMatrixFOV(
        fov=60.0, aspect=width / float(height), nearVal=0.1,
        farVal=float(distance) * 4.0 + 10.0)
    image = p.getCameraImage(width, height, viewMatrix=view, projectionMatrix=projection,
                             renderer=p.ER_TINY_RENDERER, physicsClientId=env.client)
    rgba = np.asarray(image[2]).reshape(height, width, 4).astype(np.uint8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(path), cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)))


def evaluate_task(robot: str, task_name: str, trials: int, policy: str,
                  actions_path: str = None, max_steps: int = 14400,
                  settle_steps: int = SETTLE_STEPS, scene: bool = True,
                  render: bool = False, verbose: bool = True,
                  policy_options: dict = None, max_wall_s: float = None,
                  snapshot_dir: str = None, event_snapshot_dir: str = None,
                  success_hold_steps: int = SUCCESS_HOLD_STEPS,
                  stop_on_success: bool = True,
                  allow_gui_mouse_picking: bool = False,
                  setup_gui_mouse_picking: bool = False) -> dict:
    """一个任务跑 N 个 trial，返回 report（含每个 trial 的 JSON 段）。"""
    from teleoperation.simulation.environment import SimulationEnv

    options = dict(policy_options or {})
    # Vision Pro：**先连线再建场景**。Tracking Streamer 在没有客户端时会停流，
    # 等场景摆完（30-40 s）再连就常常“连上但没数据”（2026-12-07 现场踩过）。
    _vr_ip = options.pop("vr_ip", None)
    _vr_h5 = options.pop("vr_h5", None)
    if (_vr_ip or _vr_h5) and "source" not in options:
        from teleoperation.inputs.visionpro_frames import VisionProFrameSource

        _side = str(options.get("side") or "right")
        from teleoperation.contracts.native_coordinates import PALM_LENGTH_PROFILE

        _profile = PALM_LENGTH_PROFILE
        if _vr_h5:
            from teleoperation.inputs.visionpro import VisionProReplayInput

            options["source"] = VisionProFrameSource(
                side=_side, hand_input_profile=_profile,
                source=VisionProReplayInput(
                    str(_vr_h5), side=("both" if _side == "both" else _side)))
        else:
            options["source"] = VisionProFrameSource(
                ip=str(_vr_ip), side=_side, hand_input_profile=_profile)
        print("[vr] Vision Pro source ready (%s)"
              % ("recording" if _vr_h5 else _vr_ip), flush=True)
        if not _vr_h5:
            # 连上不等于有数据：Tracking Streamer 没有客户端时会停流，必须让操作者在
            # 头显上重新点 Start（2026-12-07 现场：连上但 0 帧，界面只说“机器人没动”）。
            import time as _time

            deadline = _time.monotonic() + 5.0
            while (options["source"].last_raw_frame is None
                   and _time.monotonic() < deadline):
                options["source"].next_frame()
                _time.sleep(0.02)
            if options["source"].last_raw_frame is None:
                raise RuntimeError(
                    "Vision Pro 已连上但没有数据帧。请在头显上把 Tracking Streamer "
                    "停止后重新 Start，再立刻重跑同一条命令（连接会在场景加载期间保持）。")
    process_snapshot_dir = event_snapshot_dir or snapshot_dir
    if policy == "camera" and process_snapshot_dir:
        options["event_snapshot_dir"] = process_snapshot_dir
    camera_path = camera_view_path_for(robot)
    arm = measure_arm(robot) if scene else {}
    report = {"meta": {"robot": robot, "task": task_name, "trials": int(trials),
                       "policy": policy, "scene": bool(scene),
                       "settle_steps": int(settle_steps), "max_steps": int(max_steps),
                       "max_wall_s": max_wall_s,
                       "criteria_invalid": task_name in CRITERIA_INVALID,
                       "criteria_note": CRITERIA_INVALID.get(task_name),
                       "arm": {key: arm.get(key) for key in
                               ("reach_m", "upper_m", "fore_m", "shoulder_m")}},
              "trials": []}
    # record=False：baseline 的 record=True 每步抄 11 MB 传感器数据，评估用不上
    for index in range(int(trials)):
        env = SimulationEnv(robot_type=robot, task_name=task_name, render=render,
                            record=False,
                            data_dir=str(ROOT / "outputs" / "tmp_task_eval"))
        live = None
        task_scene = None
        try:
            env.reset(randomize=False)
            ffg = options.get("ffg") if policy == "camera" else None
            prepared_ffg = None
            if ffg:
                from task_ffg import prepare_ffg_startup

                prepared_ffg = prepare_ffg_startup(
                    env, ffg["--ta-map"], arm_force=options["arm_force"],
                    hand_force=options["hand_force"])
            precise_contact = enable_precise_contact_physics(env)
            report["meta"]["precise_contact"] = precise_contact
            if render:
                # GUI picking can teleport task objects outside robot control.
                # Evaluation must accept only robot/contact-driven state changes.
                p.configureDebugVisualizer(
                    p.COV_ENABLE_MOUSE_PICKING,
                    1 if (allow_gui_mouse_picking
                          or setup_gui_mouse_picking) else 0,
                    physicsClientId=env.client)
            scene_report = None
            ffg_pushcube_clearance = bool(
                ffg and task_name == "pushcube" and robot in ("h1_2", "gr1_t2"))
            if scene:
                workspace = (camera_workspace_profile(task_name)
                             if policy == "camera" else {})
                scene_shoulder = arm.get("shoulder_m")
                if workspace:
                    position, orientation = p.getBasePositionAndOrientation(
                        env.robot_id, physicsClientId=env.client)
                    p.resetBasePositionAndOrientation(
                        env.robot_id,
                        [position[0], position[1],
                         position[2] - float(workspace["robot_drop_m"])],
                        orientation, physicsClientId=env.client)
                    scene_shoulder = np.asarray(
                        arm.get("shoulder_m"), dtype=np.float64).copy()
                    scene_shoulder[2] -= float(workspace["robot_drop_m"])
                task_scene = TaskScene(env.client, env.task, robot=robot,
                                      shoulder=scene_shoulder,
                                      reach=arm.get("reach_m"),
                                      name=task_name,
                                      robot_id=env.robot_id)
                scene_report = task_scene.prepare(
                                             settle_steps,
                                             ik_workspace=(policy in (
                                                 "scripted", "camera")),
                                             side=options.get("side"),
                                             hold_robot=(policy in (
                                                 "camera", "replay", "dummy")),
                                             layout_forward=(
                                                 float(workspace.get(
                                                     "layout_forward_m", 0.38))
                                                 if policy == "camera" else 0.26),
                                             layout_drop=(
                                                 max(0.0, float(scene_shoulder[2])
                                                     - float(workspace[
                                                         "table_top_m"]))
                                                 if workspace else
                                                 (0.18 if policy == "camera"
                                                  else 0.22)),
                                             layout_lateral=(
                                                 0.15 if policy == "camera" else 0.02),
                                             layout_side_bias=(
                                                 (0.0 if options.get("side") == "both"
                                                  else -0.06
                                                  if options.get("side") == "right"
                                                  else 0.06)
                                                 if policy == "camera" else 0.0),
                                             layout_table_min_x=(
                                                 float(workspace.get(
                                                     "layout_table_min_x_m", 0.29))
                                                 if policy == "camera" else 0.24),
                                             normalize_table=(policy == "camera"),
                                             camera_pickplace_spacing=(
                                                 policy == "camera"
                                                 and task_name == "pickplacecube"),
                                             camera_cube_pre_grasp=(
                                                 policy == "camera"
                                                 and task_name == "pickcube"),
                                             camera_cup_stability=(
                                                 policy == "camera"
                                                 and task_name == "uprearcup"),
                                             camera_balltrashcan_setup=(
                                                 policy == "camera"
                                                 and task_name == "balltrashcan"),
                                             camera_ballmug_setup=(
                                                 policy == "camera"
                                                 and task_name == "ballmug"),
                                             camera_pottomato_setup=(
                                                 policy == "camera"
                                                 and task_name == "pottomato"),
                                             camera_pottray_setup=(
                                                 policy == "camera"
                                                 and task_name == "pottray"),
                                             camera_pushcube_target=(
                                                 policy == "camera"
                                                 and task_name == "pushcube"),
                                             ffg_forward_objects=(
                                                 G1_FFG_FORWARD_OBJECTS.get(task_name, ())
                                                 if robot == "g1" and options.get("ffg") else ()),
                                             ffg_potbimanual_closer=(
                                                 task_name == "potbimanual" and bool(options.get("ffg"))),
                                             ffg_pushcube_clearance=ffg_pushcube_clearance,
                                             ik_comfort_fraction=(
                                                 0.98 if policy == "camera"
                                                 and task_name == "pickplacecube"
                                                 else 0.80))
                if workspace:
                    scene_report["camera_workspace"] = dict(workspace)
                if policy == "camera":
                    if task_name == "uprearcup":
                        cup_contacts_disabled = (
                            disable_robot_object_collision_except_hand(
                                env, "cup", side=options.get("side", "right")))
                        scene_report["robot_cup_collision_links_disabled"] = (
                            cup_contacts_disabled)
                    disabled = disable_robot_table_collision(
                        env, extra_bodies=task_scene.extra_bodies)
                    scene_report["robot_table_collision_links_disabled"] = disabled
                    scene_report["robot_scene_collision_bodies"] = (
                        1 + len(task_scene.extra_bodies))
                    print("[scene] robot/scene-support collision disabled for %d "
                          "robot-link pairs; object and ground collisions remain on"
                          % disabled,
                          flush=True)
                    scene_report["hand_contact_reinforcement"] = (
                        reinforce_hand_object_contacts(
                            env, side=options.get("side", "right")))
                    if not options.get("ffg"):
                        scene_report["unused_arm_park"] = park_unused_camera_arm(
                            env, options.get("side", "right"))

            if ffg and robot == "gr1_t2":
                from task_ffg import set_gr1_elbow_rest_pose

                set_gr1_elbow_rest_pose(env, prepared_ffg[1], arm_force=options["arm_force"])

            if task_scene is not None and ffg_pushcube_clearance:
                task_scene.increase_pushcube_table_clearance(side=options.get("side", "right"))

            camera_view = (
                apply_camera_view(env, robot, camera_path) if render else {})
            options["camera_view_path"] = (
                str(camera_path) if render and policy == "camera" else None)
            initial_objects = object_positions(env)
            if {"cube", "target"} <= set(initial_objects):
                cube = np.asarray(initial_objects["cube"], dtype=np.float64)
                target = np.asarray(initial_objects["target"], dtype=np.float64)
                delta = target - cube
                print("[task] cube -> target: dx=%+.3f dy=%+.3f dz=%+.3f m"
                      % (delta[0], delta[1], delta[2]), flush=True)
            elif initial_objects:
                print("[task] initial objects: " + ", ".join(
                    "%s=%s" % (key, [round(float(v), 3) for v in value])
                    for key, value in sorted(initial_objects.items())
                    if key != TABLE_KEY), flush=True)
            annotate_task_objects(env)

            start_snapshot = None
            if process_snapshot_dir and p.isConnected(env.client):
                shot = Path(process_snapshot_dir) / "start" / (
                    "%s_%s_%s_start_t%d.png"
                    % (task_name, robot, options.get("side", "both"), index))
                try:
                    if snapshot(env, shot):
                        start_snapshot = str(shot)
                except Exception as error:  # evidence must not stop the trial
                    print("[snapshot] start image failed: %s: %s"
                          % (type(error).__name__, error), flush=True)

            actions, policy_meta = build_actions(policy, env, actions_path, max_steps,
                                                 prepared_ffg=prepared_ffg, **options)
            live = actions if callable(actions) else None
            timed_snapshots = []
            capture_after_step = None
            interval = (options.get("ffg") or {}).get("--ffg-snapshot-interval-s")
            if interval and process_snapshot_dir:
                every_steps = max(1, round(interval / DT))

                def capture_after_step(step):
                    if step % every_steps:
                        return
                    path = Path(process_snapshot_dir) / "timed" / (
                        f"{task_name}_{robot}_t{index}_step{step:06d}.png")
                    try:
                        if snapshot(env, path, width=1280, height=720, use_window_view=True):
                            timed_snapshots.append(str(path))
                            print(f"[snapshot] {step * DT:.1f} s -> {path}", flush=True)
                        else:
                            print(f"[snapshot] could not save {path}", flush=True)
                    except (OSError, p.error) as error:
                        print(f"[snapshot] {path}: {error}", flush=True)

            result = run_trial(
                env, actions, max_steps, max_wall_s=max_wall_s,
                success_hold_steps=success_hold_steps,
                stop_on_success=stop_on_success, after_step=capture_after_step)
            trial = dict(result, trial=index, **policy_meta,
                         scene=scene_report, initial_objects=initial_objects,
                         final_objects=object_positions(env),
                         start_snapshot=start_snapshot,
                         gui_mouse_picking_enabled=(
                             bool(allow_gui_mouse_picking
                                  or setup_gui_mouse_picking)
                             if render else None),
                         gui_mouse_picking_mode=(
                             "always" if allow_gui_mouse_picking
                             else "setup" if setup_gui_mouse_picking
                             else "off" if render else None),
                         camera_view=camera_view)
            if capture_after_step is not None:
                trial["timed_snapshots"] = timed_snapshots
            if policy == "camera":
                trial["robot_object_contacts"] = robot_contact_summary(env)
            if scene_report is not None and scene_report.get("criteria_at_reset"):
                # 场景摆完判据就已经成立 -> 这条 trial 的成功是假的（布局把物体摆得太近），
                # 如实记成失败并写明原因，绝不让它进成功率。
                trial.update({"success": False, "completion_time_s": None,
                              "criteria_at_reset": True,
                              "note": "场景摆完后判据即为真（layout 把物体拉得太近）-> 不计成功"})

            if live is not None:
                try:
                    trial["camera" if policy == "camera" else policy + "_report"] = live.report()
                except Exception as error:  # report failure must not erase the trial
                    trial["camera" if policy == "camera" else policy + "_report"] = {
                        "error": f"{type(error).__name__}: {error}"}

            if snapshot_dir and p.isConnected(env.client):
                shot = Path(snapshot_dir) / ("%s_%s_t%d.png" % (task_name, robot, index))
                try:
                    if snapshot(env, shot):
                        trial["snapshot"] = str(shot)
                except p.error as error:
                    trial["snapshot_error"] = f"{type(error).__name__}: {error}"
            report["trials"].append(trial)
            if verbose:
                print("[%s] %s/%s trial %d: %s" % (
                    "OK  " if trial["success"] else "FAIL", task_name, robot, index,
                    ("success at %.2f s" % trial["completion_time_s"])
                    if trial["success"] else
                    "no success in %.1f s" % trial["sim_time_s"]), flush=True)
        finally:
            save_camera_view(env, robot, camera_path)
            if live is not None:
                live.close()
            try:
                env.close()
            except p.error:
                # User closed the GUI window: the direct connection is already gone.
                pass
    successes = [item for item in report["trials"] if item["success"]]
    times = [item["completion_time_s"] for item in successes]
    report["summary"] = {
        "successes": len(successes),
        "trials": len(report["trials"]),
        "success_rate": (round(len(successes) / len(report["trials"]), 4)
                         if report["trials"] else 0.0),
        "mean_completion_s": round(float(np.mean(times)), 3) if times else None,
    }
    return report


# ---------------------------------------------------------------------------
# --verify：30 个任务过场景层后的四项检查（批次 2 的验收证据）
# ---------------------------------------------------------------------------
def verify_task(client: int, name: str, robot: str, shoulder, reach,
                settle_steps: int = SETTLE_STEPS) -> dict:
    from teleoperation.simulation.tasks import get_task

    row = {"task": name, "robot": robot, "scene": None, "stable": None,
           "max_drift_m": None, "no_fp": None, "trig": None, "in_reach": None,
           "criteria_invalid": name in CRITERIA_INVALID,
           "criteria_absolute": name in CRITERIA_ABSOLUTE_Z,
           "scene_unsupported": name in SCENE_UNSUPPORTED, "error": None,
           "verdict": "LOAD_ERROR"}
    task = None
    robot_id = None
    try:
        audit.fresh(client)
        if SCENE_MODE.get(name) == "sink":
            from teleoperation.simulation import RobotLoader
            robot_id = RobotLoader(client).load_robot(robot)["robot"]
        task = get_task(name)(client)
        task.reset()
        scene = TaskScene(client, task, robot=robot, shoulder=shoulder,
                          reach=reach, name=name, robot_id=robot_id)
        report = scene.prepare(settle_steps)
        row["scene"] = report
        row["stable"] = bool(report["settle"].get("stable"))
        row["max_drift_m"] = report["settle"].get("max_drift_m")
        row["no_fp"] = not bool(report["criteria_at_reset"])
        info = report.get("in_reach") or {}
        row["in_reach"] = {"inside": info.get("inside"), "total": info.get("total")}
        dz = float(report["shift"].get("dz_obj") or 0.0)
        audit.apply_oracle(client, task, shift_oracle(audit.ORACLE[name], dz))
        row["trig"] = bool(task.check_success())
        if row["criteria_invalid"]:
            row["verdict"] = "CRITERIA_INVALID"
        elif row["criteria_absolute"]:
            row["verdict"] = "CRITERIA_ABSOLUTE"
        elif row["scene_unsupported"]:
            row["verdict"] = "SCENE_UNSUPPORTED"
        elif not row["stable"]:
            row["verdict"] = "UNSTABLE"
        elif not row["no_fp"]:
            row["verdict"] = "FALSE_POSITIVE"
        elif not row["trig"]:
            row["verdict"] = "NOT_TRIGGERABLE"
        elif info and info.get("inside") != info.get("total"):
            row["verdict"] = "OUT_OF_REACH"
        else:
            row["verdict"] = "OK"
    except Exception as error:  # noqa: BLE001 - 一个任务炸掉不能拖垮整张表
        row["error"] = "%s: %s" % (type(error).__name__, error)
        row["verdict"] = "LOAD_ERROR"
    finally:
        if task is not None:
            try:
                task._clear_objects()
            except Exception:  # noqa: BLE001 - 清理失败不影响结论
                pass
    return row


def print_verify_table(rows) -> None:
    print("%-16s %-6s %-6s %-6s %-6s %-6s %s" % (
        "task", "stable", "no_fp", "trig", "reach", "drift", "verdict"))
    print("-" * 66)

    def mark(value):
        return "-" if value is None else ("OK" if value else "FAIL")

    for row in rows:
        reach = row["in_reach"] or {}
        reach_text = "%s/%s" % (reach.get("inside"), reach.get("total"))
        drift = "-" if row["max_drift_m"] is None else "%.3f" % row["max_drift_m"]
        print("%-16s %-6s %-6s %-6s %-6s %-6s %s" % (
            row["task"], mark(row["stable"]), mark(row["no_fp"]), mark(row["trig"]),
            reach_text, drift, row["verdict"]))
    print("-" * 66)


def verify(tasks, robots, settle_steps: int = SETTLE_STEPS,
           verbose: bool = True) -> list:
    """每个任务一个干净 client + 一台机器人的 FK：过完场景层再量四项检查。"""
    from teleoperation.simulation.tasks import register_builtin_tasks
    register_builtin_tasks()
    rows = []
    for robot in robots:
        arm = measure_arm(robot)
        shoulder = arm.get("shoulder_m")
        reach = arm.get("reach_m")
        if verbose:
            print("\n[%s] reach=%s m  shoulder=%s" % (robot, reach, shoulder),
                  flush=True)
        client = p.connect(p.DIRECT)
        try:
            for name in tasks:
                row = verify_task(client, name, robot, shoulder, reach, settle_steps)
                rows.append(row)
                if verbose:
                    shift = (row["scene"] or {}).get("shift") or {}
                    print("  %-16s %-17s dz=%+.3f far=%s note=%s" % (
                        name, row["verdict"], float(shift.get("dz_obj") or 0.0),
                        shift.get("farthest_m"),
                        "; ".join((row["scene"] or {}).get("notes") or []) or "-"),
                        flush=True)
        finally:
            p.disconnect(client)
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="30 个任务的任务级评估（场景层 + trial runner）")
    parser.add_argument("--task", nargs="+", default=None,
                        help="任务名（默认：--verify 时 30 个全跑，否则 10 个代表任务）")
    parser.add_argument("--robot", default="h1_2", choices=list(ROBOTS) + ["all"],
                        help="机器人（--verify 时 all = 三台全跑）")
    parser.add_argument("--trials", type=int, default=1, help="每个任务跑几个 trial")
    parser.add_argument("--policy", default="idle",
                        choices=["idle", "dummy", "replay", "camera", "scripted"],
                        help="idle=不下发动作（查假成功）；dummy=正弦假动作；"
                             "replay=契约H 动作文件；camera=摄像头实时驱动（现场用）；"
                             "scripted=脚本化操作（无人：IK 到位 + 抓取约束，见 task_scripted.py）")

    parser.add_argument("--actions", default=None, help="--policy replay 的动作文件")
    parser.add_argument("--camera-index", type=int, default=0, help="--policy camera 的相机编号")
    parser.add_argument("--camera-width", type=int, default=640,
                        help="--policy camera 的采集宽度（降低可提高 CPU 帧率）")
    parser.add_argument("--camera-height", type=int, default=480,
                        help="--policy camera 的采集高度（降低可提高 CPU 帧率）")
    parser.add_argument("--camera-backend", choices=("default", "dshow"),
                        default="dshow",
                        help="OpenCV 摄像头后端；Windows 默认 DirectShow")
    parser.add_argument("--camera-input-npz", default=None,
                        help="--policy camera 用录制帧代替摄像头做可复现回放")
    parser.add_argument("--vr-h5", default=None,
                        help="用 Vision Pro 录制文件代替摄像头（VR 回放，不需要 AVP）")
    parser.add_argument("--vr-ip", default=None,
                        help="用 Apple Vision Pro 代替摄像头（VR 接口）：填 AVP 的 IP。"
                             "数据采集层换成 avp_stream，下游重定向/IK/判据完全不变")
    from task_ffg import add_ffg_arguments

    add_ffg_arguments(parser)
    parser.add_argument("--camera-telemetry", default=None,
                        help="逐摄像头帧写入 JSONL：手势、关节、球速、接触与抓取状态")
    parser.add_argument("--side", default="right", choices=["left", "right", "both"],
                        help="--policy camera 驱动哪一侧手臂（默认 right）")
    parser.add_argument("--arm-map", default="posture",
                        choices=["chain", "segments", "posture"],
                        help="--policy camera 的重定向口径（默认 posture = 方向口径）")
    parser.add_argument("--substeps", type=int, default=CAMERA_SUBSTEPS,
                        help="--policy camera 一个摄像头帧对应几个物理步（默认 12 = 20 fps 同节奏）")
    parser.add_argument("--calibrate-frames", type=int, default=30,
                        help="--policy camera 的中性姿势标定帧数（默认 30，约 1.5 s）")
    parser.add_argument("--camera-arm-calibrate-mode",
                        choices=("hold", "track"), default="track",
                        help="--policy camera 标定期间手臂是否跟手（default track，"
                             "与已验证的 run_arm_quickcheck 现场档一致）")
    parser.add_argument("--max-wall-s", type=float, default=None,
                        help="一个 trial 最多多少**墙钟**秒（--policy camera 建议 30-60）")
    parser.add_argument("--preview", action="store_true",
                        help="--policy camera 时弹摄像头预览窗（看手点/骨架/目标状态；q 退出）")
    parser.add_argument("--camera-hand", choices=("on", "off"), default="on",
                        help="--policy camera 同时驱动原装手（default on）；off 保留只驱动"
                             "手臂的旧 A/B 行为")
    parser.add_argument("--hand-backend",
                        choices=("auto", "geometric", "checkpoint", "dex"),
                        default="dex",
                        help="手部重定向后端（default dex = 原生手向量优化；"
                             "auto/geometric/checkpoint 保留为旧方法 A/B）")
    parser.add_argument("--hand-checkpoint", default=None,
                        help="训练好的手部 palm-local checkpoint（auto 缺失时回退 geometric）")
    parser.add_argument("--hand-smoothing", type=float, default=0.50,
                        help="手部 18D 输出平滑系数 0..<1（default 0.25）")
    parser.add_argument("--hand-limit-mode", choices=("clamp", "rescale"),
                        default="clamp",
                        help="L21 -> 原装手限位处理：clamp 忠实截断（default），"
                             "rescale 按 L21 比例压到原生行程（视觉辅助，需在报告中声明）")
    parser.add_argument("--camera-pinch-correction", choices=("on", "off"),
                        default="on",
                        help="Dex 检测到食指/中指捏合时，把该指与拇指的目标平滑过渡到"
                             "真实接触位形（default on；不创建物体约束，不影响张开手）")
    parser.add_argument("--camera-table-clearance-mm", type=float, default=60.0,
                        help="启用 --camera-table-guard 时，腕目标在桌面投影内"
                             "至少离桌面这么高（default 60 mm）")
    parser.add_argument("--camera-table-guard", action="store_true",
                        help="把桌面投影内的腕目标强制抬到桌面上方；默认关闭，"
                             "因为摄像头任务已经关闭机器人-桌子碰撞，硬抬会逐帧跳变")
    parser.add_argument("--camera-arm-force", type=float, default=200.0,
                        help="--policy camera 手臂位置电机最大力（default 200，"
                             "与已验证的 quickcheck 链路一致）")
    parser.add_argument("--camera-hand-force", type=float, default=200.0,
                        help="--policy camera 手指位置电机最大力（default 200，"
                             "与已验证的 quickcheck 链路一致）")
    parser.add_argument("--camera-ik-mode", choices=("position", "pose"),
                        default="pose",
                        help="--policy camera 的臂 IK 模式（default pose，"
                             "让原生手掌朝向跟随操作者）")
    parser.add_argument("--camera-ik-solver", choices=("paper", "pybullet"),
                        default="paper",
                        help="--policy camera 的 IK 后端（default paper，"
                             "与 run_arm_quickcheck 一致）")
    parser.add_argument("--camera-wrist-pose", choices=("on", "off"), default="on",
                        help="--policy camera 是否把操作者手腕/掌面姿态传给 IK"
                             "（default on；off 为只跟位置的旧 A/B 行为）")
    parser.add_argument("--camera-grasp-assist",
                        choices=("on", "off", "manual"), default="on",
                        help="--policy camera 抓取辅助：on=需要真实接触；"
                             "manual=握拳且物体在掌附近即可锁定（演示用）；off=关闭")
    parser.add_argument("--camera-target-speed-mm-s", type=float, default=600.0,
                        help="--policy camera 腕目标最大跟随速度（default 600 mm/s）")
    parser.add_argument("--camera-startup-hold-frames", type=int, default=12,
                        help="标定完成后手臂保持当前姿势多少摄像头帧再开始跟随"
                             "（default 12，约 0.5-0.8 s）")
    parser.add_argument("--camera-startup-motion-mm", type=float, default=50.0,
                        help="标定后腕目标至少移动多少毫米才认定开始操作"
                             "（default 50 mm）")
    parser.add_argument("--camera-startup-orientation-deg", type=float,
                        default=15.0,
                        help="标定后掌面至少转动多少度也可打开启动门"
                             "（default 15 deg；只转手腕、不移动位置时也跟手）")
    parser.add_argument("--camera-startup-confirm-frames", type=int, default=3,
                        help="超过启动位移后还需连续多少帧才开门"
                             "（default 3，约 0.15 s）")
    parser.add_argument("--camera-target-deadband-mm", type=float, default=2.0,
                        help="腕目标小于该变化时保持不动（default 2 mm）")
    parser.add_argument("--camera-freeze-objects", choices=("on", "off"),
                        default="on",
                        help="标定和启动保持期间冻结可动物体，开始跟随后再恢复物理"
                             "（default on）")
    parser.add_argument("--max-sim-s", type=float, default=DEFAULT_MAX_SIM_S,
                        help="一个 trial 最多多少**仿真**秒（默认 60）")
    parser.add_argument("--success-hold-ms", type=float, default=500.0,
                        help="任务判据必须连续成立多久才算成功（default 500 ms）")
    parser.add_argument("--demo-keep-open", action="store_true",
                        help="成功后继续运行，直到手动关闭窗口（演示用）")
    parser.add_argument("--settle-steps", type=int, default=SETTLE_STEPS,
                        help="场景摆好后空转多少步（默认 600 = 2.5 s）")
    parser.add_argument("--no-scene", action="store_true", help="不套场景层（baseline 原样跑）")
    parser.add_argument("--verify", action="store_true",
                        help="跑四项检查（30 个任务过场景层），不跑 trial")
    parser.add_argument("--render", action="store_true", help="GUI 渲染（默认 DIRECT）")
    parser.add_argument("--allow-gui-mouse-picking", action="store_true",
                        help="允许使用 PyBullet 鼠标拖动；仅用于演示，不能作为有效评测结果")
    parser.add_argument("--setup-gui-mouse-picking", action="store_true",
                        help="只在标定阶段允许鼠标调整初始物体；开始跟手时自动关闭 picking")
    parser.add_argument("--json", default=None, help="报告落盘路径")
    parser.add_argument("--snapshot-dir", default=None,
                        help="每个 trial 结束时离屏渲染一张 PNG 到这个目录（现场取证用）")
    parser.add_argument("--event-snapshot-dir", default=None,
                        help="过程截图根目录；按 start/grasp/release 分类保存")
    parser.add_argument("--no-grasp-assist", action="store_true",
                        help="--policy scripted 关掉抓取约束（对照：纯接触抓不住）")
    parser.add_argument("--scripted-speed", type=float, default=None,
                        help="--policy scripted 末端速度 m/s（默认 0.35）")
    parser.add_argument("--scripted-ik-every", type=int, default=None,
                        help="--policy scripted 每几个物理步解一次 IK（默认 8）")
    parser.add_argument("--scripted-trace", action="store_true",
                        help="--policy scripted 打印每段到位情况（排障用）")
    return parser



def main(argv=None) -> int:
    from task_ffg import ffg_arguments, validate_ffg_arguments

    parser = build_parser()
    args = parser.parse_args(argv)
    ffg = ffg_arguments(args)
    if any(value is not None for value in ffg.values()):
        if args.policy != "camera" or args.vr_ip or args.vr_h5 or args.camera_input_npz:
            parser.error("FFG + LTA requires the camera task layout and no other input source")
        if args.setup_gui_mouse_picking:
            parser.error("FFG + LTA has no camera calibration phase. Use --allow-gui-mouse-picking.")
        try:
            validate_ffg_arguments(ffg)
        except ValueError as error:
            parser.error(str(error))
        if args.ffg_snapshot_interval_s is not None and not (
                args.event_snapshot_dir or args.snapshot_dir):
            parser.error("--ffg-snapshot-interval-s requires a snapshot output directory")
    else:
        ffg = None
    if (ffg is None and args.policy == "camera" and args.camera_hand == "on"
            and args.hand_backend == "dex"):
        # The GUI simulation loads native graphics/math DLLs. Torch's Windows
        # shm dependency must be resolved before those libraries narrow the
        # process DLL search state.
        import torch  # noqa: F401
    from teleoperation.simulation.tasks import list_tasks, register_builtin_tasks

    register_builtin_tasks()
    names = list_tasks()
    tasks = list(args.task) if args.task else None
    if args.verify:
        tasks = tasks or names
        unknown = [name for name in tasks if name not in names]
        if unknown:
            print("[FAIL] unknown task(s): %s" % unknown)
            return 2
        robots = list(ROBOTS) if args.robot == "all" else [args.robot]
        rows = verify(tasks, robots, args.settle_steps)
        print()
        print_verify_table(rows)
        failed = [row for row in rows
                  if row["verdict"] not in EXCLUDED_VERDICTS + ("OK",)]
        payload = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "criteria_invalid": CRITERIA_INVALID,
                   "criteria_absolute_z": CRITERIA_ABSOLUTE_Z,
                   "scene_unsupported": SCENE_UNSUPPORTED,
                   "scene_ops": {key: [list(op) for op in ops]
                                 for key, ops in SCENE_OPS.items()},
                   "rows": rows}
        target = Path(args.json) if args.json else (
            ROOT / "outputs" / "task_eval" / "verify.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                          encoding="utf-8")
        print("report -> %s" % target)
        if failed:
            print("[FAIL] %d task(s) not evaluable: %s" % (
                len(failed), ", ".join(sorted({row["task"] for row in failed}))))
            return 1
        scored = len([row for row in rows if row["verdict"] == "OK"])
        print("[OK  ] %d/%d tasks evaluable, %d excluded: %s" % (
            scored, len(rows), len(rows) - scored,
            ", ".join(sorted({row["verdict"] for row in rows
                              if row["verdict"] in EXCLUDED_VERDICTS}))))
        return 0

    tasks = tasks or list(DEFAULT_TASKS)
    unknown = [name for name in tasks if name not in names]
    if unknown:
        print("[FAIL] unknown task(s): %s" % unknown)
        return 2
    max_steps = max(1, int(round(args.max_sim_s / DT)))
    success_hold_steps = max(
        1, int(round(max(0.0, float(args.success_hold_ms)) / 1000.0 / DT)))
    if args.policy == "scripted":
        from task_scripted import IK_EVERY_STEPS, SPEED_M_S
        options = {"side": args.side,
                   "grasp_assist": not args.no_grasp_assist,
                   "speed_m_s": (SPEED_M_S if args.scripted_speed is None
                                 else args.scripted_speed),
                   "ik_every": (IK_EVERY_STEPS if args.scripted_ik_every is None
                                else args.scripted_ik_every),
                   "trace": args.scripted_trace}

    else:
        options = {"side": args.side, "camera_index": args.camera_index,
                   "camera_width": args.camera_width,
                   "camera_height": args.camera_height,
                   "camera_backend": args.camera_backend,
                   "input_npz": args.camera_input_npz,
                   "ffg": ffg,
                   "vr_ip": args.vr_ip, "vr_h5": args.vr_h5,
                   "telemetry_path": args.camera_telemetry,
                   "substeps": args.substeps, "calibrate_frames": args.calibrate_frames,
                   "arm_calibrate_mode": args.camera_arm_calibrate_mode,
                   "arm_map": args.arm_map, "preview": args.preview,
                   "hand_enabled": args.camera_hand == "on",
                   "hand_backend": args.hand_backend,
                   "hand_checkpoint": args.hand_checkpoint,
                   "hand_smoothing": args.hand_smoothing,
                   "hand_limit_mode": args.hand_limit_mode,
                   "pinch_correction": args.camera_pinch_correction == "on",
                   "table_clearance_m": max(
                       0.0, float(args.camera_table_clearance_mm)) / 1000.0,
                   "table_guard": bool(args.camera_table_guard),
                   "arm_force": max(1.0, float(args.camera_arm_force)),
                   "hand_force": max(1.0, float(args.camera_hand_force)),
                   "ik_mode": args.camera_ik_mode,
                   "ik_solver": args.camera_ik_solver,
                   "wrist_pose": args.camera_wrist_pose == "on",
                   "grasp_assist": args.camera_grasp_assist != "off",
                   "grasp_min_contacts": (
                       0 if args.camera_grasp_assist == "manual" else 2),
                   "grasp_pinch_threshold": (
                        0.15 if args.camera_grasp_assist == "manual" else 0.25),
                   "manual_grasp": args.camera_grasp_assist == "manual",
                   "target_speed_m_s": max(
                       0.0, float(args.camera_target_speed_mm_s)) / 1000.0,
                   "startup_hold_frames": max(
                       0, int(args.camera_startup_hold_frames)),
                   "startup_motion_m": max(
                       0.0, float(args.camera_startup_motion_mm)) / 1000.0,
                   "startup_orientation_deg": max(
                       0.0, float(args.camera_startup_orientation_deg)),
                   "startup_confirm_frames": max(
                       1, int(args.camera_startup_confirm_frames)),
                   "target_deadband_m": max(
                       0.0, float(args.camera_target_deadband_mm)) / 1000.0,
                   "mouse_setup": bool(args.setup_gui_mouse_picking),
                   # A mass=0 object cannot be dragged by PyBullet's GUI
                   # picking tool.  Manual demos must keep the objects dynamic
                   # while formal evaluation keeps the freeze/startup gate.
                   "freeze_objects": camera_objects_frozen(
                       args.camera_freeze_objects,
                       (args.allow_gui_mouse_picking
                        or args.setup_gui_mouse_picking))}

    reports = []
    for name in tasks:
        report = evaluate_task(args.robot, name, args.trials, args.policy,
                               actions_path=args.actions, max_steps=max_steps,
                               settle_steps=args.settle_steps,
                               scene=not args.no_scene, render=args.render,
                               policy_options=options,
                               max_wall_s=args.max_wall_s,
                               snapshot_dir=args.snapshot_dir,
                               event_snapshot_dir=args.event_snapshot_dir,
                               success_hold_steps=success_hold_steps,
                               stop_on_success=not args.demo_keep_open,
                               allow_gui_mouse_picking=(
                                   args.allow_gui_mouse_picking),
                               setup_gui_mouse_picking=(
                                   args.setup_gui_mouse_picking))
        reports.append(report)
        summary = report["summary"]
        print("[%s] %s/%s: %d/%d success, mean %s s" % (
            "OK  " if summary["successes"] or args.policy == "idle" else "FAIL",
            name, args.robot, summary["successes"], summary["trials"],
            summary["mean_completion_s"]), flush=True)
    target = Path(args.json) if args.json else (
        ROOT / "outputs" / "task_eval"
        / ("%s_%s_%d.json" % (args.robot, args.policy, len(tasks))))
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
               "criteria_invalid": CRITERIA_INVALID, "reports": reports}
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                      encoding="utf-8")
    print("report -> %s" % target)
    false_success = [report["meta"]["task"] for report in reports
                     if report["summary"]["successes"] and args.policy == "idle"]
    if false_success:
        print("[FAIL] idle policy already satisfies: %s" % false_success)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
