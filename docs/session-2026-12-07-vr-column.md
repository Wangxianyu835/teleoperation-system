# 2026-12-07 VR 列现场记录

## 16:00 左右：修正 AVP 换轴中的竖直方向和手性

### 根因

`src/teleoperation/inputs/visionpro_frames.py` 把 AVP 的 OpenXR 坐标送入
`RealtimeArmBridge` 时，竖直分量没有从 AVP 的 Y-up 转成桥接层的 Y-down：

- Y-up AVP 的 `+Y` 被原样保留；桥接层的 `AxisMap` 随后执行
  `robot_z = -operator_y`，所以操作者抬手会得到机器人向下的目标。
- Z-up 和 Y-up 两张矩阵原来的行列式都是 `-1`，属于镜像变换；掌面三轴
  因此也会翻手性，和“手腕不跟转”同时出现。
- 该问题是位置映射上游的坐标约定错误，不是 `target.orientation` 没进 IK：
  最新报告里 `wrist_pose=true`、`orientation_scope=wrist`、G1 走
  `combined`，且可达目标的 `hand_frame_error` 曾低到 `0.36 / 1.31 deg`。
- `elbow_task` 保持关闭，没有改 7 自由度冗余策略。

### 改动

- `AVP_TO_MEDIAPIPE`：竖直行由 `+Z` 改为 `-Z`。
- `YUP_TO_MEDIAPIPE`：Y 由 `+1` 改为 `-1`。
- 两张矩阵现在都是行列式 `+1` 的真旋转；经默认 `AxisMap` 后，
  Z-up 的 AVP `+Z` 和 Y-up 的 AVP `+Y` 都会映到机器人 `+Z`。
- `tests/test_visionpro_frames.py` 新增两条回归：矩阵手性，以及两种口径
  “抬手”都映到机器人向上。

未改 MediaPipe、相机链路、`map_mode=posture`、腕姿态接线或 `elbow_task`。

### 命令与测试

```powershell
cd F:\simulation_platform
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
$py="E:\cache\envs\teleop-pin\python.exe"
& $py -m pytest tests\test_visionpro_frames.py tests\test_vr_runner.py -q
```

结果：`24 passed in 5.70s`，退出码 `0`。

修改前 checkpoint：`checkpoint-20261207-1538-vr-axis-up`。

### 录制回放冒烟

```powershell
& $py vr\run_vr_quickcheck.py --vr-h5 outputs\tmp_probe\fake_vr.h5 --task pickcube --robot g1 --seconds 5 --no-window
```

结果：退出码 `0`，数据链路完成 `61` 帧、`tracking=True`、
`joint_travel=2.104 rad`，报告为
`outputs/vr_quickcheck/vr_check_pickcube_20261207_154020.json`。

这份文件是 `synthetic=True` 的固定夹具，腕点没有现场三段动作，且缺少
真实肩部几何，所以 `wrist res=190.96 mm / IK residual=156.45 mm` 不能用于
判断本次修复优劣，只能证明换轴后 VR 回放入口仍能走通。

### 现场数据入口

15:36 左右两次尝试以下命令均因 AVP 20 秒无数据而超时，退出码 `1`：

```powershell
& $py -m teleoperation.inputs.visionpro_frames --ip 10.23.254.126 --frames 20
```

当前现场结果是“未验证”，不是“已修复”。头显 Tracking Streamer 执行
`Stop -> Start` 后，先跑上面的坐标命令，再跑：

```powershell
& $py vr\run_vr_quickcheck.py --vr-ip 10.23.254.126 --task pickcube --robot g1 --seconds 15
```

操作者只做伸手、屈肘、翻腕。验收看：

- 操作者抬手时 `last_arm_target_world[2]` 增大；
- `solution_rejected_frames` 明显低于 15:28 的 `162`；
- `last_arm_error_mm` 和 `solution_residual_mm` 明显低于 `171.33 / 105.08 mm`；
- 翻腕时 `hand_frame_error_deg` 持续下降，不退到位置-only；
- `hand% > 60`、`tracking=True`、`joint_travel_rad > 0.5`。

历史证据：

- `outputs/vr_quickcheck/vr_check_pickcube_20261207_152819.json`
- `outputs/tmp_probe/vr_tel_right.jsonl`

工作区开始时不干净：存在未跟踪目录 `.dsh-acl-recovery/`，本记录未处理。

## 15:44-15:47：恢复 AVP 后的现场验证

### 15:44 普通 quickcheck

AVP 已恢复数据流，自动识别为 Y-up。结果：

- `frames=300`、`hand%=90.0`、`tracking=True`、`joint_travel=2.1728 rad`
- 高抬手目标 `z=1.5291 m`，实际 `z=1.3335 m`
- `wrist res=198.17 mm`、`IK residual=236.69 mm`
- 300 帧中 `solution_rejected_frames=254`

报告：`outputs/vr_quickcheck/vr_check_pickcube_20261207_154347.json`。

这说明换轴修复让方向/手性判据正常，但高位出界仍未解决。

### 15:46 可达范围内逐帧遥测

同一链路录制 240 帧：

- 手有效 `183/240 = 76.25%`
- `wrist_task_mm` 中位 `12.25`、p90 `48.47`、最大 `125.81`
- `forearm_dir_error_deg` 中位 `3.58`、p90 `12.56`
- `solution_rejected_frames=2`
- `joint_travel=1.9447 rad`

报告/遥测：

- `outputs/vr_quickcheck/vr_axis_probe_20261207.json`
- `outputs/tmp_vr/vr_axis_probe_20261207_right.jsonl`

可达范围内手腕和屈肘已能跟随，前臂上下反向在现场未再出现。

### 15:47 高抬手逐帧遥测

本次 200 帧中只有 `33` 帧手有效，低于 `60%` 现场判据，因此不能作为
任务成败样本；但它完整复现了高位症状：

- 腕目标 `z=1.4286 m`，实际 `z=1.2545 m`
- `wrist res=181.84 mm`、`IK residual=184.60 mm`
- `solution_rejected_frames=152`
- 遥测末期 `shoulder_shift_mm=191.59`

前 26 帧操作者腕上移约 `0.34 m` 后，机器人目标从 `z=0.766 m` 升到
`z=1.371 m`，并且肩点相对加载位置漂移约 `0.19 m`。之后手部跟踪丢失，
AVP 的腕值保持不变，但目标继续被推高并连续被 IK 拒绝。

报告/遥测：

- `outputs/vr_quickcheck/vr_high_probe_20261207.json`
- `outputs/tmp_vr/vr_high_probe_20261207_right.jsonl`

### 剩余根因与边界

剩余根因在 `CameraPolicy`：

```text
posture 目标（机器人加载肩点 + 机器人自己的两段臂长）
    + current_shoulder - load_shoulder
```

第二项在 G1 抬手时会随 IK 改变肩链接位置，目标继续向上追，形成正反馈。
只保留固定加载肩点，目标最大高度就会受 G1 自身 `0.266 m` 可达半径约束。

但该行位于共用文件 `devtools/task_eval.py`，相机列也使用它。按照本轮
“VR 只改 `vr/` 与 `visionpro_frames.py`”的红线，这里没有继续修改。
下一步需要二选一：

1. 允许加一个仅 `source=vr` 生效的旁路，去除动态肩移；
2. 只改 `vr/` 的专用策略/入口，不触碰相机行为。

在手部丢失的 15:47 样本中，还必须处理 AVP 返回冻结腕值的问题；
当前 `tracking=True` 只表示流曾启动，不代表这一帧手仍在跟踪。
