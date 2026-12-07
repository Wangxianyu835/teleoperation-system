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

### 现场数据入口

两次尝试以下命令均因 AVP 20 秒无数据而超时，退出码 `1`：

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
