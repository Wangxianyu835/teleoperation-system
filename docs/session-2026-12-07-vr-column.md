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

## 15:50：VR 高位目标改用固定肩锚点

### 根因

`CameraPolicy` 先由机器人加载时的肩锚点和自身连杆长度生成 `posture` 腕/肘
目标，随后又给目标加上 `current_shoulder - load_shoulder`。机器人抬手时
`upper` 链接本身会移动，于是目标每一帧都继续向上追。15:47 的高位样本中
观测肩移 `191.59 mm`，与腕目标高于实际约 `174 mm` 同量级。

### 改动

- `VisionProFrameSource.is_visionpro = True`：给共用策略一个明确的数据源标记。
- `devtools/task_eval.py::target_shoulder_shift()`：
  - VR：应用肩移为 `0`，腕/肘目标固定在机器人加载肩锚点；
  - 相机：继续使用原来的动态肩移，行为不变。
- 遥测同时记录：
  - `shoulder_shift_mm`：实际叠加到目标上的位移；
  - `observed_shoulder_shift_mm`：机器人肩链接实际移动量，仍可用于诊断。
- `tests/test_vr_runner.py` 新增 VR/相机两条分支测试。

修改前 checkpoint：`checkpoint-20261207-1549-vr-fixed-shoulder`。

### 静态验证

```powershell
cd F:\simulation_platform
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
$py="E:\cache\envs\teleop-pin\python.exe"
& $py -m pytest tests\test_visionpro_frames.py tests\test_vr_runner.py -q
```

结果：`26 passed in 5.62s`，退出码 `0`。

`py_compile` 退出码 `0`，`devtools/check_gbk_safe.py --strict` 退出码 `0`。

### 现场复测入口与状态

```powershell
& $py devtools\task_eval.py --task pickcube --robot g1 --policy camera --side right `
  --trials 1 --max-sim-s 10 --camera-hand-force 600 --hand-smoothing 0.50 `
  --camera-arm-calibrate-mode track --camera-startup-orientation-deg 15 `
  --camera-grasp-assist on --vr-ip 10.23.254.126 `
  --camera-telemetry outputs\tmp_vr\vr_fixed_shoulder_20261207.jsonl `
  --json outputs\vr_quickcheck\vr_fixed_shoulder_20261207.json --render
```

第一次复测时 AVP 再次 20 秒零帧，命令在建立数据源时退出 `1`，未生成
trial 报告。现场仍需在 Tracking Streamer `Stop -> Start` 后复跑。

验收目标：

- 高位静止时 `shoulder_shift_mm = 0`；
- `observed_shoulder_shift_mm` 仍能记录实际肩链接移动；
- 腕目标 z 不再超过约 `1.27 m`；
- `solution_rejected_frames` 从高位旧样本的 `152/200` 明显下降；
- 翻腕仍能跟随，且相机列测试与行为不变。

## 16:00：VR 三机器人空场景肘方向检查

新增 `vr/run_vr_arm_quickcheck.py`：场景里只有地面和三台机器人，没有任务物体；
同一份 AVP 右臂数据同时驱动 H1-2 / GR1-T2 / G1。窗口内颜色约定：

- 青色：VR 映射后的目标上臂/前臂；
- 黄色：机器人实际的上臂/前臂；
- 红色：目标肘点与实际肘点之间的偏差；
- 文字：`VR elbow` / `robot elbow`。

命令：

```powershell
cd F:\simulation_platform
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
$py="E:\cache\envs\teleop-pin\python.exe"
& $py vr\run_vr_arm_quickcheck.py --vr-ip 10.23.254.126 `
  --side right --seconds 30 `
  --report outputs\vr_arm_quickcheck\vr_arm_elbow_20261207.json
```

现场运行 138 帧，三台同时可见：

| 机器人 | 上臂方向误差 中位/p90 | 前臂方向误差 中位/p90 | 肘位置误差 中位/p90 |
|---|---:|---:|---:|
| H1-2 | 19.49 / 28.82 deg | 8.77 / 11.20 deg | 21.44 / 41.99 mm |
| GR1-T2 | 11.04 / 14.67 deg | 3.59 / 7.29 deg | 8.94 / 12.52 mm |
| G1 | 13.67 / 23.43 deg | 3.07 / 12.58 deg | 8.20 / 25.73 mm |

三台使用同一份 VR 目标，因此青色目标臂相同；黄色实际臂的差异直接说明每台
IK/关节限位的兑现程度不同。当前 GR1-T2 最接近目标，H1-2 偏差最大。

第一次同屏数据（上表）为了快速看画面，三台都走了“位置+姿态同解”。之后已把
工具改成和正式 VR 链路一致：

- H1-2 / GR1-T2：先解位置，再固定肩肘精修腕姿态；
- G1：位置+姿态同解。

第二次现场 91 帧的结果：

| 机器人 | 上臂方向误差 中位/p90 | 前臂方向误差 中位/p90 | 肘位置误差 中位/p90 |
|---|---:|---:|---:|
| H1-2 | 28.39 / 34.00 deg | 8.89 / 12.33 deg | 40.69 / 55.77 mm |
| GR1-T2 | 15.31 / 19.04 deg | 5.70 / 8.03 deg | 10.85 / 13.64 mm |
| G1 | 37.61 / 45.48 deg | 5.45 / 10.30 deg | 20.26 / 27.36 mm |

这确认用户看到的是实际 IK 兑现差异，不是两条线画错：同一份青色目标下，
GR1-T2 最接近，G1 和 H1-2 的上臂方向明显偏配。报告增加每台
`posture` 段，便于继续定位肩/肘行程与关节限位。

第二次报告：
`outputs/vr_arm_quickcheck/vr_arm_elbow_production_20261207.json`

报告：`outputs/vr_arm_quickcheck/vr_arm_elbow_20261207.json`

### 16:05：修正“VR 目标上臂”的画线起点

第一次画线把青色上臂从**机器人加载时的肩锚点**画到 VR 目标肘点，但机器人
实际肩链接在运动后会平移，于是同一个肩点位移被重复计入方向误差，画面看起来
比真实差异大。

现在青色上臂改为从**机器人当前肩点**指向 VR 目标肘点；方向误差也按这两个
实际可见端点计算。静姿约 90 度屈肘保持 60 帧后：

| 机器人 | 上臂方向误差 中位/p90 | 前臂方向误差 中位/p90 | 肘位置误差 中位/p90 |
|---|---:|---:|---:|
| H1-2 | 5.76 / 7.79 deg | 9.16 / 11.88 deg | 22.42 / 29.05 mm |
| GR1-T2 | 2.79 / 3.40 deg | 3.60 / 3.95 deg | 9.23 / 10.63 mm |
| G1 | 4.14 / 4.81 deg | 2.91 / 3.29 deg | 8.00 / 9.75 mm |

结论：

- 上臂方向本身已经基本对齐，之前 20-40 度的大偏差主要是可视化起点错了；
- H1-2 剩余约 22 mm 的肘位置误差最大，属于 IK/关节限位兑现问题；
- 三台前臂方向中位误差均小于 10 度。

报告：`outputs/vr_arm_quickcheck/vr_arm_elbow_static_v2_20261207.json`

## 16:10：抬臂幅度回归与论文链路对照

### 现场回归

用户报告“最初右臂可以抬，现在基本不动”。用同一抬臂动作对照：

| 版本 | 目标腕 z 行程 | 实际腕 z 行程 | IK 拒绝 |
|---|---:|---:|---:|
| 最初 `a599c5f` | 342.7 mm | 304.6 mm | 0 |
| 固定肩移版本 | 183.3 mm | 179.8 mm | 0 |
| 回退动态肩移后 | 273.6 mm | 270.3 mm | 0 |

直接根因是 15:50 的“VR 强制固定肩锚点”：它消除了高位反馈，但同时把
正常抬臂的竖直幅度砍掉约一半。该行为已回退，`target_shoulder_shift()`
重新使用当前肩链接相对加载锚点的位移；高位越界问题因此重新成为未解决项，
不能沿用之前“高位已修复”的结论。

新三机器人工具另有一个独立问题：直臂抬高手掌 25 点丢失时，
`next_frame()` 返回 `None`，工具错误地跳过了整帧；现在只要腕/臂数据仍在
就继续驱动，手点只用于腕姿态。

### 原论文源码核对

- `tv_wrapper_g1.py::get_data()` 输出的是腕 4x4 位姿：转机器人坐标、
  减去头显平移、再加机器人基座偏移。
- `tv_ik_g1.py::TV_IK.ik_fun()` 只调用
  `G1_ArmIK.solve_ik(left_wrist, right_wrist)`。
- `G1_ArmIK.solve_ik()` 的目标是腕位置 + 腕旋转、平滑项和正则项；
  没有肘位置任务。
- H1-2 / GR1-T2 的 `tv_ik_*` 使用 PINK `FrameTask`，同样只设腕目标，
  `PostureTask` 只做零空间参考。

因此正式 VR 链路现在设置为：

- `source_uses_wrist_only_ik()` 对 AVP 返回 `True`；
- `elbow_target_used=False`；
- 操作者肘弯不再作为 VR IK 的 posture 目标；
- 腕姿态仍由 `hand_frame` 进入 IK。

这与原论文的“腕驱动、肘由 IK 解”一致。当前仍未完全等同论文的部分是：
腕位置仍由本地 `posture` 映射生成，而不是原版“头显相对绝对腕位姿 + 基座偏移
+ 臂长缩放”。下一步若仍需要幅度/方向修正，应替换这一位置源。

## 16:20：成熟开源项目对照

查了以下两个直接相关的成熟项目：

- Unitree 官方 [`unitreerobotics/xr_teleoperate`](https://github.com/unitreerobotics/xr_teleoperate)
  （1752 stars）：主循环读取 `tele_data.left_wrist_pose/right_wrist_pose`，
  只调用 `arm_ik.solve_ik(left_wrist_pose, right_wrist_pose, current_q, current_dq)`，
  再写关节；没有操作者肘点任务。
- Unitree 官方 [`unitreerobotics/televuer`](https://github.com/unitreerobotics/televuer)：
  `T_ROBOT_OPENXR` 做全 4x4 相似变换，按头显 yaw 对齐腕位姿，再减头显平移，
  加腰点偏移（G1 `+0.15 m x / +0.45 m z`，H1-2 `+0.20 / +0.45`）。
- [`OpenTeleVision/TeleVision`](https://github.com/OpenTeleVision/TeleVision)
  （1321 stars）：同样使用 `grd_yup2grd_zup` 和腕 4x4，不把操作者肘节点作为任务。

据此补了两处：

1. 论文式检查模式现在通过 `streamer.get_latest()["head"]` 获取头显 4x4。
   正式默认链路仍保留用户已验证能抬手的合成肩肘几何，不把该 head 接入默认路径。
2. 新增 `paper_wrist_position()`：直接按 televuer 的
   “OpenXR→机器人坐标、头显 yaw、腰点偏移”生成绝对腕位置。
   三机器人检查工具新增 `--target-mode paper`，可在不改正式任务默认值前 A/B。

单元测试覆盖 Y-up 下的坐标变换和腰点偏移。

### A/B 结果与边界

绝对腕位置第一版直接套用 televuer 的 waist 偏移，三台都严重不可达；
说明原版 waist 原点与当前 PyBullet URDF 的机器人基座原点并不一致。
随后加入一次 `cal=ok` 中性对齐：

```text
target = robot_neutral_wrist + (paper_wrist_now - paper_wrist_neutral)
```

现场仍得到 G1 腕残差中位约 360 mm、H1-2 约 445 mm，因此该模式不能设为
正式默认值。它保留在 `vr/run_vr_arm_quickcheck.py --target-mode paper`
作为后续 A/B。

正式任务入口当前保持：

- 用户已验证能抬手的合成肩肘几何；
- 动态肩移（回退固定肩锚点后的版本）；
- VR 腕-only IK，不发送操作者肘任务。

论文式绝对腕位置的剩余问题必须先把 televuer/Unitree waist 坐标与
本项目 PyBullet 基座坐标严格对齐，不能直接使用固定 `0.45 m` 偏移冒充完成。

## 16:34：撤销下游改动，恢复“只替换输入源”的架构

上一轮已经偏离边界：VR 与 MediaPipe 只应替换帧源，桥接、肘目标、姿态、
IK 和限速必须完全相同。为此：

- `devtools/task_eval.py` 已完整恢复到 `a599c5f`；
- 固定肩移、VR wrist-only IK 等下游实验全部撤销；
- 相机与 VR 现在走同一个 `CameraPolicy`；
- VR 仍只通过 `VisionProFrameSource.next_frame()/arms()` 提供输入。

保留的 VR 侧内容：

- 坐标约定与手性测试；
- 三机器人空场景诊断工具；
- `--target-mode paper` 独立 A/B；
- 实时/回放帧源适配及测试。

这一步后的测试：

```text
pytest tests/test_visionpro_frames.py tests/test_vr_runner.py -q
27 passed
```

正式 G1 回归窗口因 Tracking Streamer 再次停流，20 秒无数据，未形成新的
trial 报告。当前结论只以代码边界和单元测试为准，等待下一次现场直臂上举验证。

### 默认同路径现场验证

恢复 `task_eval.py = a599c5f` 后重跑默认 G1/right/pickcube：

```text
frames                  240
hand valid              87.5%
target wrist z span     306.6 mm
actual wrist z span     357.0 mm
last wrist residual     32.09 mm
last IK residual        31.39 mm
solution rejected       0
joint travel            1.9722 rad
```

报告/遥测：

- `outputs/vr_quickcheck/vr_shared_path_20261207.json`
- `outputs/tmp_vr/vr_shared_path_20261207_right.jsonl`

这证明默认正式入口已重新跟随右臂上举；“完全不动”的回归已消除。
本次没有完成 pickcube 是动作测试本身没有执行抓取，不代表手臂链路失败。

### 真实肘节点接入失败并回退

尝试把 AVP `right_arm[-1]` 当真实肘节点优先使用时，现场目标升到
`z≈1.50 m`，超过 G1 可达范围，168 帧 IK 被拒，机械臂停在腕限位高处。
该分支已立即移除，恢复用户验证过能升降的合成肩肘输入。

复测单元测试：

```text
pytest tests/test_visionpro_frames.py tests/test_vr_runner.py -q
27 passed
```

恢复时 checkpoint：`checkpoint-20261207-1641-before-vr-real-elbow`。

## 16:46：默认路径抬臂/翻腕复测

恢复共享 MediaPipe 路径后，现场完成一次 15 秒直臂上举 + 胸前翻腕：

```text
frames               300
hand valid           68.3%
target wrist z span  309.9 mm
actual wrist z span  363.0 mm
wrist residual       6.89 mm
IK residual          6.88 mm
solution rejected    0
shoulder travel      111.95 deg
elbow travel span    343.31 mm
wrist roll travel    80.7 deg
wrist pitch travel   106.0 deg
wrist yaw travel     51.0 deg
```

这证明默认入口的手臂升降已恢复，腕关节也确实收到了旋转输入。视觉上仍存在
掌面翻转方向不匹配，单独用诊断工具做 `hand_roll=0` A/B：

```text
三个机器人的 wrist position error median: 2.58 / 3.82 / 4.04 mm
```

即位置/旋转目标已经到达腕部，剩余问题集中在“操作者掌面轴到机器人可见手掌轴”
的符号或轴向约定，而不是手臂 IK。

### 单 G1 近景翻腕 A/B

为看清翻腕方向，三机器人工具增加：

- `--robot g1`：只加载一台并自动拉近视角；
- 青色/黄色掌面三轴：目标与实际；
- `--hand-roll 0|180`：只切换掌面滚转符号。

分别运行 12 秒纯翻腕：

- `outputs/vr_arm_quickcheck/vr_wrist_g1_roll180_20261207.json`
- `outputs/vr_arm_quickcheck/vr_wrist_g1_roll0_20261207.json`

两组腕位置误差都只有约 `0–6 mm`，说明腕目标在物理上被准确兑现；需要根据
现场青/黄掌面轴是否同向，决定最终 `hand_roll` 符号。

### 直接腕旋转接入

原始 AVP 采样确认输入并非静止：一次翻腕中 `right_wrist` 旋转变化最高约
`70°`，25 点掌面法向变化约 `28°`。此前 G1 的 `hand_frame_error` 为 0
是因为手点窗口未就绪时没有姿态目标，而不是输入没有转动。

现在输入源新增：

- `paper_wrist_rotation()`：`OpenXR wrist 4x4 -> Unitree wrist-link rotation`；
- `VisionProFrameSource.wrist_orientation()`：输出 xyzw 四元数；
- 正式 `CameraPolicy` 在 VR 源提供该四元数时优先直接送入 IK；
- 报告记录 `direct_wrist_orientation`。

现场默认 G1 结果：

```text
direct_wrist_orientation = True
right_wrist_roll travel   = 145.6 deg
right_wrist_pitch travel  = 185.0 deg
right_wrist_yaw travel    = 101.3 deg
solution rejected         = 1 frame
```

因此“AVP 没给旋转”和“G1 腕关节没收到旋转”都已排除。若可视手掌仍不翻转，
下一步只检查 G1 手部可视网格和 `hand_frame_local` mount，不再改输入或 IK。

### 腕旋转改为中性相对量

现场观察进一步发现：绝对腕旋转会让 G1 先折约 90 度，再叠加操作者翻腕。
原因是 AVP/Unitree 初始腕约定与当前 PyBullet G1 加载姿态不同，不能直接发送
绝对腕旋转。

现在 `VisionProFrameSource.wrist_orientation()` 在首帧记录 AVP 腕姿态零点，
输出：

```text
R_relative = R_avp_neutral^T @ R_avp_now
```

`CameraPolicy` 用 `orientation_frame="neutral"` 把它乘到 G1 自己的中性腕姿态上。

现场 12 秒纯翻腕结果：

```text
direct_wrist_orientation = True
wrist roll travel        = 61.0 deg
wrist pitch travel       = 109.3 deg
wrist yaw travel         = 108.2 deg
solution rejected        = 2 frames
```

相比绝对腕姿态，roll 不再直接顶到 `±1.972 rad` 限位；现场是否消除“先折 90 度”
还需操作者确认。

### 旋转轴共轭修正

现场反馈相对腕旋转仍绕“垂直于小臂”的轴。根因是局部相对旋转右乘到了机器人
中性姿态：

```text
错误：R_robot = R_robot_neutral * (R_neutral^T R_now)
```

操作者局部腕轴和 G1 局部腕轴并不相同。改为先在共同机器人基坐标系中计算变化，
再左乘机器人中性姿态：

```text
delta_base = R_now R_neutral^T
R_target   = delta_base R_robot_neutral
```

现场 12 秒翻腕：

```text
direct_wrist_orientation = True
wrist roll travel        = 89.3 deg
wrist pitch travel       = 72.3 deg
wrist yaw travel         = 130.8 deg
```

三轴都产生运动，且未出现之前绝对姿态的固定 90 度折叠；最终“是否绕小臂轴”
以操作者现场观察为准。

验证：

- `pytest tests/test_visionpro_frames.py tests/test_vr_runner.py -q`
  -> `27 passed in 5.47s`
- `py_compile` 退出码 `0`
- `devtools/check_gbk_safe.py --strict` 退出码 `0`

## 19:48：恢复“只替换输入”的 MediaPipe 共用路径

现场确认手腕仍会反向，继续在 IK/关节层补符号不符合项目边界。根因是 VR 输入
契约没有完全等同于 MediaPipe：

- MediaPipe 输入是 21 点 world 手，腕姿态由 `RealtimeArmBridge` 的掌面基计算；
- AVP 输入是 25 个关节 `4x4` 变换，之前又额外把 `right_wrist` 矩阵直接送进
  `CameraPolicy`，绕过了共用掌面姿态路径；
- AVP 与 MediaPipe 的腕矩阵原点、轴方向及左右手手性不同，因此同一动作会多出
  一层符号差。

本轮只改数据适配：

- `AVP 25x4x4 -> 21 点 world` 继续由 `_hand_points_raw()` 完成；
- 删除 `VisionProFrameSource.wrist_orientation()` 和
  `CameraPolicy` 的 VR 专用直传分支；
- VR 现在重新和 MediaPipe 一样，从 `world_right`/`world_left` 21 点经
  `RealtimeArmBridge.hand_frame_target()` 进入原腕姿态与 IK 链路；
- 新增测试锁定 `AVP25_TO_MEDIAPIPE21`、坐标轴变换和 21 点中心化口径。

验证：

```text
pytest tests/test_visionpro_frames.py tests/test_vr_runner.py -q
28 passed
py_compile exit=0
git diff --check exit=0
```

现场验证第一次尝试在 30 秒内未收到 AVP 帧，未生成报告，不计成功或失败。
重新启动 Tracking Streamer 后完成 15 秒 G1 右手复测：

```text
frames                  300
hand valid              270 / 300 = 90%
tracking                True
last wrist residual     17.91 mm
IK residual             10.55 mm
solution rejected       1 frame
wrist task error        median 3.86 mm, p90 28.21 mm
hand frame error        4.69 deg
shoulder travel         113.72 deg
wrist joint travel      roll 71.86 / pitch 95.86 / yaw 98.56 deg
wrist step p95          roll 3.72 / pitch 4.90 / yaw 7.31 deg
```

这证明只做 AVP 25 点变换并复用 MediaPipe 掌面姿态链路时，数据已经能够驱动
G1 腕部三个关节，且位置与掌面目标都在毫米级/数度级兑现。没有直传腕矩阵，
也没有 VR 专用 IK 分支。

报告与遥测：

- `outputs/vr_quickcheck/vr_shared_input_20261207.json`
- `outputs/tmp_vr/vr_shared_input_20261207_right.jsonl`

## 20:10：手部骨架零填充与腕滚转定位

原始 `avp_stream.get_latest()` 检查结果：

```text
right_fingers shape        (25, 4, 4)
non-zero translations      0 / 25
valid rotation matrices    1 / 25
right_arm shape            (27, 4, 4)
arm translation variation  0
right_wrist                valid
right_wrist_roll           valid continuous scalar
```

当前 Tracking Streamer 只可靠发送头显、腕位姿和腕滚转；手指与肘部的
25/27 关节骨架是零填充。旧代码把全零 `right_arm[-1]` 当成真实肘点，导致手臂
几何被错误固定到下方。

本轮输入适配修正：

- 全零手指矩阵判为“手骨架缺失”，不再构造退化掌面；
- 全零或距离腕点不在 8–60 cm 的肘点判废，改用肩/腕合成臂；
- 仅在手骨架缺失且 `wrist_roll` 有效时，用前臂方向和腕滚转构造 21 点掌面，
  并标记 `hand_geometry_source=avp_wrist_roll`；
- 腕滚转使用首帧零点后的相对值；
- VR 使用桥接层已有的相对掌面姿态路径，不绕过 MediaPipe 的
  `relative_palm_wrist_rotation`。

最新 G1 现场试验：

```text
frames                240
hand valid            210 / 240
tracking              True
IK rejected           0 frames
wrist roll travel     76.25 deg
wrist roll at limit   0 frames
wrist pitch travel    57.80 deg
wrist yaw travel      30.65 deg
operator palm motion  relative rotation max 38.69 deg
robot palm motion     relative rotation max 39.89 deg
upper direction err   median 4.73 deg, p90 16.01 deg
forearm direction err median 3.37 deg, p90 13.71 deg
```

腕关节已收到并执行滚转，未再卡在 `-1.972 rad` 限位。相对姿态路径下报告的
`hand_frame_error` 比较的是未采用的绝对掌框，不能作为本轮腕跟踪误差。

剩余阻塞在上游数据：没有非零手指/前臂骨架，就无法恢复真实肘位置和手掌
形状；继续修改 IK 只能拟合合成的向下肘。

报告与遥测：

- `outputs/vr_quickcheck/vr_relative_palm_20261207.json`
- `outputs/tmp_vr/vr_relative_palm_20261207_right.jsonl`

## 20:32：改用官方 world 骨架

在 Tracking Streamer 中进入沉浸模式后，底层 protobuf 复测显示右手 27 个关节
全部有效；随后 `avp_stream.get_latest().right` 也返回 27 个 world 矩阵，其中
25 个关节原点不重合，`forearmArm` 有效。此前判断“App 只发送腕”是手尚未进入
tracking 状态时的读数，不能当成稳定结论。

真正的问题是项目读取了错误字段：

- `right_fingers` / `right_arm` 是腕局部坐标，不是 MediaPipe world 坐标；
- 旧代码把 `right_arm[-1]` 的局部平移直接当世界肘点；
- 官方推荐字段是 `TrackingData.right` / `TrackingData.left`。

输入适配现在改为：

- `VisionProInput` 优先从 `latest.right/left[:25]` 生成 21 点 world 手；
- `_elbow_position()` 优先读取 world skeleton 的 index 26 `forearmArm`；
- 只有 world skeleton 不可用时，才回退到 wrist-roll 合成掌面和合成肘。

最新 G1、真实 world 骨架 + 标定相对掌面姿态现场结果：

```text
frames                    240
hand valid                210 / 240 = 87.5%
tracking                  True
IK rejected               1 frame
wrist task error          median 8.90 mm, p90 16.70 mm
upper direction error     median 2.70 deg, p90 9.16 deg
forearm direction error   median 3.18 deg, p90 6.29 deg
wrist roll travel         176.65 deg
wrist roll at limit       0 frames
wrist pitch travel        77.82 deg
wrist yaw travel          65.79 deg
operator palm extent      90.68 deg
robot palm extent         94.59 deg
```

这证明腕关节不再卡死，手臂位置、上臂和前臂方向也都由真实 AVP 骨架驱动。
`pickcube` 本 trial 未成功，因为该 12 秒验证只做手臂/腕动作，不能据此评价
抓取任务。

报告与遥测：

- `outputs/vr_quickcheck/vr_real_relative_palm_20261207.json`
- `outputs/tmp_vr/vr_real_relative_palm_20261207_right.jsonl`

## 20:39：VR 目标按机器人自身臂长限幅

30 秒长测复现了高位冻结：首次抬腕目标达到 `z=1.497 m` 后，G1 实际腕停在
`z=1.299 m`，随后 525 帧均因 IK 残差超过 100 mm 被拒绝。该目标的半径超过
G1 由当前肩、肘、腕 FK 实测出的约 0.25 m 可达范围。

修复只作用于 VR：

- 用当前 `arm_points()` 实测上臂 + 前臂长度；
- 将腕目标限制在肩点周围 `0.97 * (upper + fore)` 的球面内；
- 记录 `vr_reach_limited` 与 `vr_reach_limit_m`；
- `elbow_task=False` 时不再把 posture 的肘点误传给 IK，肘由 IK 自行选择；
- 手臂姿态仍使用真实 AVP world skeleton。

修复后的 30 秒 G1 长测：

```text
frames                    600
hand valid                570 / 600 = 95%
tracking                  True
IK rejected               0 frames
wrist task error          median 11.54 mm, p90 26.90 mm
IK residual               median 11.84 mm, p95 35.09 mm
target z range            0.763-0.915 m
reach clamp active         204 frames
wrist roll travel         190.00 deg
wrist pitch travel        217.99 deg
wrist yaw travel          195.21 deg
```

高位目标不再把机器人锁死。报告中绝对 `hand_frame_error` 仍比较高，是因为该
指标比较的是 `hand_base` 绝对掌框，而 VR 实际使用
`relative_palm_wrist_rotation`；不能用它判断本路径的腕跟踪。

报告与遥测：

- `outputs/vr_quickcheck/vr_reach_clamp_30s_20261207.json`
- `outputs/tmp_vr/vr_reach_clamp_30s_20261207_right.jsonl`

## 23:44：恢复正式隐藏场景、实时响应与腕姿态

### 根因

此前要求回退时，工作区被恢复成了 `9dc51fd` 的纯提交版本。该版本与用户
指定的正式入口相比少了两部分：

- `task_eval.py` 没有 VR 专用的滤波关闭和 `--hide-task-scene`，现场只能改用
  控制循环不同的独立空场景工具；
- 该回退同时带回了固定 4 个子步的物理推进，实际物理时间约为墙钟的 1/5，
  并重新启用了相机用的抖动/腕姿态限速。

因此现场表现为反应慢、翻腕被吃掉。后续只恢复这两部分，没有恢复
`+90/-90/+120` 腕偏置、AVP 腕矩阵覆盖 21 点或操作者肘任务。

### 改动

- 正式 `task_eval.py` 在 VR 源下关闭相机低通和腕姿态速率/单帧限幅；
- 新增 `--hide-task-scene`，仅隐藏桌子、任务物体与目标的显示，物理和控制
  链路保持原样；
- 空场景工具的物理子步按实际帧间隔换算，腕关节限幅默认关闭；
- VR 腕姿态继续使用 `bridge.orientation_target()` 和
  `orientation_frame="neutral"`。

### 现场命令

```powershell
& $py devtools\task_eval.py `
  --robot g1 --task pickcube --trials 1 --policy camera --side right `
  --vr-ip 172.20.10.10 --render --hide-task-scene `
  --camera-telemetry outputs\tmp_vr\vr_formal_hidden_restored_20261207.jsonl `
  --json outputs\vr_quickcheck\vr_formal_hidden_restored_20261207.json `
  --max-wall-s 120 --demo-keep-open
```

### 验证

```text
pytest tests/test_visionpro_frames.py tests/test_vr_runner.py -q
32 passed
py_compile devtools/task_eval.py vr/run_vr_arm_quickcheck.py
exit 0
```

现场 178 帧遥测：

```text
wrist position error   median 7.47 mm, p90 42.53 mm, max 70.67 mm
wrist roll travel      184.00 deg
wrist pitch travel      55.59 deg
wrist yaw travel        60.33 deg
last wrist error        27.34 mm
```

操作者现场确认这一版的响应和翻腕恢复。该轮只验证手臂/腕遥操作，没有完成
`pickcube`；关闭 PyBullet 后主循环因物理服务器已断开而退出 1，因此没有生成
最终任务 JSON，不能据此声明任务成功。

遥测：

- `outputs/tmp_vr/vr_formal_hidden_restored_20261207_right.jsonl`

## 2026-12-08 00:12-00:30：G1 手位置/朝向修正（现场确认有效）

### 用户现场报障

- 第一处（00:10）：小臂水平放胸前时，机器人**小臂竖直向下**，手也朝下；横向
  抬臂时大臂/小臂能抬起，但手不在小臂这条线上。
- 第二处（00:20）：第一处修复后“已经能把手臂放到胸前了”，但小臂水平时
  **手掌竖直向下，不能和小臂保持同轴**。

### 根因 1（输入映射层，不是 IK / hand_mount）

`src/teleoperation/inputs/visionpro_frames.py` 的 `head_matrix = _head_frame(observation)`
没有把实时 streamer 传进去；实时 `observation.metadata` 里没有 `head_transform`，
所以 `head_matrix` 恒为 `None`：
`shoulder=None` → `elif wrist is not None and shoulder is not None` 这一支不走 →
每帧都退化成 `_synthetic_arm(head + SHOULDER_FROM_HEAD_M, wrist)`。后果：

- AVP world skeleton 的真实肘点（index 26，实测离腕约 0.23 m）被丢掉，前臂方向
  变成“头显估肩→腕”的合成直线；
- 回退常量 `SHOULDER_FROM_HEAD_M=[0,-0.20,0.05]` 是 Y-down 口径，`-0.20` 等于
  把肩点放到**头顶上方 20 cm**（实测 `|fallback_shoulder - elbow|` 中位 0.76 m，
  而真实上臂约 0.28 m）。

用正式基线的 796 帧遥测反推指令链：**795/795 帧机器人大臂和前臂目标都朝下**
（大臂 z 分量中位 −0.66；前臂 −0.76；556/795 帧前臂 z<−0.7；朝上的帧 0 帧）。
这与“小臂竖直向下”完全一致。

### 改动 1（已提交 `e3de8b8`）

`head_matrix = _head_frame(observation, self._streamer)`。实时头显 4x4 进入
`_shoulder_from_head`，VR 现在和 MediaPipe 一样给出三点：
（头显估肩、真实 AVP 肘、真实 AVP 腕）。

修复后同一份现场数据：

```text
operator upper arm    median 0.2536 m  (之前恒 0.2600 合成)
operator forearm      median 0.2400 m
elbow bend angle      median 59.2 deg   range 3.7..171.9 deg
commanded forearm z   median -0.05      range -1.00..0.96
forearm down frames   40/945 (之前 556/795)
wrist target z        median 1.010 m    range 0.742..1.369 m
```

现场确认：修复后“已经能把手臂放到我的胸前了”。

### 根因 2（VR 专用姿态分支绕过了 MediaPipe 的绝对掌面路径）

`devtools/task_eval.py::CameraPolicy` 里 VR 走的是专用分支：

```text
vr_relative_palm = source.is_visionpro
orientation = bridge.orientation_target()      # 中性相对腕姿态
orientation_frame = "neutral"
```

`orientation_frame="neutral"` 把腕锁在机器人**加载时的世界朝向**；前臂转到水平时，
腕反而反向补偿以保持世界朝向，所以手掌仍竖直向下，不能和小臂同轴（§8.26.1 同一
机制）。相机/MediaPipe 走的是 `adapter.hand_target_orientation(hand_frame)` 绝对
可见掌面路径，因此同一个 21 点掌面数据在相机上对、在 VR 上不对。

### 改动 2（已提交 `51565d3`）

VR 与相机统一：只要 `hand_frame` 可用，就用
`hand_target_orientation(hand_frame, source="base")`；`hand_orientation_in_first_pass`
不再按 `vr_relative_palm` 区分（相机侧逻辑逐字不变，`vr_relative_palm` 只在 VR
分支用过）。

修复后现场数据（946 帧，右侧）：

```text
H_sol = H_tgt * R (static)     ~1.80 deg      (之前 99.39 deg)
per-column target/solved       fingers 0.88 / thumb 1.30 / normal 1.11 deg
visible fingers vs forearm     median 5.7 deg, 81.1% frames < 20 deg
hand_frame_error_deg           median 4.2 deg, last frame 1.28 deg
solution_residual_mm           median 14.25, p90 53.74
wrist roll                     range -1.972..+0.850 rad, 117/931 frames at limit
shoulder travel                224.19 deg; elbow span 382.42 mm
```

现场确认：“现在的效果非常好！”

### 现场命令（正式入口）

```powershell
cd F:\simulation_platform
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
$py="E:\cache\envs\teleop-pin\python.exe"
& $py devtools\task_eval.py --robot g1 --task pickcube --trials 1 `
  --policy camera --side right --vr-ip 172.20.10.10 --render --hide-task-scene `
  --camera-telemetry outputs\tmp_vr\vr_abs_palm.jsonl `
  --json outputs\vr_quickcheck\vr_abs_palm.json `
  --max-wall-s 90 --demo-keep-open
```

### 遥测与报告（VR 独立命名）

- 第一处修复前基线：`outputs/tmp_vr/vr_current_right.jsonl`
- 第一处修复后：`outputs/tmp_vr/vr_after_headfix_right.jsonl`
- 第二处修复后（最终现场确认）：`outputs/tmp_vr/vr_abs_palm_right.jsonl`
- 报告：`outputs/vr_quickcheck/vr_abs_palm.json`
- 控制台：`outputs/tmp_vr/vr_abs_palm_console.log`

### 测试

```text
pytest tests/test_visionpro_frames.py tests/test_vr_runner.py -q
32 passed
py_compile src/teleoperation/inputs/visionpro_frames.py  exit 0
git diff --check                                        exit 0

pytest tests -q
796 passed, 5 skipped, 563 subtests passed
5 failed: tests/test_robot_command_recording.py
```

那 5 个失败是既有环境限制：该用例用 `python -E -s runtime_environment.py -c ...`
起子进程，`-E -s` 去掉了 `PYTHONPATH`，本机 `h5py` 只在
`E:\python3.11.7\Lib\site-packages` 里，子进程报 `ModuleNotFoundError: h5py`，
与本次 VR 改动无关。

### 边界与如实声明

- 本轮只完成 **遥操作验证**：手臂三点、肘弯、掌面朝向已现场确认；`pickcube`
  本 trial 仍是 `success=false`（90 s 到墙钟上限，没有完成抓取），**不能写成
  “pickcube 已成功”**。
- 关闭 PyBullet 后主循环退出 1 是物理服务器断开，不是遥操作失败。
- 腕 `roll` 有 117/931 帧贴到 `-1.972 rad` 下限；这是 G1 腕行程的物理上限，
  不是映射又翻号。若后续需要更大的掌心朝向范围，要单独评估，不要用世界轴固定
  角度补偿糊过去。
- 回退点：改动前 `checkpoint-20261208-0012-before-vr-live-head-frame`、
  `checkpoint-20261208-0026-before-vr-absolute-palm`；现场确认后的 good tag
  `checkpoint-20261208-0030-vr-arm-and-palm-aligned-good`。

## 2026-12-08 00:30-00:55：VR 3×30 免参数任务入口

### 目标

把 `devtools/task_entries` 的 MediaPipe 3×30 直接运行入口镜像到 VR：任务清单、
侧别、抓取策略、判据、抓取逻辑、报告/图库目录全部沿用相机列，只把数据源换成
`--source vr`，**参数与 MediaPipe 列逐项相同**。

### 新增/改动

| 文件 | 内容 |
|---|---|
| `devtools/task_entries/vr_task_NN_*.py` × 30 | 默认 G1，免参数直接运行 |
| `devtools/task_entries/vr_h1_2_task_NN_*.py` × 30 | H1-2 |
| `devtools/task_entries/vr_gr1_t2_task_NN_*.py` × 30 | GR1-T2 |
| `devtools/task_entries/run_vr_NN_*.cmd` × 30 | Windows 双击（默认 G1） |
| `devtools/run_vr_task.ps1` | 中央入口：`-TaskNumber`、`-Robot`、`-VrIp`、`-VrH5`、`-Force` |
| `devtools/vr30_config.json` | 一处改 IP / 默认机器人 |
| `devtools/task_entries/README-vr-30-tasks.md` | 现场使用说明 |
| `devtools/task_entries/_entry_common.py` | `run_vr` / `run_vr_h1_2` / `run_vr_gr1_t2` |
| `src/teleoperation/inputs/visionpro.py` | 回放补 `head_transform` 与世界系肘点 |
| `devtools/task_eval.py` | VR 报告 `source` 不再误写成 `mediapipe_pose` |
| `tests/test_vr_runner.py` | 新增 4 条入口回归 |

入口默认机器人是 **G1**（VR 现场验证机型）；`vr_h1_2_*` / `vr_gr1_t2_*` 覆盖另外两台。
IP 读取顺序：`VR_H5`（回放）→ `VR_IP` → `vr30_config.json` → `172.20.10.10`。

### 验证

```text
# 1) 直接运行入口（回放，无头显）
$env:VR_H5="...\outputs\tmp_probe\fake_vr.h5"
& $py devtools\task_entries\vr_task_01_pushcube.py
-> === TASK 01 COMPLETE: failed ===   exit 0
-> vision_01_pushcube.json / telemetry_01_pushcube_right.jsonl / _state/.done
-> trial.source = "visionpro"（修复前误写 mediapipe_pose）

# 2) 中央 PowerShell 入口
powershell -File devtools\run_vr_task.ps1 -TaskNumber 2 -VrH5 ...\fake_vr.h5 -Force
-> === TASK 02 COMPLETE: failed ===   exit 0

# 3) 批量入口
& $py vr\run_vr_all.py --vr-h5 ...\fake_vr.h5 --robots g1 --tasks 3 --force --headless
-> === TASK 03 COMPLETE: failed === + 汇总表，exit 0

# 4) 任务/抓取链路（G1，无头显，脚本策略）
& $py devtools\task_eval.py --task pushcube --robot g1 --policy scripted --trials 1
-> [OK] pushcube/g1 trial 0: success at 5.09 s
```

`g1 + pickcube + scripted` 失败在 `grasp MISSED cube: hand gap 0.112 m > tol 0.100 m`：
脚本航点是按 H1-2 臂长调的，G1 手臂更短；这不是 VR 代码问题，现场由操作者用手
对准后判据仍以任务本体为准。

### 测试

```text
pytest tests/test_visionpro_frames.py tests/test_vr_runner.py -q
36 passed   （原 32 + 新增 4 条 VR 入口回归）
py_compile devtools/task_eval.py src/teleoperation/inputs/visionpro.py \
           devtools/task_entries/_entry_common.py tests/test_vr_runner.py    exit 0
git diff --check                                                             exit 0
devtools/check_gbk_safe.py --strict                                          [OK]
```

### 如实声明

- 回放用的是 `synthetic=True` 的 `fake_vr.h5`，只能证明「入口 → VR 数据源 →
  重定向/IK → 判据 → 报告/遥测/图库」链路通，**不能证明 VR 能抓住物体**；
  VR 抓取成功率必须等明天头显实测。
- 回放 trial 的 `success=false` 是合成手没有真实闭合/接触，不是链路失败。
- 现场正式命令仍以 `docs` 里的 G1 右臂入口为准；30 任务批量先用
  `vr\run_vr_all.py --robots g1 --tasks 1-3` 试水，再全量。

## 2026-12-08 21:30-21:40：VR 现场任务 01 成功（pushcube）

### 现场发现的两个物理问题

1. **方块穿模**：`[contact] cube two-finger collisions: 4 hand links kept,
   4 palm/proximal/side-finger links disabled`。方块任务只保留拇指/食指/中指
   指腹碰撞，手掌和近端指节被主动关掉；推方块时近端手指从方块里穿过去。
2. **蓝色目标板挡住手/方块**：`pushcube` 的 `target` 是 5 mm 厚静态实体
   (`load_box('target', [0.05,0.05,0.005], mass=0)`)；现场手以约 800 N 顶到
   目标板，方块进不到目标 5 cm 半径内。前两次 trial `success_streak_max=0`。

### 改动（`devtools/task_eval.py`，两处）

- `pushcube` 不再做两指碰撞过滤：整只手参与方块碰撞；`pickcube` /
  `pickplacecube` 保留指腹过滤。
- `pushcube` 的 `target` 改成纯目标标记：机器人和任务物体都不再与它碰撞，
  视觉和 `check_success()` 仍读它的位姿。

打印：
```text
[scene] target goal marker excluded from collisions (56 pairs)
[contact] pushcube: whole-hand collision kept (8 hand links, no pad-only filter)
```

### 现场成功证据（G1 右臂，真实 AVP）

```text
success              = True
completion_time_s    = 30.667 s
cube initial         = [0.2739, -0.1500, 0.8307]
cube final           = [0.2716, -0.0375, 0.8383]
target               = [0.2739, -0.0500, 0.8157]
camera frames        = 614 (584 valid)
hand_frame_error     = 1.36 deg
solution_residual    = 2.62 mm
last arm error       = 2.91 mm
grasp attach/release = 1 / 1
```

报告/图库：

```text
outputs/paper_eval/vr30_20261207_g1/vision_01_pushcube.json
outputs/paper_eval/vr30_20261207_g1/_state/task_01_pushcube.done  (status=success)
paper_figures/vr_g1/task_01_pushcube/{process/start,grasp,release,final}
```

### 测试

```text
pytest tests/test_task_audit.py tests/test_vr_runner.py tests/test_visionpro_frames.py -q
187 passed, 8 subtests passed
py_compile / git diff --check -> 0
```

### 边界

- 这是任务 01（pushcube）的正式成功，不是“整个 3×30 已完成”。
- 成功事件里有抓取焊接（`grasp attached: cube -> right_hand_index_1_link`）
  和释放；抓取辅助仍按指腹接触建立，但方块碰撞已是整手，不再穿模。
- 退出码 1 是成功后关闭 PyBullet 导致物理服务器断开，不是任务失败。
- 改动前 tag：`checkpoint-20261208-2135-before-pushcube-whole-hand`；
  成功后 good tag：`checkpoint-20261208-2140-vr-pushcube-wholehand-goalmarker-good`。

## 2026-12-08 21:47-21:50：VR 捏取仲裁补掌面 2D 手；任务 02 鼠标 trial 无效

### 现场现象

- 机器人手只能张/握，不能跟随手指连续收缩；方块焊不上、拿不起来。
- 遥测里 G1 的 7 个手关节其实是**连续**的（index 0-1.0、middle 0-1.57、
  thumb -1.0..0.06），不是 Dex 没跟随。
- 最后一帧 `pinch_correction_alpha=0.67`、`pinch_correction_gesture=index`：
  手被混合到缓存的固定“食指捏”姿势，所以看起来是离散张/握。
- `last_raw_pinch`：`image` index strength **0.67** / ratio 0.392，
  `world` 只有 **0.304** / 0.495，`source="image"`。

### 根因（VR 与 MediaPipe 的数据契约差异）

MediaPipe 一帧给两套手：`raw_frame[side]` = 2D 归一化图像点，
`raw_frame[world_<side>]` = 3D 米制世界点；`pinch_signal_details()` 用 image
那一套仲裁捏取（图像下指腹遮挡更可靠）。VR 源把同一份 3D 世界点同时塞进两个
槽，于是 image 的 x/y 其实是世界点投影，手一转就失真，误判成捏取，触发固定
捏取姿势；固定姿势下又只有一组指腹真正碰到方块。

### 改动（`src/teleoperation/inputs/visionpro_frames.py`）

新增 `_palm_local_image_hand()`：把 21 点投影到掌面平面（z=0），填
`raw_frame[side]` 供捏取仲裁；`world_<side>` 仍是 3D 米制给 Dex。这样 VR 的
捏取口径与 MediaPipe 的 image 槽一致。

### 任务 02 初测无效（鼠标），复测真机成功

21:48 的 trial 确实是**鼠标拖动**方块：`grasp_attach_count=0`、接触链里拇指
0 次，不计入成功率；`.done` 和该 trial 的鼠标图已删除。VR 入口现在按用户要求
保留鼠标 picking（见下），但那次鼠标拖动仍不计成功。

21:52 复测（鼠标已关闭）是真正的遥操作：

```text
success              = True
completion_time_s    = 18.400 s
success_streak_max   = 120 / 120
grasp attached       = cube -> right_hand_index_1_link (hand gap 50 mm)
grasp_attach_count   = 1
grasped_object       = cube
cube initial         = [0.2401, -0.1275, 0.8307]
cube final           = [0.2425, -0.0751, 1.0708]
hand_frame_error     = 3.29 deg
solution_residual    = 11.72 mm
mouse_setup          = False
```

图库：`paper_figures/vr_g1/task_02_pickcube/{process/start,grasp,lift,final}`。
报告：`outputs/paper_eval/vr30_20261207_g1/vision_02_pickcube.json`。

### 鼠标 picking 保留（用户要求）

`devtools/run_camera_task.py::task_command` 对相机和 VR 都保留
`--allow-gui-mouse-picking`（2026-12-08 用户明确要求：以后每个测试都要保留
鼠标控制物体的功能）。正式成功仍以任务判据为准，报告需要注明是否用鼠标辅助；
21:52 的任务 02 真机成功是在鼠标关闭时完成的，该条证据有效。

### 备注

本轮焊接锚点是 `right_hand_index_1_link`，拇指仍未参与；任务判据已通过。
如果后续发现捏取不稳，再查 `pinch_contact.py` 的拇指落点或操作者接近角度。

测试：

```text
pytest tests/test_visionpro_frames.py tests/test_vr_runner.py -q
36 passed
py_compile / git diff --check -> 0
```

## 2026-12-08 22:00-22:12：任务 05 balltrashcan 真机成功；三指稳定焊接

### 现场问题

- 球在 **0 N / 2 个指腹**接触时就焊，球浮在手指外（现场截图）。
- 用户要求：三指捏稳定 → 在手指与物体的接触点焊接 → 整体抬起，
  看起来像纯物理抓取。

### 改动

- `devtools/task_eval.py`：
  - 焊接增加真实法向力门 `GRASP_WELD_MIN_FORCE_N = 0.5`：0 N 的贴边/ speculative
    接触不再触发焊接；报告新增 `grasp_rejected_force`（本轮拒绝了 309 次 0 N 接触）。
  - VR 球类任务允许**任意两个指腹组**（拇指+食指、拇指+中指、食指+中指）
    稳定接触后焊；0 N 的贴边接触不焊。相机列保留原来的两指兼容。
- `devtools/run_camera_task.py`：球类 VR 恢复 grasp assist，由力门负责防隔空。

### 任务 05 成功证据

```text
success              = True
completion_time_s    = 41.558 s
success_streak_max   = 120 / 120
contact grip stop    = ball on 3 hand links
grasp attached       = ball -> right_hand_middle_1_link (hand gap 64 mm)
ball initial/final   = [0.2080,-0.1228,0.8407] -> [0.2231,0.0544,0.8588]
trashcan             = [0.2532,0.0398,0.8858]
grasp attach/release = 1 / 1
grasp_rejected_force = 309  (0 N 贴边接触被拒)
hand_frame_error     = 1.05 deg
solution_residual    = 5.63 mm
```

图库：`paper_figures/vr_g1/task_05_balltrashcan/{process/start,grasp,lift,release,final}`。
报告：`outputs/paper_eval/vr30_20261207_g1/vision_05_balltrashcan.json`。

### 边界

- 任意两指腹稳定焊接只在 **VR 球类任务**生效；相机列仍保留原来的兼容口径
  （`pinch_contact.py` 的历史原因写在函数 docstring 里）。
- 鼠标 picking 按用户要求保留；本轮球的抓取是真实三指接触 + 接触点焊接，
  球最终落在垃圾桶内。

### 补充：焊接后保留手指-球碰撞（2026-12-08 22:25）

用户指出报告里 `grasp feedback: attached object=ball contacts=0`：球被焊住后和手
没有直接接触。根因是 `task_eval.py` 在焊接建立后把**整只手的碰撞**都关了
（`setCollisionFilterPair(..., 0)`），球只被固定约束拉着，所以抬起来时是悬空的。

改为：球的焊接**不再关闭手指碰撞**，`grasp_constraint_collision_links=[]`，
球始终贴在两指之间；释放时不需要恢复。回归测试
`test_ball_assist_welds_to_contacting_finger_not_hand_base` 同步改为
`filter_pair.assert_not_called()`。

