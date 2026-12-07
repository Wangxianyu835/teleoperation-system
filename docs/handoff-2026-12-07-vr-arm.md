# 交接：Vision Pro（VR）列 —— 手臂/手腕映射还没打通

> 2026-12-07 15:35 写给下一个 agent。**先读完这份，再动手。**
> 主线（相机 + MediaPipe）已完成并通过 3×30 测试，**不要碰它**。

## 0. 一句话现状

VR 的数据链路已经通了（AVP → 25/21 点手 → Dex 重定向 → IK → 抓取判据 → 报告 → 图库，
`wrist res` 在可达区域内能到 1–10 mm），**但手臂/手腕映射不对**：腕不跟转、屈肘不跟手、
抬到高处目标出界（z 冲到 1.34 m，lag 170 mm）。

## 1. 仓库与环境

| 项 | 值 |
|---|---|
| 工作区 | `F:\simulation_platform` |
| 分支 | `feat/vision-30task-g1-20261206` |
| 当前提交 | `79b3a0d`（VR 列已回退到 `a599c5f` 12:10 版 + 上轴自动识别） |
| 解释器 | `E:\cache\envs\teleop-pin\python.exe` |
| 论文 | `F:\26年大创 双臂遥操作平台\2025TeleOpBench.pdf` |
| 参考源码 | `F:\26年大创 双臂遥操作平台\TeleOpBench-main (1)源代码\TeleOpBench-main` |
| GitHub | https://github.com/Wangxianyu835/teleoperation-system |
| **AVP 地址** | **`10.23.254.126`**（今天下午换热点后；每次以 Tracking Streamer 显示为准） |

终端前置（每开新终端都要，用户要求每次都带上）：

```powershell
cd F:\simulation_platform
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
$py="E:\cache\envs\teleop-pin\python.exe"
```

## 2. 今天下午验证过的事实（不要重复踩）

| 事实 | 证据 |
|---|---|
| **AVP 的坐标约定会变** | 上午 `right_wrist=[0.063,0.323,0.873]`（Z 向上）；换热点后 `[-0.121,1.137,-0.356]`（Y 向上 = OpenXR） |
| 自动识别已加（`detect_up_axis`） | 看终端 `[vr] AVP 坐标：Y 向上（OpenXR 口径）` / `Z 向上（Z-up 口径）`；强制用 `VR_AXIS_MODE=yup\|avp` |
| 头显原点在头上 | `head − wrist` 的「上」分量≈0，所以判据先用**腕绝对高度 0.85–1.7 m**，错误已修（`79b3a0d`） |
| 回退原因 | 「现场标定三个动作」「论文式绝对腕目标」「`elbow_task`」三套都试过，操作者反馈更差，已全部回退到 `a599c5f` |
| 回退前全套实现 | tag `checkpoint-20261207-1519-before-vr-revert`（可 `git restore --source=<tag> -- <file>` 单取） |
| 现场最差的读数 | `z=1.343, lag=170 mm, IK residual 105 mm`（目标超出 G1 可达高度） |
| 现场最好的读数 | 可达区域内 `wrist res 1–10 mm, joint travel 1.7–2.6 rad` |

## 3. 已经可用、不要重写

`vr/run_vr_quickcheck.py`（体检）、`vr/run_vr_task.py`（单任务）、`vr/run_vr_all.py`（3×30 批量）、
`devtools/run_camera_task.py`（双列共用 `--source camera|vr`）、`devtools/make_fake_vr_h5.py`
（假录制）、`tests/test_visionpro_frames.py` + `test_vr_runner.py`（**11 + 11 全绿**）。

## 4. 论文的做法（务必自己读源码再动手）

文件：`teleop/receiver_wrapper/tv_wrapper_*.py`、`teleop/receiver_wrapper/television.py`

- **不喂操作者的肘/肩**：只把**腕的位姿**交给 PINK IK，肘由 IK 解；
- 论文的 VR 走 **vuer（AVP 浏览器 WebXR）**，拿的是 `left/rightHand` 矩阵 + 25 landmarks + head；
- 顶部注释写死坐标约定：OpenXR `y up / z back / x right`，机器人 `z up / y left / x front`，
  即 `x_robot=-z_vr, y_robot=-x_vr, z_robot=y_vr`；腕/手各有逐轴定义（`x: 腕→中指`、
  `y: 小指↔食指`、`z: 掌心→手背`）。

我们是 avp_stream（Tracking Streamer），原始轴向与 vuer 不同，**照思路不照抄公式**。

## 5. 建议第一轮（先汇报判断 + 一个可验证方案，再改代码）

1. 现场用 quickcheck 只做三个动作（伸手 / 屈肘 / 翻腕），用 `--vr-h5` 或遥测把
   「操作者位移 → 机器人腕目标」量化；
2. 依次排除三件事，**每次只改一处**：
   - **A. 目标出界**：`map_mode=posture` 用操作者三点姿态缩放，容易把腕推到 z>1.3 m。
     若确认是它，改成「腕绝对目标」，但缩放必须用**机器人自己的臂长**
     （`adapter.arm_points()` 加载时量一次；不要用操作者臂长估，14:16 那版就是这样失败的）；
   - **B. 腕姿态没进 IK**：检查 `target.orientation` 是否真的传进
     `PyBulletArmIK.solve(orientation_frame="neutral", orientation_scope="wrist")`，
     以及 `hand_roll_deg=180` 是否把方向翻反；
   - **C. 冗余链**：`elbow_task` 保持**关闭**，只用「腕位置 + 腕姿态」，让 IK 自选肘。
3. 每轮：`pytest tests/test_visionpro_frames.py tests/test_vr_runner.py` → quickcheck 现场验证 →
   写 `docs/session-2026-12-07-vr-column.md`（根因/改动/命令/结果/遥测路径/证据）。

## 6. 红线

1. **不改 MediaPipe / 相机链路**；VR 改动只放 `vr/` 和 `src/teleoperation/inputs/visionpro_frames.py`；
2. 禁止吸附、固定约束、鼠标拖动、伪造接触；
3. 改前 `git status` + 打 tag `checkpoint-YYYYMMDD-HHMM-<描述>`；改完测试再提交；
4. 任务是否完成只以代码、正式判据、可复现实验为准；
5. 报告/图库/遥测与相机列分开（`vr30_*`、`paper_figures/vr_<robot>/`）。

## 7. 现场操作（给操作者）

1. 头显上 **Tracking Streamer Stop → Start**（没有客户端就停流，每次开新进程前都要做）；
2. `& $py vr\run_vr_quickcheck.py --vr-ip 10.23.254.126 --task pickcube --robot g1 --seconds 15`；
3. 看四行：`hand% > 60`、`tracking True`、`wrist res < 80 mm`、`joint travel > 0.5 rad`，
   以及 `[vr] AVP 坐标：…` 那行是否与实际一致（腕某个分量 0.85–1.7 m 的那一轴就是「上」）。

## 8. 已知坑

| 现象 | 原因 |
|---|---|
| `[CROSS-NETWORK] Using room code` + 卡死 | `--vr-ip` 填了非 IPv4（占位符/房间码），avp_stream 走 WebRTC 信令 |
| 连上但 0 帧 | Tracking Streamer 停流，重新 Start |
| 腕目标 z≈1.34、lag 170 mm | 目标出界，见 §5-A |
| `elbow_task=True` 抽搐 | 肘目标与腕目标冲突 |
| `ArmTarget` 不可写 | frozen dataclass，要 `dataclasses.replace()` |
| 命令里 `192.168.x.x` | 占位符，别直接粘 |
