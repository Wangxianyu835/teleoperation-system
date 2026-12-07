# 交接：Vision Pro（VR）列 —— 手臂/手腕映射还没打通

> 2026-12-07 15:30 写给下一个 agent。**先读完这份，再动手。**
> 主线（相机 + MediaPipe）已经完成并通过 3×30 测试，不要碰它。

## 0. 一句话现状

VR 的**数据链路已经通了**（AVP 关节 → 21 点手 → Dex 重定向 → IK → 抓取判据 → 报告 → 图库，
`wrist res` 能到 3 mm），**但手臂/手腕的映射不对**：手腕完全不跟转、屈肘不跟手、小臂上下
方向相反、抬太高会抽搐。今天下午尝试过「现场标定 / 绝对腕目标 / 手肘任务开关」，实测**操作者
体验更差**，已整体回退（见 §2）。

## 1. 仓库与环境

| 项 | 值 |
|---|---|
| 工作区 | `F:\simulation_platform` |
| 分支 | `feat/vision-30task-g1-20261206` |
| 当前提交 | `ea87bef`（= 回退到 `a599c5f`，12:10 那一版） |
| 解释器 | `E:\cache\envs\teleop-pin\python.exe` |
| 参考源码（论文） | `F:\26年大创 双臂遥操作平台\TeleOpBench-main (1)源代码\TeleOpBench-main` |
| 论文 PDF | `F:\26年大创 双臂遥操作平台\2025TeleOpBench.pdf` |
| GitHub | https://github.com/Wangxianyu835/teleoperation-system |

终端前置（每开新终端都要）：

```powershell
cd F:\simulation_platform
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
$py="E:\cache\envs\teleop-pin\python.exe"
```

**AVP 地址（今天下午换了热点）：`10.23.254.126`**（每次以 Tracking Streamer 上显示的为准）。

## 2. 今天下午做过什么、为什么回退

按时间顺序（都在 `checkpoint-20261207-1519-before-vr-revert` 这个 tag 里，可随时翻看）：

| 提交 | 尝试 | 现场结果 |
|---|---|---|
| `a599c5f` 12:10 | 肩=头显姿态推、肘=AVP 真实前臂、手部 21 点保留原始朝向 | **回退到这一版**：跟踪精度好（3 mm），但腕不转、屈肘不跟手 |
| `a4d2a45` 12:35 | 打开论文的 `elbow_task` | 抽搐（肘目标与腕目标打架） |
| `960643c`/`e19811d` 11:43/11:52 | AVP→MediaPipe 轴映射（前→−Z、上→+Y、X 取反） | 方向基本对，但没解决腕/肘 |
| `e3ca5bf`…`d0ad521` 13:50–14:31 | 现场标定三个动作 → 解 3×3 旋转 | 操作者认为标定流程不可靠、效果差 |
| `ab40f34` 14:16 | 论文式「绝对腕目标」`anchor + (腕−肩)×臂长比` | 目标出界（z=1.39、lag 185 mm） |

回退提交 `ea87bef`，树与 `a599c5f` **逐字节相同**（`git diff a599c5f` 为空）。
回退前的全套实现留在 tag `checkpoint-20261207-1519-before-vr-revert`，
可以 `git restore --source=<tag> -- <file>` 单独取回某个文件。

## 3. 已经可用、不要重写的东西

| 文件 | 作用 |
|---|---|
| `src/teleoperation/inputs/visionpro_frames.py` | `VisionProFrameSource`：实时 `ip=` / 回放 `--vr-h5`，25→21 点映射，头显/腕/肘组三点，`AVP_TO_MEDIAPIPE` |
| `vr/run_vr_quickcheck.py` | 体检：窗口 + 一屏读数（帧数/手有效率/腕残差/IK 残差/关节行程/抓取次数） |
| `vr/run_vr_task.py` | 单任务（报告 + 遥测 + 图库 + `.done` 标记） |
| `vr/run_vr_all.py` | 3 机器人 × 30 任务批量，断点续跑 |
| `devtools/run_camera_task.py` | 双列共用（`--source camera\|vr`、`--vr-ip`、`--vr-h5`） |
| `devtools/make_fake_vr_h5.py` | 生成假 AVP 录制，无头显时验证链路 |
| `tests/test_visionpro_frames.py` / `test_vr_runner.py` | 18 个测试，全部通过 |

一条命令体检：

```powershell
& $py vr\run_vr_quickcheck.py --vr-ip 10.23.254.126 --task pickcube --robot g1 --seconds 15
```

读数基线（今天实测）：`frames 300 / hand% 85-90 / tracking True / wrist res 3-180 mm /
joint travel 1.8-2.6 rad / grasp attaches 0 / success False`。

## 4. 真正的技术问题（下一个 agent 的起点）

现场原话（三次）：

1. 「机器人的手腕根本不跟我的手转」（`[vr] frame … orientation=ok` 说明桥算出了腕姿态，
   但机器人腕不转 → 疑似 IK 没吃这个姿态，或被 `orientation_scope`/限速压掉）；
2. 「小臂向上转时机器人小臂向下转」（**符号反**，且不是整机朝向问题）；
3. 「屈肘时手臂卡住 + 来回抽搐」（7 自由度冗余 + 肘/腕双目标冲突；`elbow_task` 打开更糟）。

论文的做法（`teleop/receiver_wrapper/tv_wrapper_*.py` 顶部注释，务必自己读一遍）：

- **不喂操作者的肘/肩**，只把**腕的位姿**交给 PINK IK，肘由 IK 解；
- 坐标约定：OpenXR 是 `y up / z back / x right`，机器人是 `z up / y left / x front`，
  即 `x_robot = -z_vr, y_robot = -x_vr, z_robot = y_vr`；
- 左右腕各有明确的轴对应（`x: 腕→中指, y: 小指↔食指, z: 掌心→手背`）。

注意：论文的 VR 走 **vuer（AVP 浏览器 WebXR）**，我们走 **Tracking Streamer（avp_stream）**，
两者的原始轴向不同（我们的数据实测是 `Z up`），所以**不能照抄公式，只能照抄思路**。

## 5. 建议的第一轮（请先汇报判断和方案，再改代码）

1. 先用上面的 quickcheck 抓一次现场：**只做三个动作**（伸手、屈肘、翻腕），
   同时录 `--vr-h5` 或用遥测记录，把「操作者位移 → 机器人腕目标」的对应关系量化；
2. 判断问题在哪一层，三选一：
   - **A. 位置映射**：`map_mode=posture` 把三点姿态折到机器人上不成立 → 改成论文式
     「腕绝对目标」，但缩放必须用**机器人自己的臂长**（`adapter.arm_points()` 在加载时量一次），
     不要用操作者臂长估（今天 14:16 那版就是这么失败的：目标被推到 z=1.39 m）；
   - **B. 腕姿态**：确认 `target.orientation` 有没有真的进 IK（`PyBulletArmIK.solve(
     orientation_frame="neutral", orientation_scope="wrist")`），以及 `hand_roll_deg=180`
     是否把方向翻反了；
   - **C. 冗余**：`elbow_task` 先**保持关闭**，改用「腕位置 + 腕姿态」两项，让 IK 自己选肘；
3. 每次只改一处，跑 `pytest tests/test_visionpro_frames.py tests/test_vr_runner.py`，
   再用 quickcheck 现场验证，写进 `docs/`（见 §7）。

## 6. 红线（和主线一样的规矩）

1. **不要改 MediaPipe / 相机链路的任何文件**；VR 的东西只放在 `vr/` 和 `visionpro_frames.py`；
2. 禁止吸附、固定约束、鼠标拖动、伪造接触来「造成功」；
3. 每次改前 `git status` + 打 tag `checkpoint-YYYYMMDD-HHMM-<描述>`，改完跑测试再提交；
4. 不确定「某任务已完成」——只以代码、正式判据、可复现实验为准；
5. 报告/图库/遥测与相机列**分开**（`vr30_*`、`paper_figures/vr_<robot>/`）。

## 7. 必须写文档

`docs/session-2026-12-07-vr-column.md`（新建），每轮记录：根因、改了什么、运行命令、
测试结果、遥测文件路径、现场证据（读数 / 截图路径）。

## 8. 现场操作（给操作者看）

1. 头显上 **Tracking Streamer 点 Stop → 再 Start**（它没有客户端就停流；每次开新进程前都要做）；
2. 跑 quickcheck：`& $py vr\run_vr_quickcheck.py --vr-ip 10.23.254.126 --task pickcube --robot g1 --seconds 15`；
3. 看四行：`hand% > 60`、`tracking True`、`wrist res < 80 mm`、`joint travel > 0.5 rad`；
4. 现场只做三个动作（伸手 / 屈肘 / 翻腕），其余交给 agent 分析。

## 9. 已知坑（都会浪费半小时以上）

| 现象 | 原因 |
|---|---|
| `[CROSS-NETWORK] Using room code` + 卡死 | `--vr-ip` 填了非 IPv4（占位符/房间码），avp_stream 会走 WebRTC 信令 |
| 连上但 0 帧 | Tracking Streamer 停流了，重新 Start |
| `arm_map=posture` 屈肘不跟 | 三点姿态映射对 AVP 数据不成立（今天两天都栽在这） |
| `elbow_task=True` 抽搐 | 肘目标与腕目标冲突 |
| `ArmTarget` 不可写 | 它是 frozen dataclass，要 `dataclasses.replace()` |
| 命令里 `192.168.x.x` | 那是占位符，别直接粘 |
