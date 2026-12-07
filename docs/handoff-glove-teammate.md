# 给做数据手套的队友：怎么跑那 90 个场景

> 2026-12-07 18:00。相机列（MediaPipe）的 90 格全部在仓库里，**不用我额外给文件**。

## 1. 拉代码

```powershell
cd <你的仓库目录>
git fetch origin feat/vision-30task-g1-20261206
git checkout feat/vision-30task-g1-20261206
```

分支上已经包含：30 个任务定义、30 任务清单、按编号进场景的入口、判据/抓取/报告/图库。
`outputs/` 被 `.gitignore` 忽略（报告和图只在跑的人本地），这是设计如此。

## 2. 环境（本机直接复用我调好的解释器）

```powershell
cd F:\simulation_platform
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
$py="E:\cache\envs\teleop-pin\python.exe"
```

如果在你自己的机器上：`pip install -r requirements.txt`（另有
`requirements-retargeting-camera.txt`、`requirements-dex-runtime.txt` 按需装），
`assets/robots` 随仓库管理，不需要额外下载。

## 3. 跑任意一个场景（这就是“90 格”）

一格 = 一个任务编号 × 一台机器人：

```powershell
# 第 5 格（g1 的 balltrashcan）
& $py devtools\run_camera_task.py --task-number 5 --robot g1

# 同一任务换机器人
& $py devtools\run_camera_task.py --task-number 5 --robot gr1_t2
```

也可以直接跑单任务脚本（等价）：

```powershell
& $py devtools\task_entries\g1_task_05_balltrashcan.py
```

跑一批（一条命令搞定 30 格或 90 格）：

```powershell
# 1 台 x 30 格
& $py devtools\run_camera_all.py --robots g1

# 3 台 x 30 格 = 90 格（默认就是这个）
& $py devtools\run_camera_all.py

# 只跑几个 / 重跑某几格
& $py devtools\run_camera_all.py --robots g1 --tasks 1-3,7
& $py devtools\run_camera_all.py --robots g1 --tasks 5 13 --force

# 不想开窗口（批量更快）
& $py devtools\run_camera_all.py --headless
```

**注意顺序**：相机列默认要求「上一格已完成」才能跑下一格（缺标记会报错并告诉你缺哪一格），
所以整批从 1 号开始跑最省事；单独重跑某格加 `--force`。

## 4. 结果在哪

```text
outputs/paper_eval/camera30_<日期>_<robot>/vision_NN_<task>.json      正式报告
outputs/telemetry/                          遥测（每帧的目标/实际/接触）
paper_figures/<robot>/task_NN_<task>/       过程图（start/grasp/lift/release/final）
outputs/paper_eval/camera30_<日期>_<robot>/_state/task_NN_<task>.done  完成标记
```

报告里最关键的两个字段：

```json
{"reports": [{"trials": [{"success": true, "completion_time_s": 6.3,
                          "joint_travel_rad": 2.1, ...}],
              "summary": {"success_rate": 1.0}}]}
```

任务成功判据写在 `src/teleoperation/simulation/tasks/*.py` 的 `check_success()` 里，
`devtools/audit_tasks.py` 有独立实现的 ORACLE 对照（151 条测试）。

## 5. 手套怎么接（和 VR 一样的做法，不要改相机/MediaPipe）

1. 新建 `glove/`（不要改 `devtools/task_eval.py` 里的相机代码和任何 MediaPipe 文件）；
2. 写一个 `GloveFrameSource`，只要提供和 `visionpro_frames.py` 一样的接口：
   - `next_frame()` → 一帧手部窗口（21 点 MediaPipe 口径，或走 `VisionProMetricAdapter` 的 25 点再切片）
   - `arms()` → `UpperBodyObservation`（肩/肘/腕，MediaPipe pose 系、米、原点髋中点）
   - `last_raw_frame`、`exhausted`
3. 用 `source=` 注入：`task_eval.build_actions(..., options={"source": GloveFrameSource(...)})`，
   或者跑 `devtools/run_camera_task.py --source glove`（需要我在 `run_camera_task` 里加一个分支）；
4. **先用回放验证链路**（`vr/run_vr_quickcheck.py --vr-h5` 那种模式），再接真手套；
5. 判据、抓取、报告、图库全部复用，**不要另写一套**。

## 6. 交接给我什么

1. `outputs/paper_eval/glove30_<日期>_<robot>/vision_NN_*.json` 全部；
2. `run_camera_all.py` 最后那张汇总表（截图即可）；
3. 失败格子的遥测里 `hand_valid_frames` / `last_arm_error_mm` / `joint_travel_rad`。

## 7. 红线

- 禁止吸附、手—物固定约束、鼠标拖动、伪造接触来「成功」；
- 演示可以，正式统计不能混入；
- 每轮改动写 `docs/session-*.md`；改前打 tag `checkpoint-YYYYMMDD-HHMM-<描述>`。
