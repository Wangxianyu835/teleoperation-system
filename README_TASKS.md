# Vision Pro 驱动的 30 任务实验

## 场景体检

VR 实验使用本项目的任务场景和成功判据。判据须连续满足 0.1 仿真秒才计为成功。

PyCharm 运行配置：`VR Task Audit`。

```powershell
.\.venv\Scripts\python.exe devtools\audit_task_criteria.py --reach-strict
```

报告包含初始误判、静置漂移和可达性检查。

## 单个任务实时实验

PyCharm 运行配置 `VR Task Smoke Test` 使用 H5 验证完整数据通路。运行
`python devtools/make_fake_vr_h5.py` 可生成它所需的回放文件。
这段 H5 不是针对具体任务录制的，因此只用于确认“数据能进入任务仿真”，
不预期 pushcube 自动成功。

实时单任务：

```powershell
.\.venv\Scripts\python.exe run_vr_tasks.py --task pushcube --trials 3
```

运行后输入头显 IP。每个 trial 会重新 reset 场景并重新完成手部/腕部中性标定。

## 30 个任务逐个实验

PyCharm 运行配置：`VR 30 Task Experiments`。

等价命令：

```powershell
.\.venv\Scripts\python.exe run_vr_tasks.py `
  --trials 3 `
  --max-sim-seconds 60
```

默认顺序按任务难度 Level 1 到 Level 4。每个 trial 开始前会暂停并提示：

```text
Prepare for <task> trial <n>/<trials>; press Enter...
```

准备完成后回车，保持手部中性约 1 秒，任务物体释放后开始操作。

## 常用参数

```text
--task pushcube --task pickcube    只运行指定任务，可重复
--trials 3                         每个任务运行三次
--max-sim-seconds 60               每个 trial 的仿真时间上限
--robot g1                         默认 G1
--headless                         无窗口批处理
--no-manual-next                   不在 trial 之间暂停
--output-dir PATH                  指定输出目录
```

## 输出

默认输出：

```text
outputs/vr_experiments/YYYYMMDD_HHMMSS_wifi/
```

包含：

- `summary.json`：每个任务成功率、平均仿真完成时间、所有 trial 明细。
- `summary.csv`：适合 Excel 查看的 trial 长表。

成功和完成时间由 `SimulationEnv.step()` 判定。完成时间使用仿真秒，不与电脑速度绑定。

## 当前边界

- 该实现是 PyBullet 基本仿真，不是 Isaac Sim 高保真复现。
- 手部是零权重几何重定向，不使用数据手套或 NN/dex。
- Vision Pro 驱动腕部，手臂通过 IK 跟随；没有真实肩肘骨骼。
- 场景可达性和策略成功率需要按机器人和任务分别验证。
