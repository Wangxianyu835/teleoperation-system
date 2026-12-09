# 30 个摄像头任务入口

本页说明相机快捷脚本。Vision Pro 与 FFG + LTA 可通过统一编号入口运行。[任务运行指南](../../README_TASKS.md)

任务必须按编号顺序完成。在 PyCharm 中打开 `task_NN_<task>.py`，点击绿色
运行按钮或右键 `Run` 即可；入口会统一设置 Python/Pinocchio 环境、打开
摄像头预览和 PyBullet 窗口，并始终开启鼠标 picking。

同目录的 `run_NN_<task>.cmd` 用于 Windows 资源管理器双击，功能与 Python
入口相同。

每个任务完成后，终端会显示 `success` 或 `failed`。只要生成了完整 trial
报告，该任务就算“已执行”，下一个入口才允许启动。运行失败时也可以修正后
重新运行同编号入口。

| # | 任务 | 手臂 | 抓取策略 |
|--:|---|---|---|
| 01 | pushcube | 右 | 方块：拇指 + 食指 |
| 02 | pickcube | 右 | 方块：拇指 + 食指 |
| 03 | pickplacecube | 右 | 方块：拇指 + 食指 |
| 04 | uprearcup | 右 | 通用接触 |
| 05 | balltrashcan | 右 | 球：拇指/食指/中指 |
| 06 | ballmug | 右 | 球：拇指/食指/中指 |
| 07 | ballbimanual | 双手 | 球：拇指/食指/中指 |
| 08 | potbimanual | 双手 | 通用接触 |
| 09 | pottomato | 右 | 通用接触 |
| 10 | pottray | 双手 | 通用接触 |
| 11 | stackboxes | 右 | 通用接触 |
| 12 | panhearth | 右 | 通用接触 |
| 13 | tidyuptable | 右 | 通用接触 |
| 14 | pottomatoout | 右 | 通用接触 |
| 15 | plateoven | 双手 | 通用接触 |
| 16 | pottomatoplate | 右 | 通用接触 |
| 17 | penbrushpot | 右 | 通用接触 |
| 18 | drawerbook | 右 | 通用接触 |
| 19 | twistbottlecaps | 右 | 通用接触 |
| 20 | stacktoyblocks | 右 | 通用接触 |
| 21 | rotatefaucet | 右 | 通用接触 |
| 22 | rotatehearth | 右 | 通用接触 |
| 23 | openmicrowave | 右 | 通用接触 |
| 24 | closemicrowave | 右 | 通用接触 |
| 25 | opendrawer | 右 | 通用接触 |
| 26 | closedrawer | 右 | 通用接触 |
| 27 | liftmug | 右 | 通用接触 |
| 28 | openlaptop | 右 | 通用接触 |
| 29 | pourwater | 右 | 通用接触 |
| 30 | breadtoaster | 右 | 通用接触 |

结果目录：

```text
F:\simulation_platform\outputs\paper_eval\camera30_20261128\
```

每个任务产生：

- `vision_NN_<task>.json`
- `telemetry_NN_<task>*.jsonl`
- `snapshots/*_grasp_*.png`：真实接触建立焊接约束时；
- `snapshots/*_release_*.png`：明确张手并删除约束时；
- `snapshots/<task>_<robot>_tN.png`：trial 结束/最终判据状态；
- `_state/task_NN_<task>.done`

事件截图只作为过程证据，任务成功仍以正式 JSON 报告中的判据为准。

论文、报告的图片统一归档到：

```text
F:\simulation_platform\paper_figures\task_NN_<task>\
  process\start\
  process\grasp\
  process\release\
  final\
  legacy\
```

每个任务目录中的 `README.md` 记录正式状态、报告路径和图注模板；
`paper_figures\figure_index.csv` 汇总 30 个任务的全部图片数量。旧测试图
只会进入 `legacy\`，不得当作当前正式成功证据。

中央入口：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass `
  -File F:\simulation_platform\devtools\run_camera_task.ps1 -TaskNumber 1
```

统一入口当前默认机器人是 `gr1_t2`，结果写入
`outputs\paper_eval\camera30_20261128_gr1_t2`。H1-2 历史结果仍保留在
`outputs\paper_eval\camera30_20261128`；需要切回时显式传
`-Robot h1_2`。

PyCharm 对应入口：

```text
devtools/task_entries/task_01_pushcube.py
```

现有 `task_01_pushcube.py` 到 `task_30_breadtoaster.py` 保留为默认
GR1-T2 入口。另有 30 个 H1-2 专用入口，直接运行即可，无需填写参数：

```text
devtools\task_entries\h1_2_task_01_pushcube.py
...
devtools\task_entries\h1_2_task_30_breadtoaster.py
```

因此当前共有 60 个可直接运行的机器人任务入口：30 个 GR1-T2、30 个 H1-2。
H1-2 结果继续写入：

```text
F:\simulation_platform\outputs\paper_eval\camera30_20261128\
F:\simulation_platform\paper_figures\
```

新增 30 个 G1 专用入口，直接运行即可：

```text
devtools\task_entries\g1_task_01_pushcube.py
...
devtools\task_entries\g1_task_30_breadtoaster.py
```

当前总计 90 个入口：30 个 GR1-T2、30 个 H1-2、30 个 G1。
G1 结果写入：

```text
F:\simulation_platform\outputs\paper_eval\camera30_20261128_g1\
F:\simulation_platform\paper_figures\g1\
```

`-Force` 只用于调试时跳过“前面任务已完成”的检查。正式 30 任务采集不要使用。

`task_NN_<task>.py` 用于 PyCharm 单场景调试，可独立运行，不要求前序任务
完成。`run_NN_<task>.cmd` 和 `run_camera_task.ps1` 仍执行正式顺序检查；
需要完整采集 30 项时使用 CMD 或 PowerShell 入口。
