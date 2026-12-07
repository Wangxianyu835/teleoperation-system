# VR 30 任务入口（Apple Vision Pro）

这是 MediaPipe 3×30 入口（`task_entries/README-30-tasks.md`）的 VR 版本。
任务清单、手臂侧别、抓取策略、判据、抓取逻辑、报告/图库目录约定全部沿用
`devtools/camera30_manifest.json`；VR 只替换数据源：

```text
--source vr --vr-ip <Tracking Streamer 地址>
```

因此 **task_eval 参数与 MediaPipe 列逐项相同**（`--camera-hand-force 600`、
`--hand-smoothing 0.50`、`--camera-arm-calibrate-mode track`、
`--camera-startup-orientation-deg 15`、`--camera-grasp-assist on`、
`--max-sim-s 120`、`--max-wall-s 300`、遥测/快照/报告路径规则）。

## 1. 先改一处 IP

打开 `devtools/vr30_config.json`，把 `ip` 改成头显 Tracking Streamer 上显示的
地址（当前默认 `172.20.10.10`）：

```json
{"ip": "172.20.10.10", "robot": "g1"}
```

也可以临时用环境变量覆盖，不必改文件：

```powershell
$env:VR_IP = "172.20.10.10"
$env:VR_H5 = ""              # 非空时改成回放录制文件
```

## 2. 直接运行（PyCharm 或命令行）

默认机器人是 **G1**（VR 现场验证的机型）。每个入口都不需要填参数：

```text
devtools\task_entries\vr_task_01_pushcube.py       # G1，任务 01
devtools\task_entries\vr_task_02_pickcube.py       # G1，任务 02
...
devtools\task_entries\vr_task_30_breadtoaster.py   # G1，任务 30
```

另外两台机器人有显式入口（同样免参数）：

```text
devtools\task_entries\vr_h1_2_task_01_pushcube.py
devtools\task_entries\vr_gr1_t2_task_01_pushcube.py
```

Windows 资源管理器双击（G1）：

```text
devtools\task_entries\run_vr_01_pushcube.cmd
...
```

中央 PowerShell 入口（可切机器人 / IP / 回放 / 强制重跑）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass `
  -File F:\simulation_platform\devtools\run_vr_task.ps1 -TaskNumber 1

# 指定机器人
powershell ... -File ...\run_vr_task.ps1 -TaskNumber 1 -Robot h1_2

# 用 AVP 录制文件离线跑通整条链路（没有头显时）
powershell ... -File ...\run_vr_task.ps1 -TaskNumber 1 `
  -VrH5 F:\simulation_platform\outputs\tmp_probe\fake_vr.h5

# 忽略「前一个任务必须先完成」的顺序检查
powershell ... -File ...\run_vr_task.ps1 -TaskNumber 5 -Force
```

## 3. 批量跑 3×30

```powershell
cd F:\simulation_platform
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
$py="E:\cache\envs\teleop-pin\python.exe"

# 试水：G1 的 1-3 号任务，不开窗口
& $py vr\run_vr_all.py --vr-ip 172.20.10.10 --robots g1 --tasks 1-3 --headless

# 全量 3×30（可断点续跑，已完成的格子跳过）
& $py vr\run_vr_all.py --vr-ip 172.20.10.10

# 没有头显：用录制文件验证代码链路
& $py vr\run_vr_all.py --vr-h5 outputs\tmp_probe\fake_vr.h5 --robots g1 --tasks 1-2
```

`vr\run_vr_all.py` 按 `robot × task` 逐个调用 `vr\run_vr_task.py`，失败的格子
不会影响后面的格子；已有 `.done` 标记的格子默认跳过。

## 4. 产物目录（与相机列分开）

```text
outputs\paper_eval\vr30_20261207\            # H1-2
outputs\paper_eval\vr30_20261207_g1\         # G1
outputs\paper_eval\vr30_20261207_gr1_t2\     # GR1-T2

paper_figures\vr_h1_2\task_NN_<task>\
paper_figures\vr_g1\task_NN_<task>\
paper_figures\vr_gr1_t2\task_NN_<task>\
```

每个任务产生：

```text
vision_NN_<task>.json
telemetry_NN_<task>.jsonl
snapshots\*_grasp_*.png / *_release_*.png / <task>_<robot>_tN.png
_state\task_NN_<task>.done
```

## 5. 现场验收顺序（建议）

1. 头显 Tracking Streamer 点 Stop → Start，确认地址与 `vr30_config.json` 一致；
2. 先跑坐标检查：`& $py -m teleoperation.inputs.visionpro_frames --ip <IP> --frames 20`
   看 `[vr] AVP 坐标` 和 `right_wrist` 是否在动；
3. 跑 `vr_task_01_pushcube.py`，看 PyBullet 里手腕是否跟随、抓取是否建立；
4. 单任务通过后再跑 `vr\run_vr_all.py --robots g1 --tasks 1-3` 试水；
5. 全量 3×30 前先看 `vr\run_vr_all.py` 的汇总表和失败清单。

## 6. 红线（与相机列一致）

- 任务成功只以正式 JSON 报告里的判据为准；事件截图只是过程证据；
- 不允许吸附、手物固定约束、鼠标拖动或伪造接触来冒充成功；
- `pickcube` 等任务必须继续用任务自己的物理和判据；
- 未现场验证时只能写「遥操作已验证」，不能写「pickcube 已成功」。
