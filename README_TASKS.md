# 30 项仿真任务运行指南

H1-2、GR1-T2、G1 使用同一套编号任务和判定逻辑。编号范围为 1–30，运行时以 `h1_2`、`gr1_t2` 或 `g1` 指定机器人。命令从仓库根目录执行，环境和机器人资产见[主 README](README.md#1-环境与路径)。任务名称和判据见[实验判据](docs/experiment-task-criteria.md)和[实施说明](docs/experiment-walkthrough.md)。

## 单个编号任务

相机为默认输入，`--source camera` 可显式指定。

```powershell
python devtools/run_camera_task.py --task-number 1 --robot h1_2 --source camera
```

Vision Pro 实时运行需要 Tracking Streamer 显示的地址。也可用 `--vr-h5` 传入已有录制。

```powershell
$vrAddress = Read-Host 'Vision Pro 地址'
python devtools/run_camera_task.py --task-number 1 --robot h1_2 --source vr --vr-ip $vrAddress
```

FFG 使用两只手套、两份侧别标定和该机器人型号专用的 LTA 双臂轴映射。`--ta-can` 接受适配器后端及通道两个参数。无线 USB 接收器需要时用 `--ffg-baudrate` 指定串口波特率。[设备标定与实时控制](docs/ffg-linker-ta-integration.md)

```powershell
$leftPort = Read-Host '左手套串口'
$rightPort = Read-Host '右手套串口'
$leftCalibration = Read-Host '左手套标定文件'
$rightCalibration = Read-Host '右手套标定文件'
$canInterface = Read-Host 'CAN 适配器后端'
$canChannel = Read-Host 'CAN 通道'
$taMap = Read-Host 'H1-2 双臂映射文件'
python devtools/run_camera_task.py --task-number 1 --robot h1_2 --source ffg `
  --left-port $leftPort --right-port $rightPort `
  --left-calibration $leftCalibration --right-calibration $rightCalibration `
  --ta-can $canInterface $canChannel --ta-map $taMap
```

调试时可在 FFG 启动命令末尾加上 `--allow-gui-mouse-picking`，在 PyBullet 窗口里拖动动态物体。试次报告会记录 `gui_mouse_picking_mode` 为 `always`。

编号入口默认检查前序任务标记。单独调试某个编号可用 `--force`，运行前应留意它对既有试次文件的归档行为。相机批量入口见 [30 项相机任务](devtools/task_entries/README-30-tasks.md)，VR 编号和批量入口见 [VR 任务运行](vr/README.md)。独立几何 VR 路径可通过 `python run_vr_tasks.py --help` 查看参数，并使用 [VR 预检](VR_PREFLIGHT.md)检查设备。

## 输出与判定

- 相机、VR 和 FFG 使用按输入来源与机器人区分的试次目录。报告、遥测和截图路径以运行时终端输出为准。FFG 的正式输出目录为 `outputs/paper_eval/ffg30_<robot>/`。
- 编号入口的默认连续成功保持时间为 500 毫秒仿真时间。判定同时考虑任务谓词、物体掉地和运行时限。[试次实现](devtools/task_eval.py) · [评估口径](docs/task-evaluation.md)
- 相机和 VR 编号入口默认启用接触抓取辅助，FFG 使用原生手接触。汇报时同时注明输入来源、机器人、抓取辅助、试次数与正式报告路径。回放和冒烟检查可用来验证数据通路。[相机对照](docs/results-vs-teleopbench.md) · [G1 FFG + LTA 试次](docs/g1-ffg-lta-results.md)
