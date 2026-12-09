# 双臂灵巧手遥操作与动作重定向

项目将操作者的双臂和手指动作转换为机器人关节指令，在 PyBullet 中驱动 Unitree H1-2、Fourier GR1-T2 和 Unitree G1 完成桌面操作。平台参考 TeleOpBench 设置了四级共 30 项任务，统一记录任务判定和仿真完成时间。TRON2A + LinkerHand L21 提供独立的开发与演示场景。

| 输入方案 | 手部与双臂控制 | 使用说明 |
| --- | --- | --- |
| 单目相机 / MediaPipe | 从同帧人体和手部关键点生成腕目标与手指目标，求解机器人臂关节角 | [统一控制](docs/native-hand-control.md) |
| Apple Vision Pro | 采集手部骨架与腕部位姿，以重定向和腕目标 IK 驱动双臂双手 | [编号任务](vr/README.md)、[独立几何入口](README_VR.md) |
| Linker FFG + Linker TA | 双手套读数按侧标定后映射至原装手，LTA 经 CAN 采集双臂各七轴并逐轴映射至目标机器人 | [设备标定与控制](docs/ffg-linker-ta-integration.md) |

- [项目总览](docs/PROJECT_CONTEXT.md)涵盖架构、离线训练与回放、实施状态和文档索引。
- [任务运行指南](README_TASKS.md)包含共用编号入口、输出和评估口径。[实验结果与论文对照](docs/results-vs-teleopbench.md)对应有记录的相机实验。
- [项目总结与报告章节](present/项目阶段成果.md)可用于项目报告和答辩。[展示材料索引](present/README.md)列出已有图表与视频。

下文保留 L21 与原装手的采集、训练、回放和仿真操作手册。相机原生手型的 NN 和 Dex 后端见[统一控制指南](docs/native-hand-control.md)。

## 1. 环境与路径

机器人资产统一存放在 `assets/`；默认路径由 `src/teleoperation/paths.py` 配置，相对仓库定位，无需填写本机绝对路径。

| 资产 | 当前 URDF 路径 |
|---|---|
| H1-2 | `assets/robot/h1_2/h1_2.urdf` |
| GR1-T2 | `assets/robot/gr1/urdf/robot.urdf` |
| G1 | `assets/robot/g1/g1_29dof_with_hand_lock_waist.urdf` |
| TRON2A | `assets/tron2-robot-description/tron2a/DACH_TRON2A/urdf/robot.urdf` |
| L21 左右手 | `assets/l21/left/linkerhand_l21_left.urdf`、`assets/l21/right/linkerhand_l21_right.urdf` |
| 独立手模型 | `assets/inspire_hand/`、`assets/unitree_hand/` |

URDF 与配套的 meshes 等目录应一起保留。按下方步骤下载 TRON2A 网格后，可使用 `--display full`；[TRON2A + L21 演示](docs/tron2a-l21-demo.md)支持无摄像头运行。

资产文件只在本地保存，`assets/` 已加入 Git 忽略规则。TRON2A 可在 PowerShell 中稀疏下载；已存在该仓库时会复用，不重复 clone：

```powershell
$assetRoot = 'D:\2026\code\teleoperation-preprint\assets'
$tronRepo = Join-Path $assetRoot 'tron2-robot-description'
New-Item -ItemType Directory -Force -Path $assetRoot | Out-Null
if (-not (Test-Path -LiteralPath $tronRepo)) {
    git clone --filter=blob:none --sparse https://github.com/limxdynamics/tron2-robot-description.git $tronRepo
    if ($LASTEXITCODE -ne 0) { throw 'TRON2 仓库下载失败' }
}
if (-not (Test-Path -LiteralPath (Join-Path $tronRepo '.git'))) {
    throw '目标目录已存在但不是 Git 仓库，请先检查该目录内容'
}
git -C $tronRepo sparse-checkout set tron2a/DACH_TRON2A
if ($LASTEXITCODE -ne 0) { throw 'TRON2A 稀疏下载失败' }
explorer (Join-Path $tronRepo 'tron2a\DACH_TRON2A')
```

下载后的默认 URDF 为 `assets/tron2-robot-description/tron2a/DACH_TRON2A/urdf/robot.urdf`。之前放在 `assets/Tron2a/` 的模型可继续通过 `--urdf assets/Tron2a/urdf/robot.urdf` 显式使用。

其他整机和独立手模型来源为 [TeleOpBench](https://github.com/cyjdlhy/TeleOpBench)，L21 来源为 [LinkerHand SDK](https://gitee.com/ericbrunt/linkerhand_telop_python)。下载后按上表整理到本地 `assets/`，保留 URDF 引用的网格相对目录。


GR1 的中性参考校验针对经过网格扩展名规范化的 URDF。下载 TeleOpBench 的
`assets/GRX/GR1/GR1T2/urdf/robot.urdf` 后，将网格路径 `.STL` 替换为 `.stl`，
保持 CRLF 换行，放入 `assets/robot/gr1/urdf/robot.urdf`。预期 SHA-256 为
`5686e0189a9277c5fa01e67e5b0048581e1c7719fb37063f13e53e5a1d123ae0`；不匹配的模型需要重新确认参考姿态。
测试夹具 `tests/fixtures/tron2a.urdf` 只用于离线自动验证，不作为运行时缺失资产的隐式替代。

以下命令使用 **Windows PowerShell**，从仓库根目录执行。反引号用于续行，后面不要加空格；也可将多行合并为一行。需要 Python 3.10 或更新版本。

### 1.1 安装与检查

已有环境：

```powershell
Set-Location D:\2026\code\teleoperation-system-retargeting
conda activate teleoperation
python -m pip install -e . --no-deps --no-build-isolation
python -m teleoperation --help
python -m teleoperation tools check-environment
```

首次创建环境时，先执行以下命令，再执行上面的激活与安装步骤：

```powershell
Set-Location D:\2026\code\teleoperation-system-retargeting
conda env create -f environment.yml
```

依赖见 `environment.yml` 和 `requirements*.txt`，已有环境无需重复创建。未安装项目时，可临时直接运行源码：

```powershell
$env:PYTHONPATH = Join-Path (Get-Location).Path 'src'
python -m teleoperation --help
```

### 1.2 这些 `$变量` 是什么，怎么配置

它们是 **PowerShell 当前终端里的变量**，用于保存设备编号、文件路径和实验名，后续命令用 `$变量名` 取值。把下面整段复制到已激活环境的 PowerShell 执行即可；不是写入 Python 文件，也不会自动保存到配置文件。

摄像头需要 MediaPipe 检测模型 `hand_landmarker.task`；身体同步采集还需要 `pose_landmarker_lite.task`。模型需自行准备，程序不会自动下载。先放到 `datasets/`，或将下面路径改为模型所在的完整路径。

```powershell
$session = Get-Date -Format 'yyyyMMdd_HHmmss'
$camera = 0
$device = 'cuda'  # 无 CUDA 时改为 'cpu'
$handAsset = 'datasets/hand_landmarker.task'
$poseAsset = 'datasets/pose_landmarker_lite.task'
$raw = "datasets/raw/world_$session.h5"
$aligned = "datasets/raw/aligned_world_$session.h5"
$run = "world_$session"
$checkpointRoot = 'outputs/hand_retargeting/checkpoint'
$checkpoint = "$checkpointRoot/models/twohand_h5/linker/$run/model_best.pth"
$angles = "outputs/hand_retargeting/angles_$session.h5"
```

| 变量 | 含义 | 怎么配置 |
|---|---|---|
| `$session` | 本批数据编号，自动取当前时间，如 `20261011_163000` | 新采集时自动生成，也可设为 `'session01'` |
| `$camera` | 摄像头编号 | 默认 `0`；多摄像头时尝试 `1`、`2` |
| `$device` | 重定向模型的训练与推理设备 | CUDA 可用设 `'cuda'`，否则设 `'cpu'` |
| `$handAsset` | MediaPipe 手部检测模型路径 | 指向已存在的 `.task` 文件；采集和实时检测使用 |
| `$poseAsset` | MediaPipe 身体检测模型路径 | 仅 4.1 身体采集使用；只用手部时无需准备 |
| `$raw` | 原始采集 H5 的输出路径 | 新采集使用尚不存在的文件名 |
| `$aligned` | 对齐 H5 路径，后续训练/导出的输入 | 新采集自动生成；使用已有数据时改为实际 `aligned_*.h5` |
| `$run` | 共享训练的实验名，也是输出目录名 | 可改为 `'world_test_v2'`；使用已有权重时填写对应实验名 |
| `$checkpointRoot` | 训练权重和日志的根目录 | 默认保留，也可改为其他可写目录 |
| `$checkpoint` | 共享模型最佳权重路径 | 训练后生成的 `model_best.pth`；已有模型可直接填完整路径 |
| `$angles` | 推理导出的角度 H5 路径 | 共享模型和双模型均导出到此处，供后续仿真回放 |

双引号中的 `$session`、`$run` 会在赋值时展开为实际值。**修改 `$session`、`$run` 或 `$checkpointRoot` 后，要重新执行依赖它们的路径赋值行**；重新打开终端也要重新定义变量。路径可用相对路径或完整路径，相对路径从仓库根目录计算。

首次使用主要检查 `$camera`、`$device`、`$handAsset`，其他路径可先保留。检查 GPU 能否用于 CUDA：

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

返回 `True` 可使用 `'cuda'`，返回 `False` 将 `$device` 改为 `'cpu'`。

再检查检测模型与摄像头：

```powershell
Test-Path $handAsset
python -m teleoperation tools check-camera
```

- `Test-Path $handAsset`：检查该路径是否存在，返回 `True/False`；不会加载模型。返回 `False` 时先放好模型文件或修改 `$handAsset`。
- `python -m teleoperation tools check-camera`：打开 **0 号摄像头**显示画面，按 `q` 关闭。当前命令固定使用 `0`，不读取 `$camera`；实际采集/实时命令通过 `--camera-index $camera` 选择设备。

仅训练或回放已有文件时，无需执行摄像头检查，也无需 MediaPipe 检测模型。

## 2. 离线：采集到训练、推理和仿真

### 2.1 采集手部数据

保存原始 21 点，同时自动生成训练用 palm-local 25 点文件。保持双手可见，录制张手、握拳和各指弯曲等动作。

```powershell
python -m teleoperation hand record `
  --landmark-space world --hand-side both `
  --camera-index $camera --model-asset-path $handAsset `
  --width 640 --height 480 --fps 30 --frames 900 `
  --output $raw --aligned-output $aligned
```

`--frames 900` 采集 900 帧；改为 `0` 持续录制。按 `q`、`Esc`、关闭预览窗口或 `Ctrl+C` 停止并保存。`--no-preview` 关闭预览，`--hand-side left/right` 只录指定手。

自动命名时，用这一条替代上面的命令：

```powershell
python -m teleoperation hand record `
  --landmark-space world --hand-side both --frames 900 `
  --camera-index $camera --model-asset-path $handAsset --output-dir datasets/raw
```

生成 `visual_hand_data_both_<时间>.h5` 和 `aligned_visual_hand_data_both_<时间>.h5`；将 `$aligned` 改为实际对齐文件路径再训练。`--output` 与 `--output-dir` 二选一。

### 2.2 对齐已有原始数据

2.1 正常结束后已自动对齐，跳过此步。只有已有原始 H5 或自动对齐未完成时，才另存对齐文件：

```powershell
python -m teleoperation hand align `
  --input $raw --output $aligned --landmark-space world
```

输入须含米制 world 字段；不能重复对齐已对齐文件。原始文件保留，输出路径须尚不存在。

### 2.3 训练：共享模型或左右手独立模型

两种训练方式在这里选择，随后进入 2.4 推理和 2.5 仿真。输入连续三帧 `(3,25,3)`，输出每手 18 维角度；通过机器人 FK 和几何损失训练，无需机器人角度标签。

| 方式 | 训练数据 | 权重 |
|---|---|---|
| 共享训练 | 一个双手对齐 H5，左右手共同训练 | 一份 `model_best.pth` |
| 独立训练 | 同一双手 H5，或各自的单手对齐 H5 | `left/`、`right/` 各一份 `model_best.pth` |

**方式 A：左右手共享训练**

```powershell
python -m teleoperation hand train `
  --input $aligned --run-name $run --hand-side shared `
  --checkpoint-root $checkpointRoot --device $device `
  --epochs 100 --batch-size 64 --learning-rate 0.0001 `
  --val-ratio 0.2 --early-stopping-patience 20 --seed 1234
```

**方式 B：左右手分开训练**

先定义独立实验名、两侧训练数据和权重路径。默认两侧使用同一个双手 H5；`--hand-side` 会筛选对应手的数据。

```powershell
$separateRun = "${run}_separate"
$leftAligned = $aligned
$rightAligned = $aligned
$leftCheckpoint = "$checkpointRoot/models/twohand_h5/linker/$separateRun/left/model_best.pth"
$rightCheckpoint = "$checkpointRoot/models/twohand_h5/linker/$separateRun/right/model_best.pth"
```

若使用你分别采集的左、右文件，将上面的输入改为：

```powershell
$leftAligned = 'datasets/raw/aligned_visual_hand_data_left_20261011_155019.h5'
$rightAligned = 'datasets/raw/aligned_visual_hand_data_right_20261011_155429.h5'
```

然后依次训练左手、右手：

```powershell
python -m teleoperation hand train `
  --input $leftAligned --run-name $separateRun --hand-side left `
  --checkpoint-root $checkpointRoot --device $device `
  --epochs 100 --batch-size 64 --learning-rate 0.0001 `
  --val-ratio 0.2 --early-stopping-patience 20 --seed 1234

python -m teleoperation hand train `
  --input $rightAligned --run-name $separateRun --hand-side right `
  --checkpoint-root $checkpointRoot --device $device `
  --epochs 100 --batch-size 64 --learning-rate 0.0001 `
  --val-ratio 0.2 --early-stopping-patience 20 --seed 1234
```

`$separateRun` 是独立模型实验名，`$leftAligned/$rightAligned` 是各侧训练输入，`$leftCheckpoint/$rightCheckpoint` 是训练后生成的权重。修改实验名或根目录后，重新设置两侧权重路径。单手文件只训练对应一侧，双手推理需要两份权重齐全。

两种方式默认均从头训练，按时间划分训练/验证数据，并排除缺手或无效窗口。输出位置：

| 输出 | 位置 |
|---|---|
| 共享模型 | `$checkpointRoot/models/twohand_h5/linker/$run/` |
| 独立左/右模型 | `$checkpointRoot/models/twohand_h5/linker/$separateRun/left/`、`right/` |
| 权重与指标 | 上述各目录的 `model_best.pth`、`model_last.pth`、`epoch_metrics.csv` |
| 日志 | `$checkpointRoot/logs/twohand_h5/linker/` 下相同实验名和手侧目录 |

`model_best.pth` 为验证损失最低的权重；`model_last.pth` 为最后完成一轮的权重。

已有权重初始化新实验时，给对应训练命令加 `--init-checkpoint`。例如共享模型：

```powershell
python -m teleoperation hand train `
  --input $aligned --run-name "${run}_finetune" --hand-side shared `
  --checkpoint-root $checkpointRoot --device $device `
  --init-checkpoint $checkpoint --epochs 100 --batch-size 64 --learning-rate 0.0001
```

独立训练分别使用 `--init-checkpoint $leftCheckpoint`、`--init-checkpoint $rightCheckpoint`。它只加载网络权重，优化器和轮次重新开始；新实验推理时需改为新权重路径。

### 2.4 离线推理：共享模型或左右手独立模型

读取对齐 H5 和训练权重，生成供 2.5 仿真回放的 `$angles`。下面两种命令选对应的一种执行。

**方式 A：共享模型推理**

```powershell
python -m teleoperation hand export `
  --input $aligned --checkpoint $checkpoint --output $angles `
  --device $device --batch-size 256 --scale-factor 1.0
```

**方式 B：左右手独立模型推理**

使用 2.3 生成的 `$leftCheckpoint`、`$rightCheckpoint`。如果直接使用你备注的 `world_test_v1` 已有权重，可跳过训练并先执行：

```powershell
$leftCheckpoint = 'D:/2026/code/teleoperation-system-retargeting/outputs/hand_retargeting/checkpoint/models/twohand_h5/linker/world_test_v1/left/model_best.pth'
$rightCheckpoint = 'D:/2026/code/teleoperation-system-retargeting/outputs/hand_retargeting/checkpoint/models/twohand_h5/linker/world_test_v1/right/model_best.pth'
```

随后导出：

```powershell
python -m teleoperation hand export `
  --input $aligned --output $angles --device $device `
  --left-checkpoint $leftCheckpoint --right-checkpoint $rightCheckpoint `
  --batch-size 256 --scale-factor 1.0
```

`$aligned` 是要推理的对齐文件：可以是双手文件，也可以设为 `$leftAligned` 或 `$rightAligned` 分别推理；单手文件的另一侧输出为无效。分别导出时修改 `$angles`，使用不同输出文件名。

两种方式都用下面的命令检查输出：

```powershell
python -m teleoperation hand inspect --angle-h5 $angles
```

推理选择 `--checkpoint`，或成对提供 `--left-checkpoint`、`--right-checkpoint`；不能混用。输出包含左右角度、有效标记、帧号和时间戳。每手 18 维中的第 0 维是固定占位，实际执行关节为 17 个；world 模式的 `--scale-factor` 必须为 `1.0`。

### 2.5 将重定向结果输出到 PyBullet

共享模型或独立模型都已导出到 `$angles`，后续使用相同回放命令。先检查独立 L21 双手：

```powershell
python -m teleoperation replay l21-hand `
  --file $angles --hand both --render --speed 1.0
```

再显示三种机器人的原装手，逐条执行，每次结束后再运行下一条：

```powershell
python -m teleoperation replay native-hand `
  --file $angles --robot h1_2 --hand both --render --view hands --loop 1

python -m teleoperation replay native-hand `
  --file $angles --robot gr1_t2 --hand both --render --view hands --loop 1

python -m teleoperation replay native-hand `
  --file $angles --robot g1 --hand both --render --view hands --loop 1
```

`--view full` 看整机，`--speed` 调整速度；原装手回放的 `--loop 0` 无限循环。原装手会丢弃无法表达的 L21 自由度；这里只驱动手指，手臂保持中性姿态。

将 L21 挂到机器人上展示，以及不打开窗口时的检查：

```powershell
python -m teleoperation replay mounted-hand `
  --file $angles --robot g1 --hand both --render --speed 1.0

python -m teleoperation replay l21-hand --file $angles --hand both --check
python -m teleoperation replay l21-hand --file $angles --hand both --headless-replay
python -m teleoperation replay native-hand --file $angles --robot h1_2 --hand both --report
```

## 3. 实时：摄像头到推理和仿真

### 3.1 训练模型实时推理与 FK 对比

共享模型使用 2.3 的 `$checkpoint`；独立模型使用两侧权重。显示人手关键点、模型输入和 L21 FK，选择对应命令执行。

**方式 A：共享模型实时推理**

```powershell
python -m teleoperation hand realtime `
  --landmark-space world --checkpoint $checkpoint `
  --camera-index $camera --model-asset-path $handAsset --device $device `
  --visualize --view iso --robot-radius 0.16 --frames 0
```

`--frames 0` 持续运行，须配合 `--visualize`；按 `q`、`Esc` 或 `Ctrl+C` 退出。每侧连续 3 帧有效检测后输出角度，丢手后重新积累窗口。

**方式 B：左右手独立模型实时推理**

使用 2.3 训练的两侧权重，或 2.4 设置的 `world_test_v1` 两侧权重：

```powershell
python -m teleoperation hand realtime `
  --landmark-space world --left-checkpoint $leftCheckpoint --right-checkpoint $rightCheckpoint `
  --camera-index $camera --model-asset-path $handAsset --device $device `
  --visualize --frames 0
```

只在终端运行有限帧，或保存对比图：

```powershell
python -m teleoperation hand realtime `
  --landmark-space world --checkpoint $checkpoint --device $device `
  --camera-index $camera --model-asset-path $handAsset --frames 300

python -m teleoperation hand realtime `
  --landmark-space world --checkpoint $checkpoint --device $device `
  --camera-index $camera --model-asset-path $handAsset `
  --visualize --headless --frames 300 --snapshot outputs/hand_retargeting/realtime.png
```

此入口用于推理与 FK 对比，不保存角度序列；实时 PyBullet 使用下一节。

### 3.2 训练模型实时驱动仿真

同时展示 H1-2、GR1-T2、G1 原装手，每帧推理后直接驱动仿真：

```powershell
python -m teleoperation.applications.realtime_hand_sim `
  --backend checkpoint --checkpoint $checkpoint --landmark-space world `
  --camera-index $camera --model-asset-path $handAsset --device $device `
  --scene robots --hand both --view full --sim-steps 8 --frames 0 `
  --report outputs/hand_retargeting/realtime_sim.json
```

仅显示 L21 双手：

```powershell
python -m teleoperation.applications.realtime_hand_sim `
  --backend checkpoint --checkpoint $checkpoint --landmark-space world `
  --camera-index $camera --model-asset-path $handAsset --device $device `
  --scene hands --hand both --frames 0
```

`--frames 0` 持续运行；在摄像头窗口按 `q/Esc`、关闭窗口或按 `Ctrl+C` 停止。`--no-preview` 隐藏摄像头预览，`--headless` 关闭 PyBullet 窗口。此入口目前只支持一份共享 checkpoint；双模型实时推理使用 3.1。报告保存统计信息，不保存角度 H5。

### 3.3 无需训练的几何重定向

没有 `.pth` 时可直接测试摄像头到三机器人仿真。开始时双手张开，完成每侧 15 帧零位标定。

```powershell
python -m teleoperation.applications.realtime_hand_sim `
  --backend geometric --landmark-space world `
  --camera-index $camera --model-asset-path $handAsset `
  --scene robots --hand both --calibration-frames 15 --smoothing 0.0 --frames 0
```

`--calibration-frames` 调整张手标定帧数，`--smoothing` 调整几何角度平滑。几何算法与训练模型是独立方案。默认 `--backend auto` 仅在权重缺失时选择几何后端；权重契约错误时直接报错。

录制几何角度再回放，可用独立采集入口：

```powershell
python -m teleoperation.applications.camera_record `
  --seconds 30 --camera-index $camera --model-asset-path $handAsset `
  --output-h5 "outputs/hand_retargeting/geometric_raw_$session.h5" `
  --angles-h5 "outputs/hand_retargeting/geometric_angles_$session.h5" `
  --calibration-frames 15 --smoothing 0.0

python -m teleoperation replay l21-hand `
  --file "outputs/hand_retargeting/geometric_angles_$session.h5" --hand both --render
```

这个独立入口使用 normalized 采集和几何计算，与第 2 节的 world 模型推理流程不同。

### 3.4 FFG 左手离线静态验收

从仓库根目录在 `teleoperation` 环境运行以下命令。映射示例启用四指的 MCP 和 PIP
屈伸以及拇指的 CMC 屈曲、MCP 和 IP。拇指指尖标定跨度小于 0.05 rad 时，
脚本会记录原因并将 IP 保持在 L21 参考位。准备一份左手 FFG 录制 H5 和对应的
采集标定，将两者的完整路径分别填入 PowerShell 变量。

```powershell
$ffgH5 = Read-Host 'Left FFG capture H5 path'
$ffgCalibration = Read-Host 'Left FFG calibration JSON path'
$ffgMap = 'gloves/configs/ffg_l21_left_mapping.example.json'
python -B devtools/ffg_l21_static_benchmark.py --ffg-calibration $ffgCalibration --ffg-map $ffgMap $ffgH5
python -B devtools/ffg_l21_static_benchmark.py --ffg-calibration $ffgCalibration --ffg-map $ffgMap --preview $ffgH5
python -B devtools/ffg_l21_static_benchmark.py --ffg-calibration $ffgCalibration --ffg-map $ffgMap --ik --inject-ik-failure --stride 200 $ffgH5
```

第一条命令报告角度换算、静态关节回读和异指间隙拦截。第二条命令打开 PyBullet 窗口，按
H5 时间戳播放左手姿态。可用 `--speed 0.5` 慢放，用鼠标旋转或缩放视角。
播完后窗口停在最后一帧，按 `Q` 或关闭窗口退出。第三条命令需要 SciPy，
还会用 L21 自身的 FK 目标检查 IK 求解及不可达目标的保持行为。回读误差衡量
静态仿真关节是否收到正确的目标角。用同次标定和逐指动作核对实际通道方向与截断情况。
通道选择、上游方法和离线对比见 [FFG 到 L21 映射调研](docs/ffg-l21-mapping.md)。

### 3.5 FFG 原装手仿真验收

在仓库根目录使用含 PyBullet 和 h5py 的 `teleoperation` 环境。以下命令按原始 H5
时间戳，在同一个 PyBullet 场景回放 H1-2、GR1-T2 和 G1 的原装手。

```powershell
$env:PYTHONPATH = "$PWD/src;$PWD/gloves/src"
$ffgH5 = "gloves/outputs/sessions/ffg_left_20261126_165229.h5"
python -B -m teleoperation.applications.ffg_native_replay $ffgH5 --report outputs/ffg_native_acceptance.json
python -B -m teleoperation.applications.ffg_native_replay $ffgH5 --preview
```

将 `$ffgH5` 指向自己的录制即可复验。默认读取 H5 内嵌标定，可用
`--left-calibration` 或 `--right-calibration` 指定对应手套的 JSON。预览按 `Q` 退出，
`--speed 0.5` 可慢放。退出码 0 表示完成回放，三台机器人的已录制侧均有有效命令和实测运动，
未录制侧的目标保持参考位。JSON 按机器人和侧别报告绑定、帧数、关节行程和最大回读误差。

各手的开合端点见 [映射配置目录](gloves/configs/)。H1-2 和 GR1-T2 的从动关节按各自
URDF 联动。G1 的食指和中指分别控制两节。端点是仿真初值，拇指旋转的方向和幅度需用隔离动作确认。

### 3.6 FFG 实时驱动原装手

把手套接到电脑，从仓库根目录运行统一的 `robot control`。将串口和标定路径换成当前手套的实际值。
PyBullet 窗口会显示三台原装手的动作。

```powershell
$env:PYTHONPATH = "$PWD/src;$PWD/gloves/src"
$ffgPort = Read-Host '左手套串口'
$ffgCalibration = 'gloves/outputs/calibration/ffg_left_calibration_20261126_165224.json'
python -B -m teleoperation robot control `
  --source ffg --robots h1_2 gr1_t2 g1 --parts hands --side left `
  --left-port $ffgPort --left-calibration $ffgCalibration
```

单台机器人使用 `--robot g1`、`--robot h1_2` 或 `--robot gr1_t2`。双手使用
`--side both`，再提供 `--right-port` 和 `--right-calibration`。关闭 PyBullet 窗口或
按 `Ctrl+C` 停止。窗口由统一入口自动打开。

使用 `--headless --frames 300 --report outputs/ffg-live.json` 可执行有帧数限制的无窗口验收。
报告按侧记录有效样本、重复、失效和超时计数以及已接收样本的最大年龄。默认样本超时为
100 ms，可用 `--ffg-age-ms` 调整。失联侧保持最后一次接受的关节目标。
`--record-results outputs/ffg-live.h5` 保存已下发的命令，可交给 `robot replay`。

## 4. 扩展：身体采集、双臂和任务仿真

### 4.1 同步采集手部与肩、肘、腕

需要 `$poseAsset` 文件。保存 normalized/world 手部及身体点，不自动对齐；手部训练前执行 `hand align`。

```powershell
Test-Path $poseAsset
$bodyRaw = "outputs/hand_body_capture/body_$session.h5"
$bodyAligned = "outputs/hand_body_capture/aligned_body_$session.h5"

python -m teleoperation hand record-world `
  --camera-index $camera --model-asset-path $handAsset --pose-model-asset-path $poseAsset `
  --width 640 --height 480 --fps 30 --max-fps 5 --frames 300 `
  --pose-min-visibility 0.2 --output $bodyRaw

python -m teleoperation hand align `
  --input $bodyRaw --output $bodyAligned --landmark-space world
```

`--max-fps` 限制实际采集频率，`0` 取消限速。将第 2 节的 `$aligned` 改为 `$bodyAligned` 可训练手部。手与身体 world 原点不同；身体数据还需坐标、单位和时间戳适配才能用于双臂 IK。

### 4.1.1 TRON2A 摄像头中性姿态标定（第 1 步）

`dual calibrate-camera` 使用同一摄像头帧和同一原始 Unix 毫秒检测时间戳获取 Hands 与 Pose，另外用单调时钟产生相对秒时间。只预览骨架、采集中性姿态和保存 JSON，不驱动机器人；TRON2A 参考末端由 URDF FK 计算，不依赖 mesh。

下面是一组**用于标定流程审核的配置示例**。关节顺序为近端 pitch/roll/yaw、elbow、腕部 yaw/pitch/roll，单位为弧度；旋转按行展开。示例单位旋转和尺度不是测出的相机外参，关节姿态只验证 URDF 限位，不保证碰撞安全。实际坐标映射、工作空间和参考姿态需按安装情况设置。

```powershell
python -m teleoperation dual calibrate-camera --help

python -m teleoperation dual calibrate-camera `
  --camera-index 0 `
  --model-asset-path datasets/hand_landmarker.task `
  --pose-model-asset-path datasets/pose_landmarker_lite.task `
  --urdf assets/tron2-robot-description/tron2a/DACH_TRON2A/urdf/robot.urdf `
  --output outputs/calibration/tron2a_camera_neutral.json `
  --safe-q-left 0 0 0 -0.5 0 0 0 --safe-q-right 0 0 0 -0.5 0 0 0 `
  --rotation 1 0 0 0 1 0 0 0 1 --scale 1 1 1 `
  --workspace-min -1 -1 -1 --workspace-max 1 1 1 `
  --samples 60 --pose-min-visibility 0.7 --stability-tolerance 0.015 `
  --min-elbow-bend 10 --max-elbow-bend 100 --max-sample-gap 0.5 `
  --timeout 120 --max-frames 3000

python -c "from teleoperation.retargeting.arm.calibration import ArmCalibration; c=ArmCalibration.load('outputs/calibration/tron2a_camera_neutral.json'); print(c.human_neutral_wrist, c.metadata['extrinsics_calibrated'])"
```

摄像头打开后自动开始计数。左右手臂均需肩、肘、腕 world 数据完整且达到可见度阈值，双肘稍屈。稳定性使用每侧肘、腕相对本侧肩部的位置，窗口内与均值的最大距离不超过 `--stability-tolerance`（米）。遮挡、低可见度、伸直/过度弯肘或采集间断会清空窗口；运动超过阈值从当前帧重新计数。默认连续 60 帧通过后保存并关闭；按 q、Esc、关闭窗口或 Ctrl+C 取消且不保存。输出已存在会在打开摄像头前拒绝；再次运行选择新文件名。`--no-preview` 可关闭窗口。

标定保存 `human_neutral_wrist = mean(wrist_world - shoulder_world)`，保留各侧 FK 参考位姿、配置的旋转/尺度/额外偏移、工作空间、安全参数、URDF 关节限位及采样帧号和两种时间。`extrinsics_calibrated=false` 明确表示没有自动估计完整相机外参；手部安装位姿为未标定的单位占位值。第 2 步的摄像头入口使用肩部相对的 Pose world 米制坐标；实时控制统一使用下节的 `robot control`。

合成验收样例：[tron2a_camera_neutral.synthetic.json](tests/fixtures/tron2a_camera_neutral.synthetic.json)，使用合成肩肘腕及真实 TRON2A URDF FK，不能替代现场标定。其左右参考腕为 `[0, 0.45, -0.15]` 和 `[-0.1, 0.45, -0.1]` 米。测试命令（未安装 editable 包时先执行 `$env:PYTHONPATH = (Join-Path (Get-Location) 'src')`）：

```powershell
python -m unittest tests.test_mediapipe_input tests.test_pose_mediapipe tests.test_mediapipe_tron2a
python -m unittest discover -s tests
```

人工审核：确认未镜像预览的左右标记；遮挡一侧时只有该侧状态失效、恢复后重新计数；稳定稍屈肘能生成并重新加载 JSON；取消不保存；取消或完成后换输出文件名再次启动摄像头。真实摄像头和窗口验收需现场执行。第 1 步仅采集标定；以下第 2 步通过统一入口驱动仿真。

### 4.1.2 统一入口驱动 TRON2A 双臂和 L21 双手

先运行 4.1.1 的 `dual calibrate-camera` 采集真人标定。四种机器人现在共用
`robot control` 的采集、会话、手部工厂、命令执行及录制流程。TRON2A 双臂仍使用
经标定的 Pose world 映射、Robotics Toolbox LM IK 和独立的速度/加速度安全控制。
`--arm-ik-solver paper/pybullet` 仅配置 H1-2、GR1-T2、G1。

```powershell
$python = 'D:\Anaconda\envs\teleoperation\python.exe'
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
& $python -B -m teleoperation robot control `
  --robot tron2a_l21 --source camera --parts both --side both --backend dex `
  --tron2a-urdf assets/tron2-robot-description/tron2a/DACH_TRON2A/urdf/robot.urdf `
  --tron2a-calibration outputs/calibration/tron2a_camera_neutral.json `
  --tron2a-orientation-mode fixed --geometry simplified --preview `
  --model-asset-path datasets/hand_landmarker.task `
  --pose-model-asset-path datasets/pose_landmarker_lite.task `
  --record-results outputs/robot/tron2a_commands.h5 `
  --report outputs/robot/tron2a_control.json
```

已有 `assets/Tron2a/` 时可显式改用 `--tron2a-urdf assets/Tron2a/urdf/robot.urdf`。
`--parts arms/hands/both` 选择控制部位，`--side left/right/both` 选择侧别。
仅控制手时省略 `--tron2a-calibration` 和 `--tron2a-urdf`；仅控制手臂无需 NN 权重。
将 `--robot tron2a_l21` 换成 `--robots g1 tron2a_l21`，可用一次相机采集在一个物理场景中驱动两台机器人。
TRON2A 的默认基座高度为 0.8 m；标定映射仍在机器人基座坐标系中执行。

`--backend dex` 使用统一的 L21 原生向量优化，无需权重。
NN 模式改用 `--backend nn --hand-checkpoint l21 <L21-shared-model.pth>`。
此权重必须属于统一的掌长归一化 shared 格式；旧 L21 18 维共享或左右成对权重不能直接用于新入口。
三帧预热、单侧丢手清空窗口、关节滤波和限速均复用统一流程。

`--tron2a-orientation-mode fixed/forearm` 默认 fixed；`--pose-min-visibility` 默认取自标定。
短时丢 Pose 制动，持续丢失后平缓回 `safe_q`；记录分别使用 `braking` 和 `returning` 状态，
不会把这些安全动作标成当前有效跟踪。单侧手臂、另一侧手臂及手指独立更新。
相机预览不镜像，显示原始手部/手臂骨架与 TRON2A 控制状态；q、Esc、关闭窗口或 Ctrl+C 可退出。
`--headless` 关闭仿真 GUI，使用时省略 `--preview`。

`--geometry full` 加载完整网格，缺失时报错；simplified 保留运动链与惯性、替换网格并关闭 TRON2A 主体碰撞，
只适合运动学验证，不能据此验收抓取接触。L21 通过标定的安装变换实际挂载，安装偏移需人工确认。
真人标定只采集中性参考，不自动估计完整相机外参，也不自动测量手部安装位姿。

### 4.1.3 统一命令录制与回放

新录制格式为 `robot_command_results_v3`，保存实际接受的部位关节命令、传感器时间、控制时间、
执行回执、物理步数、基座位置、安全参考、手部安装变换、标定和权重身份以及分离的 IK/命令 FK/实际跟踪误差统计。
读取端兼容 v1/v2。新录制使用：

```powershell
& $python -B -m teleoperation robot replay --robot tron2a_l21 `
  --input outputs/robot/tron2a_commands.h5 --geometry simplified --headless
```

回放直接执行已记录命令，不重新采集、推理或求解 IK。
旧 `dual camera` 和 `dual realtime` 实时命令已移除。标定采集和下一节的旧 48 维文件导出/回放继续提供。

自动验证：`python -B -m unittest tests.test_mediapipe_tron2a tests.test_native_control_alignment`，
以及 `python -B -m unittest discover -s tests`。测试使用 `tests/fixtures/tron2a.urdf` 的固定版本 URDF，
覆盖标定、映射、IK、安全状态、共享物理、手部 NN/Dex、录制回放和异常释放。
现场仍需确认左右方向、连续性、遮挡恢复、延迟、完整模型外观和实际安装位置。

### 4.2 TRON2A 双臂离线导出与回放

先准备符合 [数据契约](docs/contracts.md) 的上身观测 H5、同帧号和秒时间戳的手部角度 H5、实际标定 JSON。仓库目前没有 `configs/tron2a_dach_calibration.example.json`，标定字段以 `src/teleoperation/retargeting/arm/calibration.py` 的 `ArmCalibration.load()` 为准。

以下是待提供文件的路径，须改成实际文件；普通 `record-world` 文件不能直接代替已适配的 `$observations`。

```powershell
$observations = 'outputs/dual/observations.h5'
$dualAngles = 'outputs/dual/hand_angles.h5'
$calibration = 'outputs/calibration/tron2a.json'
$urdf = 'assets/tron2-robot-description/tron2a/DACH_TRON2A/urdf/robot.urdf'
$commands = 'outputs/dual/commands.h5'

python -m teleoperation dual export `
  --observations $observations --angle-h5 $dualAngles `
  --calibration $calibration --urdf $urdf --output $commands

python -m teleoperation dual replay `
  --command-h5 $commands --calibration $calibration --urdf $urdf --fps 30
```

输出是 TRON2A 双臂 14 维加 L21 双手 34 维的 48 维命令，不能直接用于 H1-2、GR1-T2、G1 原生动作回放。

### 4.3 实时入口迁移

原适配器实时命令已退役。真人摄像头遥操作统一使用 4.1.2 的 `robot control`；
旧观测与角度 H5 的离线导出继续使用 4.2，不将历史文件伪装成带真实执行回执的新录制。

### 4.4 仿真任务与原生动作回放

任务入口使用演示控制器；手部重定向展示使用 2.5 或 3.2。

```powershell
# PyBullet 任务演示，保存 episode 观测
python -m teleoperation sim run `
  --task pushcube --robot h1_2 --demo --data-dir outputs/sim

# 无窗口、无记录运行单次任务
python -m teleoperation sim run --task pushcube --robot h1_2 --no-render --no-record

# Level 1 任务基准测试
python -m teleoperation sim run --benchmark --robot g1 --trials 5 --no-render --no-record

# 关节展示
python -m teleoperation sim demo-joints

# 回放仓库自带原生动作样例
python -m teleoperation replay actions `
  --file datasets/samples/actions_demo_h1_2.h5 --robot h1_2 --render

# 生成原生动作文件并在无窗口模式运行
python -m teleoperation replay actions `
  --dummy --steps 120 --robot g1 --no-render --save-actions outputs/sim/actions_g1.h5
```

`replay actions` 读取动作序列；`sim run` 记录的 episode 主要保存观测，格式不同。原生动作维数：H1-2 为 38、GR1-T2 为 36、G1 为 28。

## 5. 在哪里修改参数

**临时调整：改命令行参数或 1.2 的变量。永久调整：改下面的默认配置。** 数据坐标契约、权重和网络结构必须匹配。

### 5.1 常用命令参数

| 环节 | 参数 | 默认值或用途 |
|---|---|---|
| 手部采集 | `--camera-index`、`--width`、`--height`、`--fps` | `0 / 640 / 480 / 30` |
| 手部采集 | `--frames`、`--hand-side`、`--output`、`--aligned-output` | 默认持续录制、双手；指定输出文件 |
| 身体采集 | `--frames`、`--max-fps`、`--pose-min-visibility` | `30 / 5.0 / 0.2` |
| 训练 | `--epochs`、`--batch-size`、`--learning-rate` | `100 / 64 / 0.0001` |
| 训练 | `--val-ratio`、`--early-stopping-patience`、`--seed` | `0.2 / 20 / 1234` |
| 训练 | `--hand-side`、`--run-name`、`--checkpoint-root` | 模型手侧、实验名、输出根目录 |
| 推理 | `--checkpoint` 或双侧 checkpoint | 选择实际训练权重 |
| 导出 | `--batch-size`、`--device`、`--output` | 默认批次 `256`，设备 `auto/cpu/cuda` |
| 实时 FK | `--view`、`--robot-radius`、`--frames` | `iso / 0.16 / 300`；world 使用米制显示比例 |
| 实时仿真 | `--backend`、`--scene`、`--sim-steps` | `auto / robots / 8` |
| 几何后端 | `--calibration-frames`、`--smoothing` | `15 / 0.0` |
| 回放 | `--render`、`--hand`、`--speed` | 打开窗口、手侧、播放速度 |
| 原装手回放 | `--limit-mode`、`--view`、`--loop` | `clamp / full / 1` |
| 双臂 | `--calibration`、`--urdf`、`--adapter` | 标定文件、机器人模型、输入适配器 |

`hand train/export` 默认设备 `auto`；实时入口只接受 `cpu/cuda`，默认 `cpu`。本 README 用 `$device` 显式统一设置。

### 5.2 默认配置与实现位置

| 要修改的内容 | 文件与位置 |
|---|---|
| 训练轮次、批次、学习率、验证比例、早停 | [config.py](src/teleoperation/retargeting/hand/config.py) → `TrainingConfig` |
| 优化器、调度器、梯度裁剪、损失权重 | 同文件 → `weight_decay`、`optimizer_eps`、`scheduler_*`、`gradient_clip_norm`、`loss_weights` |
| 网络层数、嵌入维度、注意力头数 | 同文件 → `ModelConfig`；实现见 [transformer.py](src/teleoperation/retargeting/hand/transformer.py) |
| 默认设备、摄像头编号、导出批次、FK 显示范围 | 同文件 → `RuntimeConfig` |
| 统一 CLI 选项、采集分辨率等默认值 | [schemas.py](src/teleoperation/cli/schemas.py) → 对应命令函数 |
| 模型、数据、URDF 默认路径 | [paths.py](src/teleoperation/paths.py) |
| 实时仿真、几何标定、预览默认值 | [realtime_hand_sim.py](src/teleoperation/applications/realtime_hand_sim.py) → `build_parser()` |
| 独立几何采集默认值 | [camera_record.py](src/teleoperation/applications/camera_record.py) → `build_parser()` |
| 数据窗口、训练/验证划分、优化过程 | [dataset.py](src/teleoperation/learning/dataset.py)、[trainer.py](src/teleoperation/learning/trainer.py)、[training.py](src/teleoperation/applications/training.py) |
| 损失公式 | [losses.py](src/teleoperation/learning/losses.py) → `hand_loss()` |
| 三帧、25 点、18 维等共享常量 | [constants.py](src/teleoperation/contracts/constants.py) |
| 坐标对齐、几何求角、角度滤波 | `src/teleoperation/retargeting/hand/` 下的 `alignment.py`、`geometric.py`、`postprocessing.py` |
| 原装手映射和限位处理 | [native_hand.py](src/teleoperation/robots/native_hand.py) |
| 双臂坐标、工作空间、超时、加速度 | 实际标定 JSON；字段见 [calibration.py](src/teleoperation/retargeting/arm/calibration.py) |
| 物理环境、机器人加载、任务 | `src/teleoperation/simulation/` 下的 `environment.py`、`robot_loader.py`、`tasks/` |

`loss_weights` 默认 `(500,500,10,500,0.01,500)`，依次对应 `vec/pos/collision/thumb/tip_distance/thumb2`。未开放 CLI 的设置在配置文件修改；改变网络结构后需重新训练或使用结构兼容权重。

## 6. 坐标兼容与诊断

新采集、实时手部和实时仿真默认 **world 米制模式**，尺度固定 `1.0`。训练/导出由对齐 H5 声明确定模式；world 数据需要 world 权重，旧 normalized 权重不能混用。

| 模式 | 对齐契约 | 实时省略权重时的默认实验目录 |
|---|---|---|
| `world` | `mediapipe_world_palm_local_to_l21_v1` | `world_palm_local_v1` |
| `normalized` | `palm_local_to_l21_v1` | `palm_local_v2` |

默认实验目录在 `outputs/hand_retargeting/checkpoint/models/twohand_h5/linker/` 下。本文显式使用 `$checkpoint`，自定义实验不会自动成为默认权重。

旧 normalized 数据使用独立流程；先将变量改成实际文件路径：

```powershell
$oldRaw = 'datasets/raw/visual_hand_data_left_20261009_200808.h5'
$oldAligned = "outputs/hand_retargeting/aligned_normalized_$session.h5"
$oldCheckpoint = 'outputs/hand_retargeting/checkpoint/models/twohand_h5/linker/palm_local_v2/model_best.pth'

python -m teleoperation hand align `
  --input $oldRaw --output $oldAligned --landmark-space normalized

python -m teleoperation hand export `
  --input $oldAligned --checkpoint $oldCheckpoint `
  --output "outputs/hand_retargeting/angles_normalized_$session.h5" --device $device

python -m teleoperation hand realtime `
  --landmark-space normalized --checkpoint $oldCheckpoint --device $device `
  --camera-index $camera --model-asset-path $handAsset --visualize --frames 0
```

查询完整参数，或在完成双模型训练后检查 FK、损失和梯度：

```powershell
python -m teleoperation hand record --help
python -m teleoperation hand train --help
python -m teleoperation hand export --help
python -m teleoperation hand realtime --help
python -m teleoperation.applications.realtime_hand_sim --help
python -m teleoperation replay native-hand --help
python -m teleoperation dual --help

python -m teleoperation tools verify-p0 `
  --input $aligned --left-checkpoint $leftCheckpoint --right-checkpoint $rightCheckpoint

python -m teleoperation tools show-robots
python -m teleoperation tools show-all-hands --file $angles
```

补充说明：[数据契约](docs/contracts.md)、[米制采集](docs/world-landmark-capture.md)、[架构](docs/architecture.md)、[阶段汇报材料](present/README.md)。生产代码在 `src/teleoperation/`，完整流程入口在 `applications/`。
