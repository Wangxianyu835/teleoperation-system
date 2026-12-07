# 明天早上（VR 列）—— 照着点，90 格跑完

> 昨晚已经把代码写好并用**假的 AVP 录制**验证过整条链路（采集→重定向→IK→抓取→判据→报告→图库）。
> 头显一开就能跑真机。

## 每次新开终端，先贴这三行

```powershell
cd F:\simulation_platform
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
$py="E:\cache\envs\teleop-pin\python.exe"
```

**每次开新进程前，先在 AVP 上把 Tracking Streamer 停止 → 重新 Start**（它没有客户端就停流）。

## 0. 三条命令自检（2 分钟）

```powershell
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
$py="E:\cache\envs\teleop-pin\python.exe"

# ① 数据流（不需要开仿真；20 s 内连不上会直接print排查清单）
& $py -m teleoperation.inputs.visionpro_frames --ip <AVP地址> --frames 60

# ② 看效果（开窗口，15 s）
& $py vr\run_vr_quickcheck.py --vr-ip <AVP地址> --task pickcube --robot g1 --seconds 15

# ③ 单任务（写报告 + 图）
& $py vr\run_vr_task.py --task-number 1 --robot g1 --vr-ip <AVP地址>
```

读数怎么判断：

| 读数 | 正常 | 不对时先查 |
|---|---|---|
| `hand%` | > 60% | 手出视野 / 头显抖动 / 热点丢包 |
| `wrist res` | 30–80 mm | > 150 mm：够不着，或 `cal=ok` 没出现 |
| `joint travel` | > 0.5 rad | ≈ 0：手臂没动 → 回 ① 看数据流 |
| `grasp attaches` | ≥ 1（抓取任务） | 0：没夹住 / 没焊上（看 `grasp_rejected_distance`） |

## 1. 试水（10 分钟）

```powershell
& $py vr\run_vr_all.py --vr-ip <AVP地址> --robots g1 --tasks 1-3 --headless
```

三格都跑完、`vision_0X_*.json` 都出现 → 进下一步。

## 2. 全量 90 格（3–4.5 小时，可断点续跑）

```powershell
& $py vr\run_vr_all.py --vr-ip <AVP地址> --headless
```

- 顺序默认 `h1_2 → gr1_t2 → g1`；想先跑快的就 `--robots g1 h1_2 gr1_t2`
- 想开窗口看就**去掉** `--headless`
- 随时 Ctrl+C，**下次自动跳过已完成的格子**（`.done` 标记）
- 某几格重跑：`--robots g1 --tasks 5,7 --force`
- 跑完自动打印成功率表 + 失败清单

产物：

```text
outputs/paper_eval/vr30_20261207[_<robot>]/vision_NN_<task>.json + telemetry_...
paper_figures/vr_<robot>/task_NN_<task>/{process/start,grasp,lift,release,final,legacy}
```

## 3. 跑完把这三样发我

1. `vr\run_vr_all.py` 最后那张汇总表（截图或复制）；
2. `outputs/paper_eval/vr30_20261207*/vision_*.json` 里 `success` 为 false 的那几格的 `camera` 段；
3. 任意一格的 `paper_figures/vr_<robot>/task_NN_*/process/grasp/*.png`。

我按这三样出 **VR 列 vs Vision 列 vs 论文 Vision 列** 的对比表 + 三条可比性声明。

## 3.5 方向不对时的一键切换（不用改代码）

```powershell
$env:VR_AXIS_MODE="avp"       # 默认：佩戴者右手 = 画面左（和相机列同口径）
$env:VR_AXIS_MODE="mirror"    # 左右镜像反了时用
$env:VR_AXIS_MODE="identity"  # 完全不做坐标变换（调试用）
$env:VR_ARM_SOURCE="head"     # 默认：头显+腕估肩（跟踪最好）
$env:VR_ARM_SOURCE="forearm"  # 用 AVP 前臂关节（手臂会一直伸直，通常不用）
```

## 4. 出问题时的快速定位

| 现象 | 原因 | 处理 |
|---|---|---|
| 命令 20 s 后报「连不上 Apple Vision Pro」 | AVP 没 Start / 不同网络 / 地址错 / 防火墙 | 按报错里的①②③④逐条查 |
| `--ip` 通了但 `right_wrist=None` | Tracking Streamer 没送手腕（`is_tracked` 假） | AVP 上重开 Start；手抬到胸前 |
| 手臂乱甩 / 肘的方向怪 | 前臂关节缺失时退化成合成肘 | 告诉我，我改 `SHOULDER_FROM_HEAD_M` |
| 任务跑满 120 s 不动 | 手没被跟踪（`hand%` < 30%） | 回 ① |
| 某格崩了（exit≠0） | 报告缺失 | `--tasks N --force` 单独重跑，把日志尾部发我 |

## 5. 报告口径（别忘了）

- 手臂 IK 是我们自己的（AVP 前臂 + 本项目 IK），**不是**论文的 PINK → 必须声明；
- 被试 3 人 × 每任务 1 trial（论文 4 人多次）→ 只报 Wilson 区间，不做显著性检验；
- 场景层会把物体摆进可达带（和相机列同一套）→ 论文用原始摆放，需声明。
