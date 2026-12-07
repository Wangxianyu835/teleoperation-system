# VR 列（Apple Vision Pro）的跑法

## 每次新开终端，先贴这三行

```powershell
cd F:\simulation_platform
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
$py="E:\cache\envs\teleop-pin\python.exe"
```

**每次开新进程前，先在 AVP 上把 Tracking Streamer 停止 → 重新 Start**（它没有客户端就停流）。

## 队友从这里开始（三步）

```powershell
cd <你的仓库目录>
git fetch origin feat/vision-30task-g1-20261206
git checkout feat/vision-30task-g1-20261206
.\vr\start.ps1 -Ip <Tracking Streamer 显示的地址>
```

`start.ps1` 自己拼 `PYTHONPATH`、校验参数、调用下面的脚本 —— 不用记环境变量。
没有头显时用录制回放验证代码链路：`.\vr\start.ps1 -H5 outputs\tmp_probe\fake_vr.h5 -NoWindow`。

| 命令 | 用途 |
|---|---|
| `.\vr\start.ps1 -Ip <IP>` | 看效果：开窗口 + 一屏读数（默认 g1 / pickcube / 15 s） |
| `.\vr\start.ps1 -Ip <IP> -Action task -TaskNumber 1` | 跑一个任务，产出报告 + 遥测 + 图库 |
| `.\vr\start.ps1 -Ip <IP> -Action all -Robots g1 h1_2 gr1_t2 -Headless` | 3 台 × 30 个任务批量（断点续跑） |

## 三个底层脚本

| 脚本 | 用途 |
|---|---|
| `vr\run_vr_quickcheck.py` | **先看效果**：AVP 驱动一个任务，开窗口 + 一屏读数（帧率/手有效率/腕残差/关节行程/抓取次数） |
| `vr\run_vr_task.py` | 跑**一个**编号任务的 VR 版本，产出报告 + 遥测 + 图库，和相机列完全分开 |
| `vr\run_vr_all.py` | **3 台机器人 × 30 个任务**批量跑，断点续跑，跑完出汇总表 |

和相机列的区别只有一个：数据采集换成 Apple Vision Pro。判据、抓取、报告、图库全部复用。

## 0. 前置（AVP 侧）

1. AVP 打开 **Tracking Streamer**，电脑和 AVP 在同一个网络（手机热点也行）；
2. 点 Start，记下它显示的地址（形如 `192.168.1.100`）；
3. PC 防火墙放行 `python.exe`（专用网络）；
4. 自检数据流：

```powershell
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
& E:\cache\envs\teleop-pin\python.exe -m teleoperation.inputs.visionpro_frames --ip 192.168.1.100 --frames 60
```

看到 `frame 10 ... right_wrist=[x, y, z]` 就说明通了。

## 1. 看效果（30 秒）

```powershell
& E:\cache\envs\teleop-pin\python.exe vr\run_vr_quickcheck.py --vr-ip 192.168.1.100 --task pickcube --robot g1 --seconds 20
```

窗口里应该能看到机器人跟着你的手/臂动。下面那屏读数：

- `hand%` < 30% → 手出视野 / 头显抖动；
- `wrist res` > 150 mm → 够不着或标定没完成；
- `joint travel` ≈ 0 → 手臂没动，先回第 0 步查数据流。

## 2. 跑一个任务

```powershell
& E:\cache\envs\teleop-pin\python.exe vr\run_vr_task.py --task-number 1 --robot g1 --vr-ip 192.168.1.100
```

产物：

```text
outputs/paper_eval/vr30_20261207_g1/vision_01_pushcube.json
outputs/paper_eval/vr30_20261207_g1/telemetry_01_pushcube_right.jsonl
paper_figures/vr_g1/task_01_pushcube/{process,final,legacy}
```

## 3. 跑满 3 × 30

```powershell
# 先小范围试水（一台机器 1-3 号）
& E:\cache\envs\teleop-pin\python.exe vr\run_vr_all.py --vr-ip 192.168.1.100 --robots g1 --tasks 1-3

# 全量（断点续跑：已完成的格子自动跳过）
& E:\cache\envs\teleop-pin\python.exe vr\run_vr_all.py --vr-ip 192.168.1.100

# 只补某几个失败格
& E:\cache\envs\teleop-pin\python.exe vr\run_vr_all.py --vr-ip 192.168.1.100 --robots g1 --tasks 5,7 --force
```

**时间预算**：一格 ≈ 1.5–3 分钟（成功早停，失败跑满 120 仿真秒），90 格 ≈ **3–4.5 小时**。
建议顺序：`g1`（30 格，最快）→ `h1_2` → `gr1_t2`，中间可以随时 Ctrl+C，下次自动续跑。

**不加窗口更快**：给 `run_vr_task.py` / `run_vr_all.py` 加 `--headless`。

## 4. 没有头显时怎么验证代码

```powershell
# 造一份假的 AVP 录制（右腕前伸 12 cm + 抬 6 cm）
& E:\cache\envs\teleop-pin\python.exe devtools\make_fake_vr_h5.py --output outputs\tmp_probe\fake_vr.h5

# 用录制跑「体检」和「一个任务」，确认整条链路（采集→重定向→IK→判据→报告→图库）
& E:\cache\envs\teleop-pin\python.exe vr\run_vr_quickcheck.py --vr-h5 outputs\tmp_probe\fake_vr.h5 --seconds 3 --no-window
& E:\cache\envs\teleop-pin\python.exe vr\run_vr_task.py --task-number 2 --robot g1 --vr-h5 outputs\tmp_probe\fake_vr.h5 --force --headless
```

## 已知差异（写报告要声明）

- 手臂 IK 不是论文的 PINK，而是「AVP 前臂 + 本项目 IK」；
- 被试 3 人（你 + 两个队友）× 每任务 1 trial，论文是 4 人多次；
- 本项目的场景层会把物体摆进可达带（和相机列同一套），论文用任务作者原始摆放。
