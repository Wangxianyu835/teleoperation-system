# 30 个仿真任务的「测试与评估」怎么做（前四项已打通，30 任务实测进行中）

> **2026-11-23 最新状态**：30 任务实测已经启动，当前按任务持续进行真实摄像头
> trial、抓取调试和失败原因定位，不是“尚未开始评测”。三机器人场景验收已达到
> `90/90`（30 任务 x H1-2 / GR1-T2 / G1），且排除名单为空；这里的 `90/90`
> 表示可评测，不表示任务实际完成率为 90/90。最新现场记录与逐项修复见
> `docs/session-2026-11-19-task-batch.md`。

> 目标：复现 TeleOpBench 论文 §3.1 / §4 的**仿真任务测试与评估**，先做**视觉（MediaPipe）**这条接口。
> 本文是这件事的**唯一入口文档**：口径、批次划分、已测数字、偏差声明、下一步。
> 最后更新：2026-11-23（30 任务实测进行中；场景可评测性 `90/90`，正式成功率仍按
> trial 逐项采集）。

## 1. 论文要的是什么（照着抄口径，不抄数字）

| 项 | 论文（TeleOpBench） | 我们对应物 |
|---|---|---|
| 任务 | 30 个分层任务，每个有**显式完成判据**（Table 1） | `src/teleoperation/simulation/tasks/` 注册的 30 个类，判据在各自 `check_success()` |
| 指标 | 每个 trial 记 **success + completion time** | `evaluation/metrics.py` 的 `MetricsTracker`（成功率 / 平均完成时间） |
| 量化范围 | 从 30 个里挑 **10 个代表任务**（push cube / pick cube / pick place cube / uprear cup / ball trashcan / ball mug / ball bimanual / pot bimanual / pot tomato plate / pen brushpot） | 同一批 10 个先做，其余 20 个按同一流程补 |
| 被试 | **4 名操作者** | 先 1 人跑通，再补人（论文口径才可比） |
| 视觉链路 | SMPLer-X 估上半身 + 缩放标定 -> PINK IK；手用 MediaPipe + Dex-Retargeting；Kalman 平滑 | 我们的 `realtime_teleop`：MediaPipe pose -> 手臂 IK（`arm_ik` + `arm_realtime`）；MediaPipe hand -> 18 维 -> 原装手映射 |
| 观测记录 | (a) 机器人状态向量 (b) 头戴第一视角 + 固定第三视角 (c) 物体位姿 | `simulation/sensors.py` + `data/recorder.py` |

论文结论里跟"视觉接口"直接相关的一条：**视觉在 Task 4（uprear cup）与 Task 7（ball bimanual）上明显差**，
完成时间最长。我们这条链路如果在这两个任务上也是短板，说明复现方向是对的。

## 2. 分四个批次做（每批一个 checkpoint + 一个 commit）

| 批次 | 内容 | 需要人在摄像头前吗 | 状态 |
|---|---|---|---|
| 1 | 30 任务可评测性审计（稳定 / 假成功 / 判据可触发 / 手臂可达） | 否 | **已完成**（本文 §3） |
| 2 | 任务评估入口：单机器人 + 任务物体 + 工作台标定 + 逐帧判成功 + 逐 trial 落 JSON | 否 | **已完成**（本文 §4） |
| 3 | 单任务端到端试点（pushcube，真摄像头），确认画面 / HUD / 判据 / 记录 | **是**（约 30 分钟） | **已完成**；真实摄像头已有成功 trial |
| 4 | 10（再 30）个任务 x N trial，统计成功率与完成时间，出论文 Table 2 样式的表 | **是**（1 人约 35 分钟/10 任务，30 任务分 2 次现场） | **进行中**；前四项已有成功记录，正在推进 Level 1 剩余项 |

### 2.1 已有真实摄像头任务证据（2026-11-23 盘点）

| 任务 | 已有成功 trial | 证据文件 | 当前口径 |
|---|---:|---|---|
| `pushcube` | `7.97 s` | `pushcube_camera_live_v4_labeled.json` | 已有真实摄像头成功，需在当前手部版本复测 |
| `pickcube` | `37.03 s`、`21.38 s`、`33.75 s` | `pickcube_camera_h1_live_v14.json`、`pickcube_camera_grasp_assist_live.json`、`pickcube_camera_stable_20261119.json` | 已打通；其中带抓取辅助的 trial 要单独标注 |
| `pickplacecube` | `17.46 s`、`24.63 s`、`232.05 s` | `pickplacecube_camera_fixedplate_20261119.json`、`pickplacecube_camera_lowtable_live_20261119.json`、`pickplacecube_demo_v2_20261120.json` | 已打通；辅助抓取和演示结果不能直接合并成正式成功率 |
| `uprearcup` | `43.11 s` | `uprearcup_camera_physicalpregrasp_20261119.json` | 已有无抓取辅助成功 trial |
| `balltrashcan` | 尚无成功 | `balltrashcan_demo_20261121.json` | 当前 Level 1 剩余项 |

这些是历史成功证据，不等于当前提交已经完成正式统计。后续以同一提交、同一判据、
关闭鼠标 picking 的 `N` 个 trial 汇总成功率；旧的辅助/演示报告继续保留但单独分类。

## 3. 批次 1：30 任务审计（已完成）

命令与退出码（本机回落解释器，2026-11-09）：

```powershell
cd F:\simulation_platform
$env:PYTHONPATH = "$pwd\src"; $env:PYTHONUTF8 = "1"
E:\python3.11.7\python.exe devtools\audit_tasks.py                     # 退出码 1 = 有任务不可评测
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v        # 退出码 0（7 tests OK）
```

报告：`outputs/tasks_audit/audit.json`（每任务的四项检查、oracle 摆法、漂移明细、三台机器人的可达性）。

### 3.1 五项检查怎么判

| 检查 | 判据 |
|---|---|
| load | `get_task(name)(client).reset()` 不抛异常 |
| stable | 空转 600 步（2.5 s）后：任一物体位移 <= 0.10 m、不掉到台面以下、没有 NaN |
| no_fp | reset 时与空转后 `check_success()` 都必须是 `False` |
| trig | 按 `ORACLE` 表把物体摆成满足判据的姿态后 `check_success()` 必须是 `True`（验证**判据逻辑**，不代表物理能做到） |
| reach | 肩 -> 肘 -> 腕连杆长之和当半径，量每个可搬物体（mass > 0，不含 table）到肩的距离；再网格搜索整体平移，看"抬台 / 前移"能不能救 |

### 3.2 结果：19/30 通过

| 任务 | 层 | 稳定 | 无假成功 | 判据可触发 | 结论 |
|---|:--:|:--:|:--:|:--:|---|
| pushcube | 1 | OK | OK | OK | OK |
| pickcube | 1 | OK | OK | OK | OK |
| pickplacecube | 1 | OK | OK | OK | OK |
| uprearcup | 1 | OK | OK | OK | OK |
| balltrashcan | 1 | OK | OK | OK | OK |
| rotatefaucet | 2 | OK | OK | OK | OK |
| rotatehearth | 2 | OK | OK | OK | OK |
| closemicrowave | 2 | OK | OK | OK | OK |
| openlaptop | 2 | OK | OK | OK | OK |
| ballmug | 2 | OK | OK | OK | OK |
| pourwater | 2 | OK | OK | OK | OK |
| liftmug | 2 | OK | **FAIL** | OK | FALSE_POSITIVE |
| openmicrowave | 2 | FAIL | **FAIL** | OK | FALSE_POSITIVE |
| opendrawer | 2 | FAIL | **FAIL** | OK | FALSE_POSITIVE |
| closedrawer | 2 | FAIL | OK | OK | UNSTABLE |
| breadtoaster | 2 | FAIL | OK | OK | UNSTABLE |
| ballbimanual | 3 | OK | OK | OK | OK |
| potbimanual | 3 | OK | OK | OK | OK |
| pottomato | 3 | OK | OK | OK | OK |
| pottray | 3 | OK | OK | OK | OK |
| stackboxes | 3 | OK | OK | OK | OK |
| panhearth | 3 | OK | OK | OK | OK |
| tidyuptable | 3 | OK | OK | OK | OK |
| pottomatoout | 3 | FAIL | OK | OK | UNSTABLE |
| plateoven | 3 | FAIL | OK | OK | UNSTABLE |
| pottomatoplate | 4 | FAIL | OK | OK | UNSTABLE |
| penbrushpot | 4 | FAIL | OK | OK | UNSTABLE |
| twistbottlecaps | 4 | FAIL | OK | OK | UNSTABLE |
| drawerbook | 4 | FAIL | OK | **FAIL** | NOT_TRIGGERABLE |
| stacktoyblocks | 4 | OK | OK | OK | OK |

### 3.3 四类问题（都是**场景 / 判据**的问题，不是链路的问题）

1. **假成功 3 个**（`liftmug` / `opendrawer` / `openmicrowave`）：reset 时判据已经成立，跑出来只能
   是 100%。例如 `liftmug` 判 `|盖高 - 杯高| > 0.05`，初始就差 0.055；`opendrawer` 判
   `|抽屉 x - 柜体 x| > 0.12`，初始 0.14；`openmicrowave` 初始门就是开的（差 0.15 m）。
   -> 这三个必须在评估层标 `criteria_invalid`（不计入成功率），或由批次 2 的场景覆盖修初始位姿。
2. **判据不可触发 1 个**（`drawerbook`）：它要求抽屉"关上"（`|抽屉 x - 柜体 x| < 0.17`），
   而抽屉被柜体挤飞（见第 3 类），永远不满足。
3. **场景不稳 10 个**：抽屉 / 门 / 盖子 / 笔 / 瓶与相邻物体**初始位姿重叠**，2.5 s 内被物理弹开
   0.10-0.60 m，`closedrawer` / `drawerbook` / `opendrawer` 的抽屉、`plateoven` 的烤箱门甚至掉到台面以下。
   实测漂移：`oven_door` 0.602 m、`drawer` 0.578 m、`lid` 0.218-0.219 m、`pen` 0.212 m、
   `door` 0.221 m、`button` 0.144 m、`bottle` 0.106 m。
4. **可达性 0/57**：工作台面在 z=0.42 m，机器人站着（URDF 底座固定、肩不能平移）：

   | 机器人 | 肩关节 z | 上臂 + 前臂 | 可达半径 | 57 个可搬物体在圈内 | 最近物体距离 | 最优统一平移后 |
   |---|---:|---:|---:|---:|---:|---|
   | h1_2 | 1.434 m | 0.403 + 0.177 | 0.580 m | **0 / 57** | 1.014 m | 55 / 57（dx=-0.66, dz=+1.00）|
   | gr1_t2 | 1.248 m | 0.261 + 0.108 | 0.369 m | **0 / 57** | 0.847 m | 27 / 57（dx=-0.70, dz=+0.86）|
   | g1 | 1.091 m | 0.252 + 0.141 | 0.393 m | **0 / 57** | 0.709 m | 27 / 57（dx=-0.72, dz=+0.72）|

   （可达半径只算连杆原点链长、不含手掌，是**保守下界**；最近物体都是 `penbrushpot/pot_holder`。）

### 3.4 批次 1 给批次 2 的输入（已定，不需再讨论）

1. **工作台必须标定**：台面从 z=0.42 抬到约 z=1.0，物体同时往机器人跟前收。
   在**我们的场景层**统一平移（`TaskScene` 里做，不改 baseline 的 task 代码），
   并按 §3.3 第 4 类那张表按机器人给一组（dx, dz）。
2. **假成功与不可触发的任务单独标**：`liftmug` / `opendrawer` / `openmicrowave` 记
   `criteria_invalid`；`drawerbook` 在抽屉修好之前不计入。
3. **不稳任务**：batch 2 的场景在 `task.reset()` 之后做"退让"（把重叠物体按不重叠的位姿放回去），
   或先空转 600 步再记初始状态；两条路都要在报告里写清楚改了什么。

## 4. 批次 2：场景层 + 任务评估入口（已完成）

工具：`devtools/task_eval.py`（场景层 + trial runner + `--verify`），用例扩到
`tests/test_task_audit.py` 的 17 个（批次 1 的 7 个 + 场景层 10 个）。

```powershell
cd F:\simulation_platform
$env:PYTHONPATH = "$pwd\src"; $env:PYTHONUTF8 = "1"

# ① 验收：30 个任务过场景层，四列检查（稳定 / 无假成功 / 判据可触发 / 在可达圈内）
E:\python3.11.7\python.exe devtools\task_eval.py --verify --robot all      # 退出码 0
# ② 空转：不下发动作，判据不许自己变真
E:\python3.11.7\python.exe devtools\task_eval.py --task pushcube --trials 2 --policy idle
# ③ 假动作：证明动作真的送到关节上（joint_travel_rad = 2.07 rad）
E:\python3.11.7\python.exe devtools\task_eval.py --task pushcube --policy dummy --max-sim-s 3
# ④ 契约H 动作文件回放
E:\python3.11.7\python.exe devtools\task_eval.py --policy replay --actions datasets\actions\x.h5
```

报告：`outputs/task_eval/verify_all.json`（每任务 shift / clamped / compressed / separated /
settle / in_reach 全在里面），trial 报告默认 `outputs/task_eval/<robot>_<policy>_<N>.json`。

### 4.1 根因：30 个任务**全部**把物体中心摆在台面高度

`load_cylinder(name, r, height, ...)` 的 `height` 在 PyBullet 里是**全高**，而所有任务都把
物体的**中心**放在 `z=0.42`（台面顶面）。实测（`outputs/tmp_tasks/probe_sink.log`）：

| 现象 | 数字 |
|---|---|
| 陷进台面的任务 | **30 / 30**（漏出来的只有 `rotatehearth` 的旋钮） |
| 单个物体下陷 | 0.005 m（plate）~ 0.37 m（cabinet） |
| 只做"抬到台面上"就完全不漂的任务 | **18 / 30** |
| 还要再做"物体间退让"的任务 | 12 个（盖子陷在锅里、门陷在本体里、抽屉陷在柜体里、手柄陷在基座里） |
| 抽屉被弹飞 | 1.20 m（box 半宽 0.14 比柜体半宽 0.15 还大，实心体必然互穿） |

这就是批次 1 那 10 个"不稳"的物理来源 —— 不是链路的错，是**摆法**的错。

### 4.2 场景层怎么做（6 步，全部只改运行时位姿，不碰 baseline）

1. `SCENE_OPS`（只有 3 个任务需要）：抽屉换成 0.015 m 厚的**薄面板**（质量 / 摩擦沿用原体），
   `closedrawer` 摆在拉开位置、`drawerbook` / `opendrawer` 摆在关上位置。
2. **平移**（`solve_shift`，纯 numpy）：物体 + 家具一起搬到肩前 `0.66 x 臂长`、抬到离肩
   `0.8 x 臂长` 的球面上（**只抬不降** —— `pickcube` / `potbimanual` 的判据里有绝对 z）；
   桌子单独平移，近边留在机器人本体前 0.24 m，并保证**盖住**所有物体（`pottomatoplate` 的
   盘子离锅 0.2 m，桌子不跟着走就会从桌沿掉下去，实测掉 1.18 m）。
3. **落地支撑**：台面下面补一根从地面到台面的静态 box（`x >= 0.18`，不穿腿），
   抬到 1.2 m 的板子看起来才像桌子。
4. **抬到台面上**：AABB 底面低于台面的（含 static 的地标 / 柜体）逐个抬上来。
5. **退让**（`_separate`）：AABB 互相嵌入的按质量取"轻的那个"——浅嵌入 / 在上面的叠到顶上，
   其余沿最小嵌入轴推开（`lid` 叠到锅顶、`tomato` 摆到锅边、`oven_door` 挪到烤箱外）。
6. **收进可达圈**：按 AABB 连通分组（柜体+抽屉、烤箱+门算一套）平移；还放不下就
   以肩为圆心**等比收缩**（`compressed` 实测 0.9955-0.999，只有几毫米）；最后空转 600 步验稳定性。

**`sink` 模式**（只给 `pickcube` / `potbimanual`）：这两条的判据是绝对 z（`cube z > 0.66`、
`pot z > 0.58`），台面一抬就恒真。改成**桌面保持作者写的 0.42 m、把机器人底座降下去**
（fixed base，实测降 0.61-0.66 m），判据原意不变、物体照样进圈。

### 4.3 结果：72/90 格可评测（3 台机器人 x 30 任务）

| 机器人 | OK | CRITERIA_INVALID | CRITERIA_ABSOLUTE | SCENE_UNSUPPORTED | 最大漂移 | 台面高度 |
|---|---:|---:|---:|---:|---:|---|
| h1_2 | **24** | 3 | 2 | 1 | 0.051 m | 1.22-1.44 m |
| gr1_t2 | **24** | 3 | 2 | 1 | 0.051 m | 1.05-1.27 m |
| g1 | **24** | 3 | 2 | 1 | 0.094 m | 0.85-1.08 m |

* 30 个任务**全部** `stable`（< 0.10 m）+ 判据可触发；10 个**代表任务全部 OK**（批次 3 有任务可做）。
* 漂移剩下的最大 0.094 m（g1 的锅被两个手柄推）也在阈值内，且已写进 report。
* 18 格排除项不是"没测"，是**测出来是坏任务**，见 4.5。
### 4.4 trial runner：一次 trial 记什么

`evaluate_task()` 用 `SimulationEnv(record=False)`；**不用** baseline 的 `env.step()`
超时（它按 `time.time()` 算，空转一个 trial 也要等 300 s），改成自己数物理步（1/240 s），
每步 `task.check_success()`，成功即记 `completion_time_s`。每个 trial 落一条：

```json
{"trial": 0, "policy": "idle", "success": false, "completion_time_s": null,
 "steps": 720, "sim_time_s": 3.0, "joint_travel_rad": 0.0165, "wall_s": 1.05,
 "scene": {"shift": {}, "clamped": {}, "compressed": {}, "separated": [],
           "settle": {"stable": true, "max_drift_m": 0.0}, "in_reach": {},
           "criteria_at_reset": false},
 "final_objects": {"cube": [], "target": []}}
```

`joint_travel_rad` 是"动作到底有没有送到关节上"的证据：idle = 0.0165 rad（只在重力下微沉），
`--policy dummy` = 2.07 rad。

### 4.5 交给任务作者的问题清单（我们不改 baseline，只报）

| 任务 | 性质 | 证据 | 建议 |
|---|---|---|---|
| `liftmug` / `opendrawer` / `openmicrowave` | 判据在 reset 即为真 | 阈值 <= 自身半宽：盖子与杯高差 0.055 > 0.05、抽屉与柜体 x 差 0.14 > 0.12（柜体半宽 0.15）、门与本体差 0.15 > 0.12（本体半宽 0.15） | 阈值改成"相对初始位姿的位移" |
| `breadtoaster` | 判据永不成立 | 按钮初始 `z=0.48`、半高 0.01，正好躺在烤面包机上；判据要 `< 0.47` | 同上 |
| `rotatehearth` | 判据永不成立 | 旋钮躺在台面 `z=0.44`，判据要 `< 0.43` = 按进台面 | 同上 |
| `pottomatoout` | 场景摆不出来 | 判据要番茄"离开锅"，初始必须"在锅里"（`z=0.44 < 锅顶 0.48`），实心 cylinder 装不住球 | 换空心容器，或改成相对位移 |
| 全部 30 个 | **摆法** | `cylinder height` 是全高，物体中心却摆在台面 `z=0.42` -> 30/30 陷进台面 | 初始位姿按 `table_top + 半高` 写 |

`drawer` / `cabinet` 那组还有一条几何硬伤：抽屉的 box 半宽 0.14 比柜体半宽 0.15 大，
实心体必然互穿（我们只能换成薄面板绕开）。

### 4.6 批次 3 第一步：摄像头现场档（`--policy camera`）

`task_eval.py --policy camera` 把**正在用的那条链路**原样接到任务上，一行都没重写：

```text
CameraFrameSource.next_frame()   # MediaPipe 手 21 点 + pose 肩/肘/腕（米制）
  -> RealtimeArmBridge.update()  # 相对重定向，默认 --arm-map posture（方向口径）
  -> PyBulletArmIK.solve()       # 每侧 7 个臂关节角（腕 + 肘两个位置任务）
  -> 按 env.action_joint_names 落位 -> env.task.apply_action()
```

命令行（默认 DIRECT，加 `--render` 开 PyBullet 窗口，加 `--preview` 同时开摄像头预览窗）：

```powershell
E:\python3.11.7\python.exe devtools\task_eval.py --task pushcube --policy camera `
    --side right --render --preview --max-wall-s 60 `
    --json outputs\task_eval\camera_pushcube.json --snapshot-dir outputs\task_eval\snapshots
```

要点（都是代码里写死的原因，改之前先读这一段）：

* **一个摄像头帧 = 12 个物理步**（`--substeps`，默认 12 = 0.05 s 仿真）。MediaPipe 一帧
  30-50 ms，物理步是 0.1 ms 级；每步读一次摄像头会把"你手的 1 秒"压成机器人的 0.02 秒。
  12 步正好和实测 19-21 fps 的相机同节奏。
* **动作不是数组而是 callable**：`run_trial` 支持 `callable(step) -> action`，动作边走边算
  （`CameraPolicy`）。数组策略的老路径行为不变（用例
  `tests/test_task_audit.py::TrialRunnerTests` 用"两者同轨迹"钉住）。
* **手关节不动**：只驱动 `--side` 那一条 7 DoF 臂，18 维手角度保持 reset 值。pushcube 只需要
  手臂推；混进手部链路只会让失败原因难分辨。
* **现场先标定**：起手 1.5 s（30 帧）记中性姿势，控制台打 `cal=right=12/30` -> `cal=ok`，
  这段期间机器人不动。`cal=ok` 之后才开始跟手。
* **两个窗口各管一件事**：摄像头预览窗看骨架/手点有没有检到（左上角 `L=1 R=1`），
  PyBullet 窗口看机器人跟得对不对（方向反了调 `--arm-axis-order/signs`，不用改代码）。
* **证据字段**：trial 里多一段 `camera`：`frames` / `hand_frames{L,R}`（检到手的帧数）/
  `held_frames`（这一帧没跟手，含 `held_reason` 分类）/ `bridge_counts`（valid / posture /
  direction_glitch...）/ `last_target`（最后一帧目标 + gain 与姿态度量）。`--snapshot-dir`
  另外每 trial 落一张离屏 PNG（`task_eval.snapshot()`，`ER_TINY_RENDERER`，DIRECT 也出图）。

2026-11-09 实测（同一台机，摄像头 19.2 fps）：

| 项 | 值 | 说明 |
|---|---|---|
| 管线 | 通 | 238 帧、`joint_travel_rad = 1.16`（`--policy idle` 空跑只有 0.0165）|
| `pushcube` 成功 | 否 | 台面被抬到 1.34 m，方块离肩 0.51 m / 臂展 0.553 m（92%），要"先够到再推 0.54 m"，第一次试跑没做到 |
| 手部检到率 | 0/238 | 试跑时没人站到镜头前，pose 仍给出（多半是幻检）；现场必须先看 `L=1 R=1` 与 `cal=ok` |

结论口径：**链路已通、任务未解**。下一档要解决的是"够得着"（换更近的台面摆放或更简单的
任务），不是链路本身。

## 5. 与论文的偏差（写进任何对外材料，不要含糊）




| 项 | 论文 | 我们 |
|---|---|---|
| 仿真器 | NVIDIA Isaac Sim | PyBullet（约定 6 冻结） |
| 手腕 / 上体估计 | SMPLer-X + 身体参数标定 | MediaPipe pose 关键点 + 我们自己的 7 DoF IK |
| IK | PINK | PyBullet `calculateInverseKinematics`（+ 肘位置任务 / 零空间参考）|
| 任务资产 | 论文场景（含真实物体模型与质量 / 摩擦参数） | 简化的 box / cylinder 代理物体，判据也是代理判据 |
| 场景几何 | 按机器人身高布置 | 台面按机器人抬到 0.85-1.44 m、物体用同一套代理几何（批次 2 已标定）；`pickcube` / `potbimanual` 改用"降机器人"保绝对 z 判据 |
| 被试 | 4 人 | 先 1 人 |

## 6. 相关

- 工具：`devtools/audit_tasks.py`（批次 1 审计）、`devtools/task_eval.py`（批次 2 场景层 + trial runner）
- 用例：`tests/test_task_audit.py`（17 个：审计表 / 场景层 / trial runner）
- 手臂链路与实测数字：[`multi-robot-arm.md`](multi-robot-arm.md)、[`RETARGETING_PIPELINE.md`](RETARGETING_PIPELINE.md)
- 任务代码（只读，队友维护）：`src/teleoperation/simulation/tasks/`、`environment.py`、`evaluation/metrics.py`

## 7. 批次 5：无人脚本档（`--policy scripted`，2026-11-16）

> 批次 3 / 4 都标着「需要人在摄像头前」。本轮**没有人**、也不能等人 —— 所以把「人的动作」换成
> 一串确定性航点，走**同一条 IK + 同一条动作下发**，任务判据仍然由任务自己说。
> 工具：`devtools/task_scripted.py`（策略 + 任务脚本）。`--policy idle` 的旧行为一个字节没变。

### 7.1 先把四个「让够得着不成立」的根因修掉

| # | 现象（实测） | 根因 | 修法 |
|---|---|---|---|
| 1 | `in_reach` 说物体在圈内，IK 残差 **58-81 mm** | `measure_arm` 把「肩 link 原点→肘」+「肘→腕」当半径（h1_2 **0.5527 m**），可那两段在静止位姿并不共线：实测伸直只有 **0.4067 m** | `task_eval.sample_reach()`：按 URDF 限位随机采样 7 个臂关节、用 FK 直接量「腕离肩多远」，h1_2 = **0.4084 m**；中心也改成**肩关节轴**（不再是名字匹配到的肩 link） |
| 2 | 每条航点都差 ~0.12 m，手臂「顶住」不动 | `TaskScene._settle` 空转 600 步**没给电机**：手臂靠重力垂到腿里，手与大腿互穿后**自己卡自己**（`shoulder_pitch` 指令 −1.03 rad，实测停在 **+0.44 rad**；力 200/500/1200 一样，关掉重力也一样） | `_hold_motors()`：settle 前把全身可动关节按当前角锁住（与现场 `arm_scene_driver` 的 hold motors 同做法） |
| 3 | 第一次试跑就把方块**扫飞 0.5 m** | `PyBulletArmIK.solve()` 为跑第二遍会 `resetJointState`（机械臂**瞬移穿过**桌面上的物体） | 策略里每次求解前后**存/还原整机角度**，只把解写进动作向量，交给位置电机平滑走过去 |
| 4 | `lift`/`over` 都能到，`down` 永远差 0.09-0.19 m | 桌面顶面比肩关节**还高 5 cm**，桌子 + 落地支撑在 x≥0.18 是一堵墙 —— 垂着的手往前摆，在 z≈0.9 就怼上墙 | 航点固定四段：**收肘到胸前（x<0.18）→ 抬到桌面上方 → 平移到物体正上方 → 下探**；航点还夹进「肩关节 0.36 m」球内 |

另有一条纯口径问题：单侧 `ik_mode="pose"` 对同一目标残差 **80.8 mm**，`"position"` 只有 **1.1 mm**
（`outputs/tmp_probe/ik_variants.txt`）。脚本档不需要腕朝向（抓取靠约束），所以用 `position` + `lock_others`。

### 7.2 场景层新增两步（只在 `--policy scripted` 下生效）

1. **`_layout_for_arm()`**：按这台臂的真实几何重摆整幕 —— 物体质心放到「肩前 0.26 m、横向 ≤0.12 m」；
   相对布置**等比压缩**进 0.12 m（pushcube 的方块离目标 0.54 m，0.41 m 的手臂一次搬运走不完）；
   桌面顶面放到**比肩低 0.22 m**；桌子近沿留在 x≥0.24 m；落地支撑按新桌面高度**重建**（旧支撑会变成胸口的墙）。
2. **`_pull_into_ik_workspace()`**：用**真 IK 残差**（≤15 mm）复核每个物体，并把物体局部（≤0.30 m）
   挪到「残差合格且离肩 ≤0.80×reach」的最近点。半径模型只能保证「勉强够到」，从上方接近需要余量。

### 7.3 抓取与搬运（诚实声明）

* **抓取用约束辅助**：手（掌 + 五指任一 link）进到物体 **10 cm** 以内时，用
  `p.createConstraint(JOINT_FIXED)` 把物体刚性挂在手部 base link 上，松手时删掉。够不着就**不挂**，
  并记 `grasp MISSED (hand gap=…)` —— 隔空抓物会让成功率变成假的，所以留这道闸。
  纯接触抓 3-6 cm 的代理方块在 PyBullet 里成功率极低；本仓库没有触觉 / 摩擦标定。
* **搬运对物体闭环**：物体与手是刚性约束，腕一转「物体−腕点」的世界系偏移就变，所以每段都用
  **物体实测位置**修腕点目标（静态偏移补偿实测差 **12 cm**）。
* **判据在 reset 即为真 -> 不计成功**：场景摆完后 `task.check_success()` 若已经为真，这条 trial 记成
  失败并注明 `criteria_at_reset`（`balltrashcan` / `ballbimanual` 就栽在这里，如实报）。

### 7.4 怎么跑

```powershell
cd F:\simulation_platform
$env:PYTHONPATH = "$pwd\src"; $env:PYTHONUTF8 = "1"

# 单个任务（带每段到位日志）
E:\python3.11.7\python.exe devtools\task_eval.py --task pushcube --policy scripted --scripted-trace

# 对照：关掉抓取约束（纯接触）—— 证明成功不是「隔空抓」来的
E:\python3.11.7\python.exe devtools\task_eval.py --task pushcube --policy scripted --no-grasp-assist

# 30 个任务全跑（无人，DIRECT，不开窗口）
E:\python3.11.7\python.exe devtools\task_eval.py --policy scripted --max-sim-s 30 --task <30 个名字> ^
    --json outputs\task_eval\scripted_all_h1_2.json
```

### 7.5 结果（2026-11-16 实测，h1_2，每任务 1 trial）

报告：`outputs/task_eval/scripted_all_h1_2.json`（每次 trial 的 `scripted_report.log` 里逐段写着
`wrist_err` 与 `grasp` 的实测间隙）。

| 任务 | 结果 | 完成时间 | 备注 |
|---|---|--:|---|
| pushcube | ✅ | 4.71 s | 抓→搬到 target 上方→松手，判据在搬运途中成立 |
| pickcube | ✅ | 2.78 s | 举高 0.30 m（判据是绝对 z） |
| pickplacecube | ✅ | 2.89 s | 放到盘子上方 |
| ballmug | ✅ | 3.07 s | 球放进杯子 |
| pourwater | ✅ | 3.96 s | 提起 + 前臂滚 80°（判据 roll > 60° 且 z > 0.5） |
| potbimanual | ✅ | 3.77 s | 举起锅 0.30 m |
| pottomato | ✅ | 2.87 s | 番茄放进锅 |
| panhearth | ✅ | 4.18 s | 锅放到灶上 |
| twistbottlecaps | ✅ | 3.55 s | 瓶盖放到瓶口 |
| uprearcup | ❌ | — | 抓到了、也举起了，但「拧正」那一步用的是 `elbow_roll`，杯子没转正 |
| balltrashcan | ❌ | — | 抓放路径撞到垃圾桶本体（2 cm 球滚走 2.3 m） |
| rotatefaucet | ❌ | — | 手柄抓到了，`elbow_roll` 转 100° 后手柄朝向判据未达成 |
| rotatehearth / breadtoaster | ❌ | — | 判据含**绝对 z**（`knob z < 0.43` / `button z < 0.47`），摆法一改就永远不成立（批次 1 已列 `CRITERIA_ABSOLUTE_Z`） |
| openmicrowave / opendrawer / liftmug | ❌ | — | reset 时判据即为真（批次 1 的 `CRITERIA_INVALID`）；本轮**如实记成失败**（`criteria_at_reset`），不刷成功率 |
| ballbimanual / pottomatoout / plateoven | ❌ | — | 场景摆完判据即为真（`z > 0.6` / 番茄已在锅外 / `door_closed` 本来就满足）-> 同样不计成功 |
| closemicrowave / closedrawer / openlaptop / drawerbook | ❌ | — | 需要「推/拉门、拉抽屉、翻屏幕」这类**保持接触的持续推压**，脚本档只有「抓起来搬」，没有推压控制 |
| pottray / stackboxes / tidyuptable / pottomatoplate / penbrushpot / stacktoyblocks | ❌ | — | 抓取/搬运途中撞到旁边的物体（这些任务的目标物彼此贴着），或落点差几厘米没进 `_is_above` 阈值 |

**结论口径（不许含糊）**：批次 5 做到的是「**在无人条件下，9/30 的任务能被脚本真正做完**，并且
失败原因逐条可查」。剩下的 21 条不是链路问题，分三类：①判据本身失效（7 条，批次 1 已标）；
②需要接触式推压（4 条）；③抓取路径碰撞/落点精度（10 条）。这三类分别对应下一批的三件事：
改判据为「相对初始位姿」、加「推压原语」、给抓取加局部避障与落点二次校正。

---

## 8. 摄像头任务档接上真实原装手（2026-11-18）

原来的 `--policy camera` 只驱动手臂，手部关节保持 reset 值；调用 `pickcube` 等抓取任务时，
摄像头手部链路根本没有进入 `env.action_joint_indices`。现在 `CameraPolicy` 在同一帧里做：

    MediaPipe 三帧手部窗口
      -> Geometric / checkpoint 手部重定向（18D L21）
      -> NativeHandAdapter（17D 语义自由度 -> 该机器人原装手）
      -> action[hand_joint_name]（按关节名，不按位置猜）

同时保留原来的 pose 手臂 -> RealtimeArmBridge -> PyBulletArmIK。手和臂分别写同一份完整动作向量，
然后 `TaskScene` / `Environment` 用任务自己的成功判据检查。

### 8.1 命令

```powershell
cd F:\simulation_platform
$env:PYTHONPATH = "$pwd\src"; $env:PYTHONUTF8 = "1"

# 先做捏取验收：右手拿起 6 cm 方块
E:\python3.11.7\python.exe devtools\task_eval.py `
    --task pickcube --robot h1_2 --policy camera --side right `
    --preview --render --max-wall-s 60 `
    --json D:\teleop_reports\pickcube_camera_h1.json

# A/B：完全恢复“只驱动手臂”的旧行为
E:\python3.11.7\python.exe devtools\task_eval.py `
    --task pickcube --robot h1_2 --policy camera --side right `
    --camera-hand off --preview --render --max-wall-s 60
```

默认参数：

- `--camera-hand on`
- `--hand-backend dex`（实验默认走新的原生手向量优化；显式传
  `geometric` / `checkpoint` / `auto` 可复现旧方法 A/B）
- `--hand-limit-mode clamp`（忠实语义；`rescale` 只作视觉辅助）
- 手部和手臂共用前 30 帧站立标定；手臂要求中性姿势，手部要求**该侧手掌张开**

手部报告新增：

- `camera.hand_valid_frames` / `hand_invalid_frames`
- `camera.last_hand.mapped_joints`（这帧实际写进原生手的关节）
- `camera.hand_clipped_joints`（原生行程截断次数）
- `camera.hand_calibration_status`

摄像头档与脚本档现在共用 `_layout_for_arm()` + `_pull_into_ik_workspace()`：
`pickcube` 的旧摆法实测让手掌/掌根接触桌面（腕点残差约 **95 mm**、接触法向力最高
3914 N），新的真实 IK 工作区摆法把桌面放在肩下 0.22 m、物体放到真 IK 可达点后，残差约
**11 mm**，抓取前接触力为 0。任务报告新增 `robot_object_contacts`，下一条 trial 可以直接
核对手臂是否仍撞桌。

### 8.2 验收顺序

相机任务档**不使用** `task_scripted.py` 的 `grasp_assist`；物体只能靠真实接触抬起。因此先做：

1. `pickcube`：确认拇指 + 食指/中指捏取能抬起 6 cm 方块；
2. `balltrashcan`：确认 3 cm 球形物体的稳定性；
3. `uprearcup`：确认侧放杯子的包络抓取与转正；
4. `pourwater`：确认水壶 + 腕部滚转；
5. `potbimanual`：最后验证双手大物体。

如果第 1、2 项成功而第 3 项失败，问题优先归到包络抓取而不是基础手部映射；如果第 1 项就失败，
先看 `unmapped_joints`、`hand_clipped_joints` 和该机器人原生手映射，而不是先改 30 个任务。

验收（2026-11-18）：`pytest tests -q` -> **517 passed, 3 skipped, 464 subtests passed**；
摄像头短冒烟报告 `camera_hand_smoke.json` 退出码 0，H1-2 的 12 个原生手关节、geometric
后端与任务动作向量均已加载。短冒烟时画面无人，所以 `hand_valid_frames=0` 是输入侧事实，
不是接线失败。

2026-11-18 现场复测（`pickcube_camera_h1_live_v4.json`）：摄像头 992 帧里右臂有效
822 帧、右手最终有效并写入 12 个原装关节，`joint_travel_rad=1.5274`，末端
`robot_object_contacts={}`（没有机器人 link 与桌/方块接触）。方块从
`(0.303, 0, 0.520)` 被轻微推到 `(0.346, -0.022, 0.520)`，但没有抬起，因此失败点已从
“卡桌/手臂不动”转到抓取接触与闭合时机。下一轮只调局部抓取，不再改任务布局。

另外，现场如果把右手继续往下压，摄像头目标仍可能指定到桌面实体内部，造成“手又钻到
桌下并卡住”。摄像头档新增桌面目标护栏：目标位于桌面 x/y 投影内时，腕点至少保持在
桌面上方 `--camera-table-clearance-mm`（默认 60 mm）；桌前沿以外仍允许向下。报告记录
`camera.table_guard_count` 与 `camera.last_table_guard`，可直接区分“输入想穿桌”和
“机械臂自己穿桌”。

### 8.3 摄像头任务“手在动、机械臂完全不动”（2026-11-18）

根因不是摄像头，也不是 hold 电机：`CameraPolicy` 创建 `PyBulletArmIK` 时没有覆盖
`ik_mode`，因此 H1-2 沿用了 profile 的 `pose` 模式。摄像头任务只提供位置目标；第二遍
姿态 IK 会把位置解重新拽回近似加载姿态，结果恰好是：

- 手指走另一条直接关节链，能抽搐/开合；
- 七个臂关节看起来完全不动。

修法：

- 摄像头任务默认显式 `--camera-ik-mode position`；
- 手臂和手指分离施力：`--camera-arm-force 1000`、`--camera-hand-force 300`；
- 每 20 帧打印目标腕点、实际腕点与滞后毫米数；
- trial 报告记录 `last_arm_target_world` / `last_arm_world` / `last_arm_error_mm`。

v11 实测中，连续两帧从目标 `[0.061,-0.063,0.346]`、实际
`[0.063,-0.061,0.343]`（4.2 mm 滞后）到快速横移后的 199.6 mm 暂态，随后收敛到
31.8 mm；机械臂已实际跟随。该次后段长时间无人，最终没有完成抓取，因此不能把这次
`success=false` 当作握力失败。

进一步现场复测暴露了大块代理桌的碰撞问题：桌面虽然被腕点护栏挡住，但上臂/前臂仍会与整块
桌体碰撞，侧抬只能到一半；手指靠近桌面时又被接触力反复弹开。摄像头任务现在额外关闭
**机器人—桌子**碰撞（`disable_robot_table_collision()`），保留机器人—方块、机器人与地面的
碰撞以及桌面的承物作用。报告场景段写
`scene.robot_table_collision_links_disabled`。

最终摄像头档默认值：

- layout：肩前 `0.36 m`，桌面高度 `shoulder_z - 0.18 m`；
- `--camera-ik-mode position`；
- `--camera-arm-force 3000` / `--camera-hand-force 300`；
- `--camera-target-speed-mm-s 300`；
- `--camera-table-clearance-mm 60`；
- `--hand-smoothing 0.25`；
- `CameraPolicy` 桥开启实时档同款 `jitter_filter=True`，并对 3D 手腕目标做动态限速。

v15 现场报告：右臂有效 851/950 帧、右手最终有效并写入 12 个原装关节，
`table_guard_count=298`、`target_slew_limited_frames=638`，最终
`robot_object_contacts={}`。此时机械臂/手的抖动与卡桌已分离；方块仍在桌面上，
下一阶段只处理“抓取接触深度与闭合时机”。

### 8.4 pushcube 方块尺寸校正（2026-11-28）

`pushcube` 原任务使用半边长 `3 cm` 的方块，实际宽度 `6 cm`、对角约
`8.5 cm`，超过 H1-2 原生拇指/食指捏取包络；同批次的 `pickcube` 和
`pickplacecube` 已经使用 `4 cm` 方块。场景层现对 `pushcube` 增加：

```text
resize cube (0.02, 0.02, 0.02)
```

因此实际方块为 `4 cm x 4 cm x 4 cm`，但任务判据、质量、摩擦和摆放逻辑
不变。修改位于 `devtools/task_eval.py::SCENE_OPS`，没有修改队友任务源码。
回归：`tests.test_task_audit.SceneRegistryTests` 5/5 通过。

方块任务现在单独使用拇指-食指两指捏取，而不是球形多指包络：

- 只允许 `thumb/index` 的 distal/intermediate 指腹接触 cube；
- 掌根、proximal 指节、ring、pinky 与 cube 的碰撞关闭；
- 必须同时出现拇指、食指两组真实接触；
- 焊接锚点取实际指腹接触点；
- 焊接后保持这三指的当前关节目标；
- 松手时与球相同：立即删除 weld，延迟恢复碰撞并清除释放冲量。

适用任务：`pushcube`、`pickcube`、`pickplacecube`。

通用两指 `contact grip stop` 会让方块在第三根手指接触前冻结。方块任务在
weld 前现改为跳过该 stop，继续实时闭合前三指；只有三组真实接触才进入
cube weld。cube 遥测新增 `grasp_object` 和对应 `contacts`。

摄像头 `pushcube` 的 target 现在在场景层单独校正：目标中心离台面近沿
至少 `14 cm`，横向 y 收到机器人中线附近 `y=0.03 m`。当前测试场景得到
`target=[0.423, 0.03, ...]`，相对物理桌面 AABB 近沿余量 `0.340 m`。
该校正只用于摄像头 `pushcube`，不改任务本体判据。

### 8.5 30 任务统一摄像头入口（2026-11-28）

30 个任务现在由同一份清单和中央运行器驱动：

```text
devtools/camera30_manifest.json
devtools/run_camera_task.ps1
devtools/task_entries/run_01_pushcube.cmd ... run_30_breadtoaster.cmd
```

清单固定任务编号、机械臂侧别和抓取策略；中央运行器统一处理摄像头、
Pinocchio/Python 环境、鼠标 picking、trial JSON、逐帧遥测、快照和完成标记。

抓取策略由任务名自动切换：

- `ball*`：拇指 + 食指 + 中指；
- `pushcube/pickcube/pickplacecube`：拇指 + 食指；
- 其他对象：通用真实接触辅助。

任务必须按编号顺序运行；前一项没有生成完整报告时，后一项入口拒绝启动。
三项静态验收为任务数 `30`、入口数 `30`、乱序启动被拒绝。

### 8.6 任务手腕标定模式与 quickcheck 对齐（2026-11-28）

任务入口启动时手腕角度不跟随操作者，原因不是手腕轴或 IK 配置变化，而是
`CameraPolicy` 曾硬编码 `calibrate_mode="hold"`。在该模式下，30 帧中性姿势
标定完成前机器人保持加载姿势；已验证手感的 `run_arm_quickcheck.py` 使用
`track`，从第一个有效手臂帧开始跟随。

任务摄像头策略现在默认：

```text
--camera-arm-calibrate-mode track
```

需要复现旧行为时可显式改为 `hold`。30 任务入口固定传入 `track`，报告中的
`camera.calibrate_mode` 可直接核对。此次不修改 `hand_base`、
`hand_roll_deg=180`、腕部姿态 scope、抖动滤波、Dex 手部映射或 IK。

### 8.7 启动门接受手腕旋转（2026-11-28）

进一步现场确认：手掌水平时机器人掌面竖直，原因还包括启动门只接受腕位置
平移。标定完成后的 `12` 帧保持结束后，如果操作者只转手腕、不移动位置，
原逻辑不会打开启动门，机械臂继续锁在加载姿态。

现在启动门接受两种连续 `3` 帧的意图证据：

- 腕位置相对标定起点移动至少 `50 mm`；
- 掌面相对机器人实际掌面或标定起点转动至少 `15°`。

对应参数：

```text
--camera-startup-motion-mm 50
--camera-startup-orientation-deg 15
--camera-startup-confirm-frames 3
```

第二项只看 `hand_base` 三轴掌面帧；掌面帧不可用时不会凭位置噪声解锁。
启动门关闭期间仍在 `arm_info` 记录旋转误差、阈值及帧可用性。

现场 Task 04 复测遥测
`outputs/paper_eval/camera30_20261128/telemetry_04_uprearcup_right.jsonl`
记录了仅旋转手腕的情况：

```text
腕位置移动 = 26.82 mm（低于 50 mm 平移门）
掌面旋转误差 = 82.08°（连续确认第 2 帧）
下一摄像头帧启动门打开
随后 hand_frame_error_deg = 0.44-4.79°
```

该次窗口在 trial 完成前关闭，没有正式报告，不能计 Task 04 成功；但它直接
验证了启动门现在可由手腕旋转打开，且掌面目标确实进入了 IK。

### 8.8 掌面轴的四段取证（2026-11-28）

quickcheck 与任务入口共用 `RealtimeArmBridge`，但控制调用并不完全相同：

- quickcheck 的 `ArmSceneDriver.solve_each()` 调用一次 `adapter.solve()`；
- `CameraPolicy` 在 `adapter.solve()` 后还调用 `refine_orientation()`。

在还没有四段轴证据前，不能判断差异来自输入掌面基、`AxisMap`、绝对
`hand_base` 目标还是第二次 IK。任务遥测现在记录：

```text
hand_world_fingers / hand_world_thumb / hand_world_normal
hand_target_fingers / hand_target_thumb / hand_target_normal
hand_solved_fingers / hand_solved_thumb / hand_solved_normal
hand_base_orientation（实际机器人手基座姿态）
```

操作者把手掌水平放置时：

- `hand_world_normal` 应接近 MediaPipe 世界坐标的竖直轴；
- `hand_target_normal` 应经过 `AxisMap` 后接近机器人基座 z；
- `hand_solved_normal` 应是 IK 期望兑现的掌面法向；
- 实际 `hand_base_orientation` 应与此一致。

若前两者正确而 `hand_solved_normal` 错，问题在任务侧多出的
`refine_orientation()`；若 `hand_target_normal` 已经错，问题在掌面基或轴映射，
不应继续调 IK。

现场手掌水平时第 403 帧的四段数据已经排除了后两种可能：

```text
world normal  = [-0.09556, 0.87663, -0.47158]
target normal = [-0.49167, 0.04722, 0.86950]
solved normal = [-0.49266, 0.04931, 0.86882]
worst-axis error = 0.14 deg
```

机器人基座 z 是竖直轴；目标与求解后的掌面法向 z 分量都约为 `0.87`，
表示掌心平面基本水平。重定向和 IK 在这一帧是正确的。该次 trial 仍因窗口
提前关闭而不计成功。

### 8.9 场景结算导致手掌安装矩阵漂移（2026-11-28）

Task 01/02/03 成功后，Task 04 在“控制代码相同”的情况下仍出现掌面轴向
不同。复现时分别让 H1-2 执行 `pushcube` 与 `uprearcup` 的完整场景准备，
两者机器人基座姿态都是单位四元数，但
`PyBulletArmIK.hand_frame_local["right"]` 不同。

根因：`hand_frame_local` 原先在构造 IK 时由当前手指连杆位置计算。
`TaskScene.prepare()` 会先跑 600 个 settle 物理步；不同场景在创建 IK 前
留下的手指弯曲不同，因此手掌三轴被场景姿态污染。

当前构造逻辑先读取该手模型的 `q_reference` 标准张手姿态，仅在测量期间
设置手指关节，测完立即恢复原位置和速度。这样：

- 同一机器人在所有任务中共享同一个手掌安装矩阵；
- 场景 settle 只影响物体和手臂位置，不再改变腕部朝向口径；
- 运行中的 Dex 手指目标和接触控制完全不变。

复验 `pushcube` / `uprearcup` 两个完整场景准备后的安装矩阵，
最大元素差为 `2.7049e-07`。新增回归
`test_palm_mount_is_independent_of_the_task_specific_finger_pose`；
完整 `tests.test_arm_ik_multi_robot` 62/62、`tests.test_task_audit`
105/105 通过。

Task 04 随后完成了一次不中断的摄像头 trial，报告与遥测为：

```text
vision_04_uprearcup.json
telemetry_04_uprearcup_right.jsonl
```

关键读数：

```text
camera frames = 752
valid hand frames = 390
target palm normal z median = 0.914
solved palm normal z median = 0.905
hand_frame_error_deg median = 0.47
```

掌面映射已稳定，但任务在 `37.6 s` 后失败：杯子只从
`[0.192, -0.231, 0.930]` 移动到
`[0.353, -0.258, 0.930] m`，没有完成任务判据。`.done` 标记如实记录
`status=failed`。

### 8.10 Task 04 恢复到共享摄像头工作高度

Task 04 的手臂控制质量明显低于前三项。正式报告对比：

```text
任务              腕任务误差 p90   前臂方向误差 p90   肩部行程
pushcube          22.28 mm          9.11 deg           71.54 deg
pickcube          23.28 mm          5.78 deg           82.19 deg
pickplacecube     21.20 mm          4.54 deg           88.31 deg
uprearcup         72.22 mm         20.50 deg          222.12 deg
```

旧 Task 04 专用工作区把机器人下降 `3 cm`，桌面设为 `0.89 m`，杯子
预抓取约在 `0.93 m`。操作者需要把手腕压低约 `20 cm`，机械臂进入明显
更大的肩部行程。任务正式判据只要求杯子最终竖直且 `z > 0.42`，因此没有
必要使用矮工作区。

现在 Task 04 与前三项共享机器人高度和桌面高度：

```text
robot_drop_m = 0.0
table_top_m = 1.114
layout_forward_m = 0.38
```

仅桌面沿 x 向机器人方向延长到 `0.08 m`，保证侧放杯体有支撑。完整
`tests.test_task_audit` 105/105 通过；现场控制质量需由下一次 trial
报告验证。

共享桌高后还发现 `_place_uprearcup_camera_grasp()` 会按 settle 后的
当前手位置再次移动杯子。一次启动中杯子被移到
`[-0.203, -0.238, 1.154]`，位于机器人躯干后方，trial 已主动停止。

Task 04 现在不再执行这个专用预抓取步骤。杯子由通用、可复现的 IK
工作区布局放到桌面；防滚形状和正式判据保留。场景测试新增两条约束：

- 杯体近端必须获得桌面支撑；
- 杯子必须位于机器人前方的可达区。

当前相关场景测试与完整任务审计均为 105/105 通过。

再次启动后，Task 04 初始杯子为
`[0.337, -0.003, 1.154] m`，位于机器人前方桌面。该次运行 675 帧内没有
检测到操作者手部，标定未开始并主动停止，不计试次结果；控制质量现场验收
仍待下一次完整入镜。

### 8.11 跨胸目标的位置优先 fallback

Task 04 正式 trial 中，操作者要求前臂横到胸前，但实际前臂仍向右外侧折回。
第 367 帧：

```text
requested forearm = [0.368, 0.923, 0.114]
achieved forearm  = [0.855, -0.517, 0.049]
direction error   = 99.05 deg
wrist IK residual = 306.01 mm
```

目标腕点在世界系为 `[0.244, -0.026, 1.157] m`，位于胸前可达空间。
原因是姿态和位置同时进入 PyBullet IK 时，掌面朝向目标会使前臂落在错误
支路。同一帧离线 A/B：

```text
姿态+位置一起解：17.2 mm
位置先解、姿态后精修：2.8 mm，掌面误差仍为 0 deg
```

`CameraPolicy` 现在只在 hand-base 姿态存在且首轮 IK 残差超过 `25 mm` 时
自动重试位置优先路径。报告记录 fallback 次数；残差低于阈值的正常帧保持
原解算路径。

完整任务审计现为 106/106 通过。

现场 Task 04 trial 中 fallback 触发 `77` 帧，前后对比：

```text
腕任务误差 p90       205.23 -> 27.56 mm
腕任务误差 max       316.08 -> 114.70 mm
上臂方向误差 p90      27.52 -> 4.92 deg
前臂方向误差 p90      72.13 -> 7.77 deg
```

跨胸横摆已恢复到前三项的控制量级。该 trial 仍失败：杯子从
`[0.337, -0.003, 1.154]` 移动到
`[0.492, -0.111, 1.166] m`，未完成扶正判据；后续问题属于抓杯和扶正，
不是手臂 IK。

进一步检查发现，位置优先 fallback 在该 trial 内切换了 `33` 次。Task 04
虽然已恢复跨胸可达性，但求解分支频繁切换会引入新的不顺滑。现在：

- 首次触发后锁存 `12` 个摄像头帧；
- 锁存期内不因首轮残差短暂变低而切回；
- 输入无效时立即清除；
- 报告同时记录 fallback 帧数与触发次数。

相关回归和完整任务审计现为 107/107 通过。

### 8.12 摄像头任务统一位置优先解算

上一版的阈值 fallback 仍然意味着 Task 04 会比前三项更常走另一套求解顺序。
为消除任务相关差异，所有 `hand_base` 摄像头任务现在统一使用：

```text
腕+肘位置 IK -> 固定肩肘 -> 掌面姿态精修
```

不再按残差阈值选择分支，因此同一输入不会因任务名或残差波动切换 IK 顺序。
相对腕姿态模式保持旧路径。完整任务审计现为 106/106 通过；现场效果仍需
下一次 trial 验证。

### 8.13 圆柱体真实接触焊接

`uprearcup` 不再使用通用两指 `contact grip stop`。该逻辑会在首次接触后
冻结手指，接触丢失后又恢复实时目标，形成闭合/回退抖动，也无法固定完整
包络。

杯子现在要求拇指 + 至少两根其他手指的真实接触，然后选择实际接触点建立
proxy 固定约束：

- 优先手掌内表面接触点；
- 其次拇指/手指指腹接触点；
- 焊接后锁定全部手部关节目标；
- 焊接期间关闭手—杯碰撞；
- 明确松手后删除约束、清除携带速度并延迟恢复碰撞。

这允许操作者在包络稳定后只转动手腕来扶正圆柱体。相关任务审计现为
107/107 通过；实际锚点与转腕效果需现场遥测确认。

首次现场焊接成功记录：

```text
grasp attached: cup -> R_thumb_distal
hand gap = 64 mm
```

锚点为实际拇指指腹接触点。但杯子遮挡导致下一帧 Dex 误报张手，旧的
1 步松手确认立即拆焊。现在杯子要求连续 12 个物理步明确张手才释放，
短暂遮挡不会解除焊接。

杯子遥测现在记录自身的 `grasp_object` 位置、四元数、速度和逐帧
`task_success`，用于验证转腕后的实际姿态与正式判据。

进一步修复了三个物理差异：

- H1-2 指节质量在全部摄像头任务中统一为 `30 g`，不再只有 ball 任务
  使用轻量指节；
- 杯子碰撞壳比可见圆柱半径外扩 `3 mm`，减少高速闭合时的视觉穿透；
- 侧放圆柱长轴改为机器人基座 Y，使右手接近方向横跨圆柱，腕部转动可以
  将轴扫向竖直方向。
- 杯子焊接只有连续 4 个摄像头帧判为张手、且累计 120 个物理步后才解除，
  避免遮挡误判造成瞬时拆焊。

完整任务审计现为 107/107 通过，现场仍需验证手指表面接触和转腕扶正。

最新现场 trial 中杯子焊接稳定保持 61 个摄像头帧，锚点为
`R_thumb_intermediate`，直到连续 22 帧张手才释放。圆柱长轴从约
`[0.067, 0.642, -0.763]` 转到 `[-0.083, 0.959, 0.271]`，已向竖直方向
转动，但尚未达到 `[0, 0, 1]` 的正式判据。该次控制读数：

```text
wrist task error p90 = 41.31 mm
upper direction error p90 = 6.41 deg
forearm direction error p90 = 9.08 deg
```

这证明焊接保持和遮挡去抖已工作，剩余问题是需要更大的腕部俯仰/侧偏
转动才能把圆柱轴抬到竖直。

### 8.14 Task 05 正式成功与过程截图

`balltrashcan` 已按正式报告确认成功：

```text
completion = 44.271 s
camera frames = 886
right-hand valid frames = 469
grasp attaches = 2
grasp releases = 2
success criterion = frames 877-886
ball at success onset (frame 877) = [0.468978, 0.203761, 1.257506] m
ball at trial end (frame 886) = [0.484678, 0.202137, 1.162390] m
```

报告、完成标记和最终截图：

```text
vision_05_balltrashcan.json
_state/task_05_balltrashcan.done
snapshots/balltrashcan_h1_2_t0.png
```

摄像头策略现在自动保存：

- `grasp`：稳定抓取/焊接建立时；
- `release`：明确松手并删除约束时；
- trial 结束快照：最终状态。

事件截图路径写入 `camera.event_snapshots`，避免只有最终图、无法证明抓取
过程。Task 05 这次运行发生在事件截图功能加入前，因此当前只有最终快照。
截图功能和接触锚点回归测试为 `4/4` 通过，完整任务审计为 `108/108`
通过。

论文用图现在独立归档到 `F:\simulation_platform\paper_figures`。每个任务
使用 `task_NN_<task>/process/{start,grasp,release}` 与 `final` 分类；
不具有当前正式完成标记的历史截图单独放入 `legacy`。任务开始、抓取、
释放和最终截图由摄像头入口自动生成，根目录 `figure_index.csv` 提供论文
取材索引。截图默认聚焦任务物体而非桌面，避免机器人和操作对象在画面中
过小。完整任务审计 `112/112` 通过。

Task 06 的启动前归档路径键已修复；前两次现场启动均因在标定或场景准备
阶段关闭窗口而没有形成有效 trial，不计入 `ballmug` 成败。

`ballmug` 的绿色杯子原先实际是实心圆柱。现已改为开口空腔杯，并将成功
判据从“球在圆柱中心上方”改为“球体完整进入杯内且低于杯口”。杯子几何
与判据单测 `2/2` 通过。现场窗口确认开口杯显示正确；最近一次 trial 的
900 帧均未检测到人体/手（`R=0`、标定 `0/30`），属于无操作试次，不能
用于评价抓取，仍需在操作员入镜后重测。杯子初始高度已修正为杯底贴桌面
的 `z=0.47 m`；完整任务审计 `114/114` 通过。

首次有效 `ballmug` 现场 trial 中，球心对准到 `9.15 mm`，但仅小拇指接触，
没有形成抓取约束。Task 06 现已使用独立的掌心抓取布景：球放到计算出的三指
抓取中心并增加 `3 mm` 碰撞壳，杯子固定在独立位置。Task 05 布景未改；
完整审计 `115/115` 通过，现场仍待复测。

复测最近对准为 `12.01 mm`，末段短暂出现拇指和中指接触，但被 45 s
硬限制截断。摄像头入口现已恢复默认 60 s 仿真窗口（实际等待上限 180 s）；
正式成功判据和物理未改。

用户现场已成功抓住并释放球，但球卡在杯口。复现后确认不是判据问题：共用
空腔几何的杯壁方块朝向少转 `90 deg`，把开口从设计内径 `88 mm` 缩到约
`55 mm`，小于球碰撞直径 `56 mm`。修正杯壁切向朝向后，自由落球可真实
落到杯底，正式判据成立；完整审计 `115/115` 通过，仍需摄像头复测。

### 8.15 Task 06 ballmug 正式成功

修正杯壁朝向后，Task 06 在摄像头现场正式成功：

```text
completion = 26.542 s
steps = 6370
camera frames = 531
right-hand valid frames = 362
grasp attaches = 1
grasp releases = 1
success criterion = frames 522-531
final ball = [0.4223, 0.1607, 1.1483] m
final mug  = [0.4154, 0.1538, 1.1643] m
```

球心比杯心低 `16.0 mm`，水平偏差约 `9.7 mm`，满足杯内任务判据。正式
报告中的事件截图是 `f0408`（抓取）和 `f0520`（释放）；中断试次的
`f0518/f0618` 图片已移入 `legacy`。

### 8.16 Task 07 ballbimanual 正式成功

双手摄像头任务已按正式报告成功：

```text
completion = 26.150 s
steps = 6276
camera frames = 523
success criterion = frames 514-523
success hold = 120 physics steps
final ball = [0.4656, -0.0789, 1.4685] m
```

最终球在身体中线 `|y| = 0.0789 m`，高于桌面超过 `0.15 m`。左、右手
过程记录分别在 frame 497 抓取/498 释放与 frame 498 抓取，图像已归档到
`paper_figures/task_07_ballbimanual/process/`。

额外做了严格水平目标测试：

```text
target palm normal = [0, 0, 1]
solved palm normal = [-0.0502, 0.0808, 0.9955]
normal error = 5.457 deg
```

离屏顶视图 `outputs/tmp_task_eval/palm_horizontal_top.png` 显示右手可见
网格的掌心平面水平，排除 URDF 手掌网格与几何轴装反。Task 04 的
`side=right` 只驱动右手；左手保持加载姿态，不能拿来判断右手映射。

### 8.17 Task 08 初始化稳定性修正

Task 08 首次启动在摄像头初始化前失败，锅被机器人静置动作弹开。离线复现
显示手柄在 600 步静置内漂移 `0.205 m`。现在锅任务初始化静置期间临时固定
锅和手柄质量，静置后恢复；测试新增锅直立与稳定检查。完整任务审计
`115/115` 通过。该次没有完整 trial 报告，不计入 Task 08 成败，仍需现场
复测。

第二次复测在 `0.546 s`、有效手帧为 0 时判成功，确认是初始化阶段机器人
前伸手臂把锅顶起造成的假成功。现在仅在 `potbimanual` 摄像头标定期间关闭
机器人对锅/手柄的碰撞；双手开始跟手且机器人连杆离开锅组至少 `5 mm` 后
恢复真实碰撞。物体质量、抓取判据和鼠标 picking 均未改变。

锅模型也已纠正：由低矮实心圆柱改为底部贴桌、高 `130 mm` 的空腔锅，左右
手柄位于锅口两侧。几何测试检查空腔结构、锅底与锅口高度以及手柄左右分布；
完整任务审计 `116/116` 通过。

锅弹起的约束根因也已修复：原来把父子相对位移写错到了子体局部坐标，导致
固定约束启用时产生冲量。现在按“父体局部相对位姿 + 子体零锚点”创建约束；
240 步重力测试中锅保持直立且不会误触发成功判据。

### 8.18 Task 08 鼠标成功的作废与接触门控

```text
former completion = 29.200 s
status = invalidated
reason = user confirmed completion came from mouse dragging
```

该次报告和截图已移入 `legacy`。正式评测新增任务级门控：`potbimanual`
成功后以前 24 个物理步内，左右机器人手必须分别真实接触对应手柄。鼠标
picking 继续常开，但单独用鼠标抬锅不能再触发正式成功。

Task 08 修正后的有效现场 trial 运行满 60 秒，锅只抬升约 `4.2 cm`，未达到
`15 cm`，因此仍为失败。人工摄像头测试窗口现提高到 120 秒仿真时间和
300 秒真实等待；成功判据不变。

长窗口复测被用户关闭，未生成完整报告；相关过程图已移入 `legacy` 并记为
中断试次，Task 08 仍为未完成。

该中断试次的 1833 帧双侧遥测显示：左手掌心法向约偏离竖直 `95 deg`，
右手约 `32 deg`，掌面不正对且不镜像；抓取约束父连杆均为 `hand_base_link`，
不是指腹或手柄接触点；接触后腕角出现数十到百余度突变，导致锅被弹出。
正式门控现要求左右手近期分别接触左右手柄，鼠标或掌根挤锅不能判成功。

同一遥测中两约束在 frame 1767-1786 同时存在，锅高度判据于
frame 1778-1802 连续成立 25 帧，说明手确实把锅抬到桌面以上至少
`0.15 m`。但左手绑到 `handle_r`、右手绑到锅体，且父连杆均为手基座，
因此这是高度达标但接触方式不合格的试次，不能计正式成功。

`potbimanual` 现使用专用双臂夹持：左右手、腕或前臂与锅组双侧真实接触
6 个物理步后，在其中一个实际接触点建立局部约束；夹持期间关闭重复的
机器人—锅碰撞。通用 `hand_base_link` 焊接已禁用，鼠标仍可拖动物体，
但必须形成双臂夹持才能通过成功门控。完整任务审计 `118/118` 通过。

首次现场验证发现手部开合识别抖动会触发“拆夹后立刻重夹”。正式 trial 中
双臂夹持建立后现保持到成功或窗口关闭，不再因短时手势波动中途释放。

### 8.20 Task 08 potbimanual 双臂吸附辅助验证

```text
completion = 35.050 s
steps = 8412
camera frames = 701
success hold = 120 physics steps
initial pot = [0.4114, 0.0, 1.1793] m
final pot   = [0.4254, 0.0536, 1.3379] m
final height above table = 0.2436 m
clamp anchor = pot -> L_pinky_intermediate
left contact = L_pinky_intermediate
right contact = R_ring_proximal
```

锅被双臂夹持后抬到桌面以上约 `0.244 m`，并连续保持 120 个物理步；
但该结果依赖接触门控后的 proxy 吸附约束，只算辅助验证，不计完整物理
成功，也不进入 30 任务正式成功率。报告已降级为
`vision_08_potbimanual.partial_proxy_arm_clamp_20261129.json`。

### 8.21 Task 09 通用接触锚点修正

Task 09 首轮虽然满足番茄的位置判据，但约束父连杆为
`R_hand_base_link`，且没有实际接触锚点，现场表现为番茄吸附在手外，不能
计有效抓取。通用抓取现已按同侧真实接触连杆选择指腹、手掌、腕或前臂，
并使用实际接触点建立约束。该次报告和截图已降级为 `legacy`，Task 09
需要重测。

### 8.22 Task 09 的锅固定到 Task 05 垃圾桶位置

用户要求 Task 09 的容器不随机器人或番茄移动，并复用 Task 05 已成功
摄像头试次中垃圾桶的桌面位置。正式 Task 05 报告的垃圾桶初始中心为
`[0.5013, 0.1891, 1.1894]`，其中 x/y 是桌面位置；Task 09 的锅高度为
`0.12 m`，因此保持 x/y 为 `[0.5013, 0.1891]`，中心 z 按锅半高 `0.06 m`
放到当前桌面上。

摄像头 Task 09 场景在布局和静置结束后执行专用放置：

- `pot` 位置固定为本题要求的 x/y，朝向保持竖直；
- `pot` 质量设为 `0`，清除基座速度，作为静态场景目标；
- 只对 `--policy camera --task pottomato` 生效，不改任务源码中的通用
  布局，也不影响 Task 05、手臂、手腕或手部映射；
- 场景报告新增 `camera_pottomato_setup`，记录固定位置、来源和静置高度；
- 新增测试推进 240 个物理步，确认锅的 x/y/z 不发生位移。

验证命令与结果：

```text
E:\python3.11.7\python.exe -m py_compile devtools\task_eval.py tests\test_task_audit.py
exit=0

E:\python3.11.7\python.exe -m unittest tests.test_task_audit.SceneLayerTests.test_camera_pottomato_fixes_pot_at_balltrashcan_position tests.test_task_audit.SceneLayerTests.test_camera_balltrashcan_uses_a_real_pre_grasp_start tests.test_task_audit.CameraHandPolicyTests.test_pottomato_success_requires_a_finger_or_palm_contact_proxy -v
Ran 3 tests / OK

E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v
Ran 122 tests / OK

E:\python3.11.7\python.exe devtools\check_gbk_safe.py --strict
exit=0
```

16:19 和 16:27 的两次试次都在 `startup hold` 中断，没有手部有效帧、
接触或抓取约束，因此不是可评价的抓取失败。对应开始图和遥测已移入
`legacy` 或带 `invalid_startup_hold` 的归档名；Task 09 仍记为 `failed`，
现场成功判定必须来自修复后的新正式 JSON。

### 8.23 Task 09 对齐 Task 05 接触与滚动参数

Task 09 的番茄原比 Task 05 的球更容易滚动。Task 05 球使用
`lateralFriction=2.0`、`rollingFriction=0.12`、`spinningFriction=0.03`、
`linearDamping=0.30`、`angularDamping=1.00`；固定垃圾桶使用
`lateralFriction=1.2`。

现在 Task 05 的球和 Task 09 的番茄在接触增强时保留同一组物体动态参数，
Task 09 锅使用与垃圾桶相同的静态侧摩擦 `1.2`。番茄增加与 Task 05 球
相同的 `3 mm` 碰撞壳。其他任务保持原接触参数，避免改变已验证的
`uprearcup` 自然倾倒行为。

验证：

```text
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v
Ran 122 tests / OK
```

16:58 Task 09 最新遥测为 1182 帧、`contacts=0`、候选锚点 `0`，因此
“焊不上”的直接原因是手指尚未形成真实接触，不是接触锚点代码拒绝。

番茄半径由 `0.020 m` 增至 `0.025 m`，碰撞壳随之为原始
`25 mm` 加 `3 mm` padding。该改动只影响 `pottomato`。

17:19 试次中，握拳姿势在多次接触点之间稳定变化，但候选父连杆在
`43/48` 两根真实手指之间交替，稳定计数反复回到零。现在同优先级且仍在
接触的既有手指会保持为候选父连杆，避免被另一根手指逐帧抢占；锚点仍来自
当次 `contact[5]`，不会退到固定点。

锅上方判据使用锅半径 `0.08 m` 作为中心横向范围：番茄中心位于锅面投影内
且高于锅面，即满足位置条件；停在锅边也算。

17:27 的短试次中，番茄候选已经稳定在同一根手指，但在通用 `12` 次确认前
接触就消失。番茄现与 Task 05 球一样使用 `6` 次真实接触确认，接触点仍必须
来自手指或手掌 `contact[5]`。

Task 10 `pottray` 使用同一套 `DualCameraPolicy`：左右手各自独立从真实
`contact[5]` 建立抓取约束，可以分别焊在锅表面。托盘是目标物，已从抓取辅助
候选中排除，双手不会误焊托盘。

最新 Task 10 遥测中，左右手接触候选分别达到 `9/12` 次后丢失，因此没有
建立约束。锅的快速确认现改为 `6` 次真实接触。托盘同时设为静态目标，
固定在 Task 05 垃圾桶的 x/y `[0.5013, 0.1891]`，中心高度取当前桌高加
托盘半高 `0.01 m`。

Task 10 的锅接触锚点允许同侧任意机器人手臂 link，包括手指、手掌、手腕、
前臂、上臂和肩部；仍使用当次 `contact[5]` 世界点。其他通用任务继续只允许
手指或手掌。

Task 10 正式成功报告的右臂末段数据显示：最后 `339` 帧中有 `147` 帧丢失
操作者右臂姿态，全部进入 `held`；右腕目标与实际 p95 差值升至
`243.1 mm`，IK 残差 p95 为 `234.4 mm`。恢复时目标还可能一帧跨过
`25 cm`，导致机械臂无法追上。

相机手臂目标现增加恢复门控：姿态丢失时把命令基准拉回机器人实际腕点；
连续丢失后重新获得姿态时，以 `10 mm/相机帧` 软过渡 `8` 帧，再恢复常规
限速。遥测新增 `tracking_recovery_frames`。

所有 30 个摄像头任务的可动物体现在统一使用 H1-2 Task 05 的接触动力学：
侧摩擦 `2.0`、滚阻 `0.12`、自旋摩擦 `0.03`、线阻尼 `0.30`、角阻尼
`1.00`。此前只有球和番茄使用这组参数，其他物体仍使用较弱的通用滚阻，
导致 GR1-T2 场景中的球类更容易滚动。

固定任务物体和桌面也统一使用强侧摩擦 `2.0`；固定容器不再保留较弱的
`1.2` 例外。


