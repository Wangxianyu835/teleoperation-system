# 2026-11-19 任务批量验证日志

## 已完成

### 最终稳定成功判定

- 成功判据必须连续成立至少 `500 ms`。
- 可动物体低于桌面 8 cm 时直接拒绝成功。
- trial 报告增加 `success_streak_max_steps` 和
  `success_rejected_reason`。
- 标定和启动等待期间冻结全部可动物体并清零速度。
- 标定完成后机械臂和手指先用 `2000 N` 强保持锁定，从实际腕点开始限速跟随。
- 操作者腕目标必须相对标定中性目标移动至少 `50 mm`，并连续保持 `3` 帧，
  才打开启动门；短时抖动和第一帧目标跳变不会触发机械臂动作。
- 打开启动门前不更新手指、不启用抓取辅助、不恢复任务物体物理。
- 腕目标小于 `2 mm` 的变化直接保持上一命令。
- 报告记录 `startup_arm_drift_max_mm`、`startup_target_motion_max_mm`、
  `startup_motion_frames` 和 `tracking_started`，用于区分机械臂漂移和摄像头噪声。

### 摄像头任务验证

| 任务 | 结果 | 说明 |
|---|---|---|
| `pushcube` | 最终规则下未成功 | 最近一次方块被推过头并掉下桌，未误记成功 |
| `pickcube` | 成功，`33.75 s` | 连续成功 `120` 个物理步，方块最终高度 `0.769 m` |
| `pickplacecube` | 成功，`17.46 s` | 方块放入固定盘子；此前“抓住但未放置”的报告保留为失败证据 |
| `uprearcup` | 旧成功撤销 | 实际上是碰倒后短暂立正，杯子最终掉到桌下 |

报告：

- `outputs/task_eval/pickcube_camera_stable_20261119.json`
- `outputs/task_eval/pushcube_camera_stable_20261119.json`
- `outputs/task_eval/pickplacecube_camera_startgate_v2_20261119.json`

## 肘部方向根因与修复

现场反馈：摄像头任务中机器人肘部弯曲方向与操作者相反。

根因：`paper` IK 分支虽然收到了方向映射生成的肘位置目标，但只用于普通
`PyBulletArmIK` 路径；paper 求解器此前只优化腕位置和腕姿态，肘目标实际上被忽略。

修复：

- `PaperArmIK` 的目标函数同时包含腕点位置、肘点位置、腕姿态、平滑项和
  正则项。
- 腕位置权重仍为 `50`，肘位置权重设为 `80`，姿态权重保持 `1`。
- 腕和肘位置通过一次 `getLinkStates()` FK 查询共同读取。
- `PyBulletArmIK.solve(..., elbow=...)` 现在会把肘目标真正传给 paper 求解器。
- 新增回归测试，验证加入肘目标后肘误差必须明显下降。

同一段 500 帧操作录像对比：

| 指标（H1-2 右臂） | 修复前 | 修复后 |
|---|---:|---:|
| 上臂方向误差中位数 | `10.42°` | `2.09°` |
| 前臂方向误差中位数 | `9.20°` | `2.80°` |
| 肘位置误差中位数 | `33.58 mm` | `6.74 mm` |

三台机器人均有同量级改善。

`pickplacecube` 修复后的现场报告进一步显示：

- 上臂方向误差中位数 `2.59°`
- 前臂方向误差中位数 `4.08°`
- 肘位置误差中位数 `8.37 mm`
- 腕位置误差中位数 `5.45 mm`
- 失败原因是手部只有 `182` 个有效帧，未形成抓取

## 场景离胸前过近

摄像头任务原先把整组物体放在机器人肩关节正前方的身体中线附近。现场又反馈
桌子和物体离机器人胸口过近。最终布局为：

- 右手控制时，任务物体整体向机器人右侧偏移 `6 cm`。
- 左手控制时对称地偏向左侧。
- 桌面近沿前移到 `x=0.29 m`，桌面顶面从肩下 `0.12 m` 降到
  `0.18 m`，为手臂、手和桌面在视觉上留出约 `6 cm` 的额外间隔。
- 物体组质心位于肩前 `0.38 m`，侧向布局半径 `0.15 m`。
- `pickplacecube` 单独使用“右侧深抓取区 + 对角放置区”：
  方块约 `[0.363, -0.100] m`，盘子约 `[0.389, 0.060] m`。
- 方块中心离桌沿约 `7.3 cm`，不再位于机器人胸前；两物体间隔约 `15.2 cm`。
- 桌面降低后，方块和盘子 IK 残差分别为 `2.2 mm`、`1.6 mm`。

`0.42 m / 0.16 m` 的布局虽然能让桌边达到 `0.29 m`，但盘子会在 `0.30 m`
局部搜索半径内仍差 `27 mm`，不可达。参数扫描后改为 `0.38 m / 0.15 m`：

- `pickplacecube` 方块 IK 残差 `9.7 mm`
- 盘子 IK 残差 `0.6 mm`
- 桌边 `0.290 m`
- 方块和盘子均稳定留在桌面

回归测试现在同时检查桌边距离、桌面支撑和 `ik_reach.ok`，不能只用
“物体还没掉”冒充场景可用。

现场继续反馈方块贴桌沿、机器人靠近盘子时会把盘子推走。最终修复：

- 方块向桌面内部和机器人右侧移，离桌沿从约 `2.4 cm` 增加到 `7.4 cm`。
- `pickplacecube` 的抓取辅助明确排除 `plate`，只允许吸附方块。
- 盘子在该相机任务中设为固定目标（`mass=0`、摩擦 `1.2`）；
  方块仍能正常落在盘子上，但盘子不会被机械手碰飞。
- 报告新增 `camera_pickplace_plate_fixed`、`camera_pickplace_spacing_m` 和
  `grasp_assist_excluded`，可以复查目标是否固定、布局距离是否符合预期。

## 启动自动抖动

现场反馈：操作者尚未动手时，机械手会先抖两下，把方块推近并继续抖动，最后
把盘子碰下桌。

根因由两个独立问题组成：

1. 相机标定结束后，机械臂仍以普通 `200 N` 预算保持初始姿势；接触和重力可能
   造成轻微下沉，随后切换为摄像头控制时出现一次弹动。
2. 原启动保持只按“标定后 12 帧”计时，不要求操作者真正移动。相机目标的小幅
   跳变也能开门并恢复物体物理。

修复后，启动安全条件必须同时满足：标定完成、保持帧结束、目标相对标定中性
位置移动至少 `50 mm`、该位移连续确认 `3` 帧。条件满足前运动和物体物理都
保持冻结。最新现场报告中 `startup_motion_frames=3`、`tracking_started=true`，
说明启动门确实由连续目标运动打开。

## `uprearcup` 杯子防滚

原始杯子是光滑圆柱，轻微扰动后会持续滚动。最初通过高滚动摩擦和角阻尼
处理，但物理上会把杯子锁在任意倾斜姿态，甚至出现单点接触也不倒下的假象。
该方案已撤销。

当前方案：

- 使用 `createCollisionShapeArray` 把杯体和一条纵向凸筋组合成**同一个刚体**。
- 不再创建独立长方体，也不使用固定约束。
- 杯体仍可在桌面滚动、倒下和被夹起，但凸筋会限制持续直线滚动。
- 物理参数使用 `rollingFriction=0`、`angularDamping=0.7`、
  `linearDamping=0.2`，不靠滚动摩擦锁死姿态。
- 杯子质量使用更接近陶瓷杯的 `0.20 kg`。
- 相机任务关闭 44 个非手部机器人连杆与杯子的碰撞，只保留右手手部接触；
  肩、肘、前臂扫过杯子时不再把它撞飞。
- 未抓取时限制水平速度 `0.30 m/s` 和角速度 `1.5 rad/s`；竖直重力和旋转
  不受限，杯子仍能自然倒下。
- `uprearcup` 桌沿固定在 `x=0.08 m`，给低桌布局下 10 cm 长杯体保留支撑。

场景回归检查包括：

- 轻微扰动后杯子不会持续滚出桌面。
- 45° 斜立的杯子在扰动后必须自然倒下，不能被摩擦固定。
- 杯子近端到桌沿至少保留 `4 cm` 支撑。

最新现场报告
`outputs/task_eval/uprearcup_camera_handonly_20261119.json`：

- 任务仍未成功，抓取辅助反复吸附/释放。
- 杯子从 `[0.232, -0.060, 0.930] m` 被接触后移动到
  `[0.240, -0.201, 0.930] m`，只移动约 `14.1 cm`。
- 杯子始终保持在桌面高度 `0.930 m`，没有弹飞或滚下桌。
- 说明本轮修复的是滚动/支撑链路，不能把未转正的任务算成功。

## TeleOpBench 原仓库抓取方式审计

参考路径：

`F:\26年大创 双臂遥操作平台\TeleOpBench-main (1)源代码\TeleOpBench-main`

关键文件：

- `teleop/robot_control/camera_ik_h1_2_media.py`
- `teleop/receiver_wrapper/camera_wrapper_h1_2_media.py`
- `teleop/robot_control/robot_hand_unitree.py`
- `assets/unitree_hand/unitree_dex3.yml`

原仓库没有 `createConstraint`、`getContactPoints` 或固定抓取逻辑。相机流程只做：

1. SMPL-X/MediaPipe 身体与手部关键点；
2. 手臂 IK 输出 7 个手臂关节；
3. Dex Retargeting 输出原装手关节目标；
4. 把手臂和手指目标写入 38 维动作；
5. 真实手电机按 `q_target` 执行。

`unitree_dex3.yml` 使用拇指、食指、中指指尖，`target_link_human_indices`
为 `[[0,0,0], [4,9,14]]`，`scaling_factor=1.0`，低通系数 `0.2`。
`robot_hand_unitree.py` 直接发送 7 个 Unitree Dex3 关节目标，没有吸附。

结论：论文的抓取是**纯物理接触抓取**。本项目的 `grasp_assist` 属于为仿真
稳定性增加的辅助，不应成为抓取主路径。后续应先保证 H1-2 原生手关节闭合并
形成真实接触，再决定是否保留辅助。

为减少辅助误判，当前已加入：

- 连续接触约 2 个摄像头帧后才允许辅助吸附；
- 手到物体中心超过 `12 cm` 时拒绝吸附；
- 只有手部数据有效、无捏合分类且连续约 8 个摄像头帧张开后才释放；
- 手部短暂丢帧或分类跳变时继续保持当前抓取；
- 报告记录距离拒绝次数、候选帧和释放确认参数。

纯物理抓取现场测试仍未成功，关闭辅助后没有形成可维持的杯体抓取。下一步应做
离线抓取台架，直接比较 H1-2 原生 12 关节目标、指尖位置与实际接触，而不是继续
调吸附阈值。

随后通过离线接触台架确认：

- 闭合手指可以产生真实接触，接触点数量和法向力不是零。
- 手部三指自然捏合中心约为 `[0.45, -0.16, 0.93] m`。
- 通用场景原来把杯子放在约 `[0.232, -0.060] m`，位于手掌后方，手指闭合时
  无法形成相对夹持面。
- `uprearcup` 现已把杯子放到右手预抓取中心，并在检测到握拳和至少两个手部
  接触点前保持静止；接触确认后才恢复杯子动态。

`outputs/task_eval/uprearcup_camera_physicalpregrasp_20261119.json` 中曾出现
`success=true`，但操作者确认是用鼠标在 PyBullet GUI 中拖正杯子，并非机器人
完成。该结果**作废，不计成功率**。

评测窗口现在强制关闭 PyBullet 鼠标拾取：

```python
p.configureDebugVisualizer(
    p.COV_ENABLE_MOUSE_PICKING, 0, physicsClientId=env.client)
```

每份 trial 报告增加 `gui_mouse_picking_enabled=false`，防止鼠标拖动污染后续
结果。

2026-11-20 的持续演示进一步验证了纯物理抓取：

- `pickplacecube` 在 `232.05 s` 达到成功；
- `grasp_attach_count=0`、`grasp_release_count=0`，整个成功过程没有使用吸附约束；
- `gui_mouse_picking_enabled=false`，没有鼠标拖动物体；
- 成功连续保持 `1447` 个物理步，超过要求的 `120` 步；
- 窗口按 `--demo-keep-open` 继续运行，直到操作者手动关闭。

报告：`outputs/task_eval/pickplacecube_demo_v2_20261120.json`。

针对现场“抓起来但没感觉”的体验，摄像头预览新增实时抓取反馈：

- 第二行显示 `grasp=none/contact/attached`；
- 同时显示物体名、手部接触点数量和接触法向力；
- 接触开始/结束、辅助吸附和释放都会打印到终端；
- 报告新增 `camera.grasp_feedback`，可复查最后一帧的物理接触状态。

随后现场发现方块只有单点接触后滑落。`pickplacecube` 现已采用与
`uprearcup` 相同的预抓取思路：

- 方块放在右手掌、拇指、食指和中指的实际捏合中心；
- 桌沿延伸到该位置下方，保证方块完整受桌面支撑；
- 握拳并形成至少两个真实手部接触点前，方块保持静止；
- 接触确认后才恢复动态，再允许抬起和搬运；
- 盘子仍保持远侧固定放置目标。

该布局的回归测试检查桌面支撑、预抓取位置、IK 可达和相机抓取辅助确认。

`balltrashcan` 已按同样方法接入预抓取：

- 球放在右手掌、拇指和食指/中指的实际捏合中心；
- 桌沿延伸以完整支撑球体；
- 垃圾桶设为固定目标，避免被机器人碰走；
- 球在形成至少两个真实手部接触点前保持静止；
- 接触确认后才恢复动态，开始搬运。
- 球增加 `rollingFriction=0.12`、`spinningFriction=0.03`、
  `linearDamping=0.30`、`angularDamping=1.00`，轻碰后不会无限滚动。
- 原任务中的垃圾桶其实是实心圆柱，无法装球。相机场景现在把它替换为
  真正的空心容器：8 段桶壁 + 底板上下一体的静态复合刚体。
- 回归测试会从桶口上方释放球，确认球能进入容器并满足成功判据。

2026-11-23 修正球体预抓取高度：球半径仍为 `0.03 m`，球心应位于桌面上方
`0.03 m`；恢复被方块尺寸调整误改的 `0.02 m`，消除 `10 mm` 的初始穿桌。
现有球体场景测试增加球底与桌面的实际 AABB 检查，防止再次出现穿透。
使用 `D:\Anaconda\envs\teleoperation\python.exe`：新增断言在修复前失败
（退出码 `1`，穿透 `10 mm`）；修复后 `-B -m unittest discover -s tests
-p test_task_audit.py -v` 为 `44` 项通过，`-B -m unittest discover -s tests`
为 `645` 项、`OK (skipped=3)`，两条命令退出码均为 `0`。

PyBullet 鼠标拾取默认仍关闭，避免污染正式成功率。交互演示可显式开启：

```powershell
--allow-gui-mouse-picking
```

报告会写 `gui_mouse_picking_enabled=true`；这类结果只能用于演示，不能计入
正式任务成功率。

持续演示入口：

```powershell
E:\python3.11.7\python.exe devtools\task_eval.py `
  --task balltrashcan --policy camera --side right `
  --camera-hand-force 600 --max-sim-s 86400 --max-wall-s 86400 `
  --demo-keep-open --render --preview
```

## 桌面高度

现场反馈桌面高度恰好与上臂和手腕连线重合，人在桌面上方操作时很难从画面中
区分机械臂和桌沿。

高度对比：

| 布局 | 桌顶高度 | 相对肩关节 |
|---|---:|---:|
| 上一版 | `1.174 m` | 肩下 `0.12 m` |
| 通用当前版 | `1.114 m` | 肩下 `0.18 m` |
| `uprearcup` 8/10 版 | `0.890 m` | 机器人下移 `0.03 m` 后的肩下 `0.374 m` |

针对 `uprearcup` 继续尝试过桌面 `0.70 m` 的 6/10 方案和机器人下移
`0.12 m` 的 `0.89 m` 方案。两者静态 IK 虽可通过，但会迫使杯子退到
桌沿以内，或在动态跟随中出现约 `200 mm` 误差，因此没有采用。

最终采用 `uprearcup` 8/10 方案：桌面 `0.89 m`、机器人下移 `3 cm`、
桌沿 `0.08 m`。场景回归确认：

- 杯子近端离桌沿至少 `4 cm`
- 杯子 `ik_reach.ok=true`，残差约 `4.1 mm`
- 实际腕点跟踪误差中位数约 `11.3 mm`
- 启动冻结逻辑不变

另外修正了 IK 可达检查的状态污染：以前连续测多个物体时，前一个 IK 解会改变
后一个物体的残差；现在每个点测量前都恢复机器人初始关节状态，报告中的残差
可以互相比较。

## 测试

最新全量回归：

```text
534 passed, 3 skipped, 470 subtests passed

`check_gbk_safe.py --strict` 通过。
```

## 当前状态

- `pickcube` 已在最终稳定规则下成功。
- `pushcube` 需要在目标区停稳，不能推过头。
- `pickplacecube` 已在最终场景下成功，完成时间 `17.46 s`。
- Level 1 剩余：`uprearcup`、`balltrashcan`。
- 30 个任务中 H1-2 有 24 个可正式评测，6 个为原任务判据或场景问题。

## 最新现场补充

- `--demo-keep-open` 演示模式已加入：任务成功后不再结束 trial，而是继续运行
  到手动关闭窗口。2026-11-20 使用 `pickplacecube + camera + preview` 打开
  持续抓取演示，方便队友现场观看。

- `pickplacecube`（`outputs/task_eval/pickplacecube_camera_elbowfix_v2_20261119.json`）：
  未成功；肘方向指标已经正常，但手部有效帧不足，未发生抓取。
- `pickplacecube` 启动门与 `0.29 m` 桌边现场验证
  （`outputs/task_eval/pickplacecube_camera_startgate_v2_20261119.json`）：
  未成功；机械手曾抓住方块并检测到松手，但最终方块位于
  `[0.393, 0.322] m`、盘子位于 `[0.566, 0.569] m`，没有完成“放进盘子”。
  报告确认方块和盘子仍留在桌面，不能把抓取或松手误报为任务成功。
- `pickplacecube` 最终现场成功
  （`outputs/task_eval/pickplacecube_camera_fixedplate_20261119.json`）：
  `17.46 s`；方块初始 `[0.364, -0.177, 1.204] m`，最终
  `[0.408, -0.057, 1.213] m`；盘子全程保持
  `[0.414, -0.017, 1.179] m`。抓取辅助只吸附一次方块，
  盘子没有被吸附或推离。
- 降低桌面后再次现场成功
  （`outputs/task_eval/pickplacecube_camera_lowtable_live_20261119.json`）：
  `24.63 s`；桌面高度 `1.114 m`，方块初始
  `[0.363, -0.100, 1.144] m`，最终 `[0.406, 0.106, 1.166] m`；
  固定盘子全程保持 `[0.389, 0.060, 1.119] m`，说明降低桌面没有破坏
  抓取和放置能力。
- `uprearcup`：等待很久仍没有右手入镜，已停止空跑；这次没有有效测试数据，
  不能计为成功或失败样本。

## 2026-11-21 手指接触闭合修复

现场现象：现实中的拇指与食指已经贴合时，机器人原装手的两个指尖仍有明显
距离；手掌张开时，机器人手又会偶尔停在半闭合状态。离线对 URDF 碰撞几何的
检查已经确认，H1-2、GR1-T2 和 G1 的手指与拇指在关节限位内可以真正接触，
所以问题不在机器人手模型本身。

根因在 MediaPipe 输入：

- 指尖贴合会遮挡关键点，world 三维坐标可能把已经接触的两点算成约半个掌宽；
- world 落点还会偶尔把张开的手判成 `index` 捏合或 `fist`；
- 原来的闭合强度从任意非零距离开始线性增加，张开的手因此也常得到
  `0.37-0.50` 的闭合量；
- 单帧分类跳变会直接改变目标关节，表现为手指反复张开和闭合。

本次改动：

1. `native_hand.py` 增加二维与三维联合测量。同一帧有有效二维手部关键点时，
   由二维落点裁决食指/中指捏合，world 结果保留为兜底和诊断数据。
2. 捏合触发阈值改为 `0.58` 掌尺度，`0.30` 掌尺度以内直接到达原装手的
   接触端点，避免“看起来合了但指尖没碰到”。
3. 增加约 `0.4 s`（8 个相机帧）的闭合保持。指尖短暂被遮挡时不再立刻
   松开，持续张开后正常释放。
4. `run_arm_quickcheck.py` 对应的三机器人实时链路和 `task_eval.py`
   的正式任务链路同时接入该逻辑。
5. 摄像头 HUD 和任务报告记录稳定信号、原始信号、来源、二维及三维测量，
   可以直接判断问题是否仍在识别层。

回归结果：

```text
Ran 543 tests in 106.496 s
OK (skipped=3)
GBK strict check: OK
```

现场打开的命令：

```powershell
E:\python3.11.7\python.exe devtools\run_arm_quickcheck.py --frames 0
```

窗口每侧数据行的 `pinch=` 是保持后的闭合信号，`raw=` 是当前帧原始信号，
末尾 `@image`、`@image-open`、`@world` 或 `@world-open` 表示裁决来源。

## 2026-11-21 30 任务可评测性收口

重新执行：

```powershell
E:\python3.11.7\python.exe devtools\task_eval.py --verify --robot all `
  --json outputs\task_eval\verify_all_20261121_ready.json
```

最终结果：

```text
[OK] 90/90 tasks evaluable, 0 excluded
```

这里的 `90` 是 `30 个任务 x 3 台机器人`。它表示每个组合都满足：
场景稳定、reset 不假成功、判据可触发、物体在可达范围内。它**还不是**机器人
实际完成任务的成功率。

本轮修复内容：

- `liftmug`：杯盖静置时本来就比杯心高 `0.055 m`，旧阈值 `0.05 m` 导致开局即成功。
  改为必须额外抬起 `2 cm`。
- `openmicrowave`：关门状态离本体中心就有 `0.16 m`，旧阈值 `0.12 m` 开局即成功。
  门改成不与本体互穿，并要求拉离 `0.20 m`。
- `opendrawer`：旧抽屉厚 `0.28 m`，比柜体还深，初始必然互穿。改成柜面薄抽屉，
  关闭位置距柜心 `0.165 m`，拉出到 `0.19 m` 以上才算成功。
- `breadtoaster`：按钮改为烤面包机前面的可推动按钮；旧的“按到世界坐标 z 以下”
  会要求把按钮按进桌面。现在要求向机身内推动至少约 `3 cm`。
- `rotatehearth`：旧判据要求旋钮向下进入桌面 `1 cm`。现在实际遥操作要求
  “旋转超过 30 度且机器人仍与旋钮接触”；无机器人的判据审计只验证旋转。
- `pottomatoout`：实心圆柱锅改为八段桶壁加桶底的真正空心锅。番茄现在可以
  放在锅内，场景层明确识别容器与内容物，不会把番茄自动弹出去。
- `potbimanual`：锅从“世界坐标高于 0.58 m”改为“高于桌面 15 cm”；同时把两个
  手柄移到锅体外侧，避免 G1 下沉底座后与锅体互相穿插。G1 不再需要
  `sink` 场景模式。
- 场景层对高于/低于可达球的物体不再执行 `sqrt(max(1e-6, ...))` 的伪夹取，
  避免数值保护退化成几十米的物体飞移。

截止本轮，30 个任务已没有 `CRITERIA_INVALID`、`CRITERIA_ABSOLUTE` 或
`SCENE_UNSUPPORTED` 排除项。必须继续区分：

- **可评测**：本轮完成；
- **纯物理成功率**：下一阶段采集；
- **assisted / manual-demo**：只能作为辅助结果，不能混入论文成功率。

## 2026-11-23 MediaPipe 抓握几何与接触即停

现场持续反馈“现实中已经捏住，机器人仍然夹不住方块”。本轮先测量 H1-2 原装手
不同闭合强度下的真实拇指-食指碰撞面距离：

| 闭合强度 | 最近距离 |
|---:|---:|
| `0.0` | `85.2 mm` |
| `0.4` | `55.5 mm` |
| `0.6` | `33.1 mm` |
| `0.8` | `13.6 mm` |
| `1.0` | `4.7 mm` |

原任务方块边长 `60 mm`，已经接近张开状态的两指跨度；完全闭合时又会继续向
物体施力，容易把方块从指尖挤出。针对 `pickcube` / `pickplacecube` 做以下调整：

- 方块从 `60 mm` 缩为 `40 mm`，质量改为 `0.04 kg`；
- 摩擦从 `0.5` 提高到 `1.2`，并增加基础阻尼；
- 方块在摄像头任务启动时预先移动到原装手真实捏合中心，不再要求操作者只靠
  手臂运动把物体与指间中心对齐；
- `pickcube` 的抬起高度改为相对桌面上方 `0.18 m`，避免为绝对高度把机器人
  底座压进桌子；
- 增加“接触即停”控制：只有拇指连杆和食指/中指/无名指/小指连杆同时接触
  同一物体时，才把当前手指关节位置作为保持目标，阻止手指继续闭合；
- 该控制不创建手-物体约束，`grasp_attach_count` 仍为 `0`，物体继续完全受
  接触与摩擦支配；
- 持续松开手后恢复相机控制，不会永久锁死。

手动演示还修正了一个鼠标问题：以前 `--allow-gui-mouse-picking` 已经开启，
但启动阶段把物体质量冻结成 `0`，PyBullet 无法用鼠标拖动。现在演示模式会自动
保持物体为动态刚体；正式评测仍然禁用鼠标并保留启动冻结门。

回归结果：

```text
Ran 549 tests in 88.632 s
OK (skipped=3)
GBK strict check: OK
```

FFG 手套分支本轮只完成代码评审和独立离线验证，没有接入 MediaPipe 主链路。
其位置是后续第三种输入：MediaPipe -> VR -> FFG；当前继续以 MediaPipe 做任务。

## 2026-11-23 队友 Dex/原生手后端合并

队友提交 `e0eb35ff41e287782bef19512cda7c469d45e44c` 是一个真实 merge commit，
第一父为队友分支 `8c7dab4`，第二父为本方主线 `49d54b4`。已快进合并。

本轮主要新增：

- 原生手规格层：从实际 H1-2 / GR1-T2 / G1 URDF 提取关节、限度、mimic 关系、
  指尖 frame 和手掌几何；
- `NativeHandModel` 与原生手独立坐标展开，避免继续把 L21 17 维角度当作
  原装手真值；
- `dex_retargeting 0.4.6` 源码内置，并增加 `NormalizedDexRetargeter`；
- Dex 使用真实手部目标点做向量优化，不再依赖旧的手工 pinch endpoint 作为唯一闭合来源；
- 统一的 `HandJointResult` / `HandJointCommand`、规范哈希、限位检查和执行器；
- MediaPipe、Vision Pro、VR、训练、HDF5 录制和 Robot Part 场景的统一入口；
- 新的 `teleoperation robot control` / `hand control` CLI 路径。

Windows 依赖不能直接使用普通 pip 安装 Pinocchio。已建立独立环境：

```text
F:\conda-envs\teleop-dex
```

其中固定：

```text
numpy==1.26.4
nlopt==2.7.1
pinocchio==3.2.0
torch==2.15.0+cpu
```

micromamba 位于：

```text
F:\tools\micromamba\Library\bin\micromamba.exe
```

该环境避免破坏 E 盘现有的 MediaPipe/PyBullet 解释器。依赖安装后验证：

```text
Dex / native hand / unified input / VR subset:
41 passed, 2 skipped

Full merged tree:
640 passed, 5 skipped, 554 subtests passed
```

随后已把 Dex 直接接入 30 任务窗口。`task_eval.py` 的 `CameraPolicy` 在
`--policy camera` 下默认使用 `--hand-backend dex`，直接接收
`NormalizedDexRetargeter` 返回的
`HandJointResult`，按 `NativeHandSpec` 展开后写入
`env.action_joint_names`；旧 `auto/geometric/checkpoint` 仍可显式选择做 A/B。
Dex 的摄像头输入改走原生手的
`camera_palm_length_window3_v1` 三帧掌长归一化窗口，旧任务路径仍使用原
`MediaPipe -> L21 18D -> NativeHandAdapter`。实时抓取仍由物理接触决定，
Dex 不读取旧的二维 pinch 分类来修改关节。

实机启动命令：

```powershell
$env:MAMBA_ROOT_PREFIX='E:\cache\micromamba'
$env:PYTHONPATH=(Resolve-Path 'src').Path
& 'F:\tools\micromamba\Library\bin\micromamba.exe' run `
  -p 'F:\conda-envs\teleop-dex' python devtools\task_eval.py `
  --task pickcube --robot h1_2 --policy camera --side right `
  --hand-backend dex --camera-grasp-assist off `
  --camera-hand-force 600 --preview --render
```

Windows 上 MediaPipe、PyBullet 与 Torch 的原生动态库存在加载顺序冲突。
任务入口在创建仿真和摄像头模块之前预载 Torch，普通命令现在可直接启动；
窗口启动信息应显示：

```text
hand -> native joints: dex
```

2026-11-23 第一次真实摄像头运行完成 1200 个摄像头帧。右手检测到 654 帧，
Dex 有效输出 590 帧，手指求解约 4.3 ms；食指捏合分类出现过 207 帧。
报告记录的真实物理接触最高达到 4 个手部连杆同时接触，接触法向力最高
61.7 N，“接触即停”触发 1 次且没有创建吸附约束。60 秒 trial 内方块被推动
但未达到抬起判据，最终返回前手已经张开，因此本次结果仍是
`success=false`，不能当作握持或任务成功证据。后续现场复测应分别记录
Dex/geometric 的峰值关节闭合、接触连杆数和任务成功率。

相关回归：

```text
tests/test_arm_realtime_bridge.py::EntryAndReplayTests: 5 passed
tests/test_task_audit.py + tests/test_hand_backend_factory.py:
49 passed, 5 subtests passed
Full test suite:
642 passed, 5 skipped, 554 subtests passed
30 tasks x 3 robots:
90/90 evaluable, 0 excluded
GBK strict check: OK
```

### 食指/拇指接触与鼠标演示

现场反馈有两件事同时失败：

- 真人拇指和食指已经相碰，机器人两指仍相距很远；
- 新链路打开后，鼠标拖不动任务物体。

两件事不是同一个根因。`pinch_signal_details()` 能测到真人捏合，但 Dex
同时优化五个指尖；在 H1-2/GR1-T2 上，满足其余指尖目标的局部解仍可能让
拇指与食指相差 40 mm 以上。现在 Dex 在检测到食指或中指捏合时，会从机器人
URDF 的关节限位内求一个“两指尖真实接触”的独立关节位形，并按捏合强度分帧
平滑过渡到该位形。它只在捏合期间生效，张手立即退回 Dex 原始输出；不创建
手-物体约束，也不改变物体质量。该修正可用
`--camera-pinch-correction off` 关闭做 A/B。

鼠标拖动必须同时满足两个条件：GUI 中允许 picking，且任务物体没有被启动
冻结门改成 `mass=0`。演示命令使用：

```powershell
--allow-gui-mouse-picking --demo-keep-open
```

前者会关闭摄像头启动阶段的物体冻结，后者保证任务判据已经满足后窗口仍保持
打开。此类运行只能用于演示和排查，报告会写
`gui_mouse_picking_enabled=true`，不能算论文成功率。

本轮针对性回归：

```text
tests/test_normalized_dex.py
tests/test_task_audit.py
tests/test_arm_realtime_bridge.py::EntryAndReplayTests
53 passed, 5 subtests passed

Full test suite:
644 passed, 5 skipped, 554 subtests passed
GBK strict check: OK
```

同一次 180 秒手动演示报告中，`gui_mouse_picking_enabled=true`、
`camera.freeze_objects=false`，鼠标拖动链路有效；Dex 捏合接触修正运行
530 帧，右手有效 2015 帧，并两次触发“多连杆接触后停指”。这次 trial 也
返回了成功，但鼠标 picking 允许人为移动物体，所以只能作为演示证据，
不计入论文正式成功率。

### 全掌握拳与误触发保护

后续现场反馈有两点：

- 食指和拇指捏合时，机器人仍不像一次有效捏取；
- 手没有握持时，机器人偶尔也会闭手。

第一个问题分成两层。Dex 的“五指尖联合优化”在 H1-2 上不保证拇指和食指
相互接触；另外旧分类让图像空间无条件覆盖世界空间，图像视角下的完整握拳
可能被标成单指捏合。现在：

- 世界空间和图像空间都确认握拳时，才输出 `fist`；
- Dex 四指闭合度较高且存在明确握持意图时，切到由机器人 URDF 求出的握拳
  位形；该位形先让拇指与食指形成对掌接触，再把中指、无名指和小指卷向掌心，
  不再采用“四指单独卷曲、拇指留在外侧”的旧位形；
- 食指/中指捏合仍使用两指尖真实接触位形。

第二个问题由三道门共同防止：握持信号必须连续 4 帧确认；食指/中指捏合
强度至少 `0.45`、距离比不超过 `0.45`，并且被选手指自身的 Dex 闭合度
至少 `0.25`；全拳分类与 Dex 原始闭合度必须
同时成立（原始闭合度至少 `0.55`，单指捏合误判成全拳时要求至少 `0.85`）。
没有明确握持意图时，`open_guard` 会把 Dex 的误闭合目标平滑
拉回原装手张开位形。报告记录
`max_raw_finger_closure`、`max_corrected_finger_closure` 和
`open_guard_alpha`。

闭合和释放采用不同时间常数：闭手每帧最多向接触位形靠近 `25%`，减少突然
合拢把物体弹飞；确认张手后，握持保持只延续 3 帧，`open_guard` 每帧最多
回张 `70%`，不会再维持约 1.5 秒的握持。

鼠标有两种用途：

- `--allow-gui-mouse-picking`：整个 trial 都允许鼠标，适合调场景，结果只算
  手动演示；
- `--setup-gui-mouse-picking`：只在摄像头标定阶段允许鼠标，机械臂开始跟手
  时程序自动关闭 picking。

当前现场按用户要求使用第一种，鼠标保持常开。

### 手部碰撞与 GUI 相机记忆

现场看到 4 cm 方块偶尔穿过手指。12 个原装手指连杆都有碰撞网格，因此不是
“手没有碰撞体”，而是小物体在快速闭手时发生了离散步穿透。摄像头任务现在：

- 给每条手指碰撞连杆增加 `1.5 mm` 表面余量、`1.4` 横向摩擦和零接触处理
  阈值；
- 给动态任务物体设置 CCD 扫掠球半径（`pickcube` 的 4 cm 方块为 `18 mm`）；
- 不创建物体约束，真实接触仍由手指—物体碰撞决定；
- 报告 `scene.hand_contact_reinforcement` 记录参与设置的连杆和物体。

PyBullet 相机视角现在会记住。用户拖动/缩放仿真窗口后，程序每 30 个摄像头
帧保存一次；正常退出时再保存。文件位于：

```text
F:\simulation_platform\outputs\task_eval\camera_view_<robot>.json
```

下一次同机器人启动时自动恢复最后一次视角；没有存档时使用正面 45 度、
俯角 18 度、距离 2.2 m 的默认值。

相关回归：

```text
native hand pinch + Dex contact + task policy:
60 passed, 11 subtests passed

Full test suite:
650 passed, 5 skipped, 554 subtests passed
```

## 2026-11-23 30 任务实测阶段进度审计

用户指出当前工作已经进入 30 任务实测阶段。此前把“场景可评测性收口”和
“正式评测尚未开始”分得过开，会低估当前现场进度；本记录据此纠正口径。

当前状态：

- 30 任务实测已经启动，正在逐任务进行真实摄像头 trial、抓取调试和失败原因定位；
- 当前分支为 `restore/arm-1aaabb2`，审计起点提交
  `b0c6d2660734516749f9f6b3508d79c16c92b547`，工作树干净；
- `verify_after_dex_20261123.json` 记录三机器人 `90/90` 可评测，
  `H1-2`、`GR1-T2`、`G1` 各为 `30/30`；
- `pickcube`、`pickplacecube`、`uprearcup`、`balltrashcan` 等任务已有多轮
  真实摄像头报告和修复记录，说明批次已经进入任务执行层；
- 现有现场记录和最新无辅助 `pickcube` trial 仍可能失败，因此要继续逐项采集，
  不能用“可评测”或调试成功替代正式成功率。

本次审计验证：

```text
tests/test_task_audit.py
tests/test_normalized_dex.py
tests/test_arm_realtime_bridge.py

241 passed, 3 skipped, 23 subtests passed in 31.48 s
```

证据边界：

- `gui_mouse_picking_enabled=true`、抓取辅助或 `--demo-keep-open` 的 trial
  只能用于调试和演示，不能计入论文正式成功率；
- 无辅助、关闭鼠标 picking 的任务 trial 才进入正式统计；
- 每个任务的日志至少记录 task、robot、trial、success、completion time、
  失败原因、手部后端、是否启用辅助和是否启用鼠标 picking。

下一步第一件事：继续当前 30 任务实测，按任务补齐正式 trial 记录和汇总表，
不要再把当前阶段描述成“评测尚未开始”。

## 2026-11-23 任务实测继续：入口、场景支撑与前置动作

本轮不再重复从零跑 30 个环境，改为以已有摄像头成功报告为基线，只修复当前任务
执行会直接影响的问题。

已有真实摄像头成功证据：

- `pushcube`：`7.97 s`，`pushcube_camera_live_v4_labeled.json`；
- `pickcube`：`37.03 s`、`21.38 s`、`33.75 s`，见三份
  `pickcube_camera_*.json`；
- `pickplacecube`：`17.46 s`、`24.63 s`、`232.05 s`，见三份
  `pickplacecube_*.json`；
- `uprearcup`：`43.11 s`，`uprearcup_camera_physicalpregrasp_20261119.json`；
- `balltrashcan`：目前尚未成功，继续作为 Level 1 剩余项。

本轮修复：

1. `task_eval.py` 的 `scripted` 模式不再接收摄像头专用的
   `camera_view_path`，修复全量批次在第一个任务前退出的问题；
2. 场景静置前检查物体中心是否仍在桌面水平范围内，避免 IK 布局把锅手柄、
   盘子和书等物体放到桌沿外；
3. `potbimanual` 的锅体与两个手柄在场景层绑定为同一装配体并关闭内部碰撞，
   避免重力或分离步骤把手柄拆掉；
4. `ballbimanual` 的成功高度改为相对桌面，避免场景层抬高整张桌子后在 reset
   时直接判成功；
5. `scripted` 的抓取距离改为按物体尺寸计算，不再用固定 `10 cm` 中心距拒绝
   锅、平底锅和水壶；
6. `panhearth`、`pottomatoout`、`pottomatoplate` 的脚本先移开盖子再抓取内容物。

验证：

```text
tests/test_task_audit.py:
52 passed, 5 subtests passed

task evaluation + Dex + realtime arm:
244 passed, 3 skipped, 23 subtests passed

full suite under E:\python3.11.7:
646 passed, 11 skipped; 1 Dex-native test failed only because pinocchio is absent

same Dex-native test under F:\conda-envs\teleop-dex:
1 passed

targeted scripted validation:
pickcube, pickplacecube, pottomato, pourwater passed
```

证据边界：`potbimanual` 在场景支撑修复后曾成功，但继续调整桌面覆盖规则时出现
装配体滑落；该项在正式记录中仍标记为不稳定，不能只引用单次成功。

下一步第一件事：保持当前已有的 `pushcube` / `pickcube` / `pickplacecube` /
`uprearcup` 摄像头成功证据，集中攻 `balltrashcan`；不再重跑已经完成的全部历史
任务来等待一个总表。

### `balltrashcan` 单任务复测（2026-11-23）

在提交 `48d8938` 上分别用左手和右手跑脚本档，各 1 trial：

| 侧别 | 结果 | 仿真结束 | 抓取时的手掌-球心距离 | 报告 |
|---|---|---:|---:|---|
| right | 失败 | `9.5 s` | `0.448 m` | `outputs/task_eval/balltrashcan_scripted_continue_20261123.json` |
| left | 失败 | `12.6 s` | `1.102 m` | `outputs/task_eval/balltrashcan_scripted_left_20261123.json` |

两次运行的腕点到位误差都只有 `3-4 mm`，但手掌到球心仍很远，说明失败点在
手腕目标与手掌抓取中心之间的几何，而不是场景里的球不可达。后续应先检查
`balltrashcan` 下 `hand_link`、掌心 link 展开和小球中心是否使用了同一世界帧，
再用真实摄像头 trial 对照；不能通过放大抓取距离把这两次失败改成成功。

继续定位后发现，抓取时刻的球已经被接近路径从
`[0.285, -0.099, 1.104] m` 碰到 `[0.631, 0.093, 1.104] m`；手掌本身并没有
离开初始球 `0.448 m`。因此新增脚本档的预抓取冻结：

- 规划 `pick` 时先保存小球质量并把物体临时设为静态；
- 手腕完成下降和停稳后，在建立抓取约束前恢复原质量；
- 若抓取失败或环境关闭，仍然恢复质量，避免污染后续任务。

实测效果：

| 阶段 | 手掌-球心距离 | 结果 |
|---|---:|---|
| 冻结前 | `0.448 m` | 抓取 MISSED |
| 冻结后 | `0.075 m` | 抓取约束成功 |

同时把 `balltrashcan` 的容器改为空心、固定基座，避免球落在实心圆柱顶面后
滚走。最终球已能保持在桶口高度，但横向位置仍距桶中心约 `6 cm`，未达到
`4 cm` 判据，因此 `balltrashcan` 仍记为失败。

报告：

- `outputs/task_eval/balltrashcan_geometry_debug_20261123.json`；
- `outputs/task_eval/balltrashcan_pregrasp_freeze_20261123.json`；
- `outputs/task_eval/balltrashcan_hollow_20261123.json`；
- `outputs/task_eval/balltrashcan_fixed_20261123.json`；
- `outputs/task_eval/balltrashcan_lower_target_20261123.json`。

下一步第一件事：修 `balltrashcan` 的落点闭环，把最终球中心从约
`[0.292, 0.070] m` 调到桶中心 `[0.304, 0.129] m` 的 `4 cm` 范围内，再做
真实摄像头 trial。

### `rotatefaucet` 单任务复测（2026-11-23）

旧任务把水龙头手柄建成独立自由刚体，场景校正再移动底座后，手柄会从底座上
滑落。现在在 `RotateFaucet._set_initial_positions()` 中用
`JOINT_POINT2POINT` 把两者连接起来，保持手柄支点但允许绕手柄关节旋转。

右手脚本档复测：

- 预抓取冻结后，手柄抓取成功，手掌-手柄距离 `0.091 m`；
- 手柄始终留在支点附近，最终位置 `[0.320, -0.010, 1.179] m`；
- 使用腕部 `yaw` 关节尝试转动 `120 deg`；
- 判据连续成立最多 `43` 个物理步，未达到要求的 `120` 步，因此仍记失败。

报告：`outputs/task_eval/rotatefaucet_yaw_20261123.json`。

结论：自由刚体掉落问题已修复，剩余问题是手腕限位/求解误差导致手柄
转动角度无法维持超过 `180 ms`。下一步需要在真实摄像头 trial 中检查腕部
姿态是否能持续越过 `86 deg`，再决定是调整转动原语还是任务几何。

### `rotatehearth` 单任务复测（2026-11-23）

该任务原先没有脚本动作，只执行 standby，因此必然失败。现补入“预抓取冻结 ->
抓取旋钮 -> 腕部 `yaw` 转 `120 deg` -> 停稳”的动作原语。

右手脚本档复测：

- 抓取成功，手掌-旋钮距离 `0.090 m`；
- 转腕段腕点残差 `0.005 m`，旋钮最终仍在桌面上方；
- 成功判据连续成立最多 `11` 个物理步，说明旋转/接触只短暂成立，未达到
  `120` 步；
- 结果仍记为失败。

报告：`outputs/task_eval/rotatehearth_primitive_20261123.json`。

剩余问题集中在持续接触判据，而不是物体不可达。下一步需要在真实摄像头链路
检查手指闭合后是否保持至少一只手部 link 与旋钮接触，并避免脚本固定抓取约束
被误当作物理接触。

### 2026-11-23 交互操作与手动抓取模式

现场要求鼠标在调试和演示时始终可用，同时希望握拳后能可靠拿起掌心内的小球。
原有两种设置都不满足：

- 正式评测默认关闭 mouse picking，避免鼠标拖动污染成功率；
- `--camera-grasp-assist on` 仍要求至少两个真实接触点；当手指视觉上闭合、
  但碰撞几何没有接触球时，不会锁定物体。

因此新增 `--camera-grasp-assist manual`：

- 鼠标 picking 由运行命令始终开启；
- 物体在启动和标定期间保持动态；
- 握拳/捏合阈值降为 `0.15`；
- 只要物体在掌心 link 的 `12 cm` 内，就允许建立固定抓取约束；
- 报告明确记录 `manual_grasp=true`、最小接触数和阈值；
- 该模式只能用于交互调试和演示，不能混入论文正式成功率。

正式模式 `--camera-grasp-assist on` 的行为不变，仍要求真实接触。

`balltrashcan` 的正式摄像头短 trial 已完成 `1200` 帧，其中手部有效 `253`
帧；最终机器人与球、桶均无接触，因此失败，不能把交互后的成功当成正式结果。
报告：`outputs/task_eval/camera_balltrashcan_live_20261123.json`。

进一步现场反馈：

- 鼠标必须在调试和操作时持续可用，不能只在标定阶段使用；
- 球的中心已经位于掌心，但人手握拳后机器人仍抓不起来；
- H1-2 的拇指与其余手指不能像人手一样完全形成对掌笼状包络，原有真实接触
  抓取辅助因此不会触发。

新增 `--camera-grasp-assist manual`：

- 适用命令必须显式同时开启 `--allow-gui-mouse-picking`；
- 握拳/捏合阈值降到 `0.15`；
- 不要求预先存在两个碰撞接触点；
- 物体中心距掌心 link 不超过 `12 cm` 且确认握拳后，建立固定抓取约束；
- 松开手后按原有持续张手逻辑释放；
- 报告写入 `manual_grasp=true`、`grasp_min_contacts=0` 和
  `grasp_pinch_threshold=0.15`，只能作为交互/演示证据。

正式模式仍使用 `--camera-grasp-assist on`，要求真实接触，默认不启用 manual。

修复后任务审计：

```text
54 passed, 5 subtests passed
```

### 2026-11-23 球体接触包络原型

手动吸附继续只保留为调试开关，正式接触路径改用物体感知的球形包络。

H1-2 右手实际使用了 6 个独立自由度：

- 拇指 yaw、pitch；
- 食指、中指、无名指、小指近端屈曲；
- 远端关节主要跟随。

现有 fist 位形把拇指和食指指尖压到同一点，食指与拇指处于球体同一侧，
不适合包围球体。新的 `independent_sphere_cage_pose()` 针对直径 `6 cm` 的球
返回一个手掌坐标系位形和球心。该位形由真实 PyBullet 碰撞模型筛选，而不是
指尖纯运动学近似。

接触台架结果：

```text
球质量: 0.03 kg
重力: -9.81 m/s^2
持续时间: 600 个物理步
最终接触: 4 个不同手部 link
食指-中指指尖间距: 约 94.4 mm
球相对掌心漂移: 约 15 mm
手-球约束: 未创建
```

初版 cage 的拇指-食指间距约 `51 mm`，但食指-中指间距只有 `24.6 mm`，
现场看起来像三指挤在同一侧。修正后在真实碰撞搜索中保留更宽的三指点阵：

```text
R_thumb_proximal_yaw_joint     0.478
R_index_proximal_joint         0.263
R_middle_proximal_joint        1.104
R_ring_proximal_joint          0.268
R_pinky_proximal_joint         0.000
R_thumb_proximal_pitch_joint   0.244
```

最终接触包含拇指中/远节、食指近节和中指中节；仍由真实碰撞和摩擦支撑。

同时修正拳头触发条件：此前必须同时满足 MediaPipe `fist>=0.65` 和 Dex 原始
闭手度 `>=0.55`。H1-2 的 Dex 输出在真实握拳时常只有 `0.3-0.4`，因此会触发
`open_guard` 把机器人手拉回张开。现在明确 fist 手势在 `>=0.45` 且 Dex 闭手度
`>=0.10` 时即切换模型对应的握拳/球形包络位形，放松条件不再覆盖明确握拳。

现场进一步发现：初版的球笼覆盖写成了“任意 correction gesture 都换成球笼”，
导致握拳、拇指-食指、中指捏合全部显示成同一个拇指—中指姿态。现已改为严格
手势分派：

- `fist` + 球在掌心 `12 cm` 内 -> 球形 cage；
- `fist` 且球不在附近 -> 普通全手握拳；
- `index` -> 拇指-食指 pinch；
- `middle` -> 拇指-中指 pinch；
- 食指-中指相碰不作为抓取手势；H1-2 没有独立的 MCP 内收/外展自由度，
  无法像人手一样让相邻两指横向贴合。

现场报告中捕获到一次典型误判：

```text
world = fist, strength 1.000
image = index, strength 0.858, ratio 0.340
```

旧实现用四指卷曲中位数且阈值仅 `0.10`，导致食指捏合时其他手指轻微弯曲就被
覆盖成 fist。现在 fist 判定使用四指卷曲的 25 分位数，并要求 `>=0.65`：
只有四根手指都实际卷曲时才进入 fist；单指捏合保持 index/middle。对应的
`sphere_cage_applies()` 仍要求 fist 且球在掌心 `12 cm` 内。

测试：

```text
test_normalized_dex.py + test_task_audit.py
60 passed, 5 subtests passed
```

垃圾桶几何修正：

- 旧相机场景的八块桶壁采用径向长条姿态，实际有效开口远小于名义直径；
- 改成切向桶壁后，内径约 `134 mm`、外径约 `150 mm`；
- 球直径 `60 mm`，放入时保留约 `37 mm` 径向余量；
- 成功判据未放宽，仍要求球心进入桶中心 `40 mm` 范围；
- 任务审计 `56 passed, 5 subtests passed`。

相机任务接入：

- `balltrashcan` 的球预放置位置改用 cage 位形对应的掌心球心；
- 检测到握拳后，Dex 输出向 cage 位形平滑过渡；
- `--camera-grasp-assist on` 仍要求真实接触，不会吸附物体；
- `--camera-grasp-assist manual` 只用于临时交互演示，正式结果排除。

验证：

```text
test_normalized_dex.py + test_task_audit.py
59 passed, 5 subtests passed
```

其他物体的泛化方向：

- 盒体：拇指—食指对面夹持，掌心作第三接触；
- 圆柱/杯体：拇指与食指/中指环绕直径，避开轴向开口；
- 笔/把手：沿长轴的指尖相对夹持；
- 平板/盘子：边缘夹持或掌心托举，接触点不放在质心投影上；
- 旋钮/门把手：对掌包络后施加切向力矩；
- 软体/薄片：增加掌心支撑和更多接触点。

统一接口应是“物体几何 -> 期望接触点 -> 关节空间优化 -> 接触柔顺控制”，
而不是按任务名维护互不相关的 fist 位形。

### 2026-11-23 摄像头手部抖动与接触摩擦 A/B

现场反馈 Dex 手整体抖动明显，且单指捏合仍会被握拳覆盖。修复：

- Dex 原始独立关节位置进入 pinch correction 前增加低通滤波，
  `--hand-smoothing 0.25` 现在对 Dex 路径实际生效；
- fist 使用四指卷曲 25 分位并要求 `>=0.65`，单指捏合不会被部分卷曲覆盖；
- 球笼只允许 `fist + 球在掌心 12 cm 内`；index/middle 使用各自 pinch；
- 相机手部电机力从 `1000` 降为 `600`，减少位置控制抖动；
- 手部碰撞 link 横向摩擦提高到 `2.0`；
- 可动物体横向摩擦提高到 `2.0`，旋转摩擦 `0.05`，滚动摩擦 `0.01`；
- 恢复系数保持 `0`，仍然不创建手—物体约束。

验证：

```text
hand pinch signal tests: 10 passed, 6 subtests passed
Dex + task evaluation: 60 passed, 5 subtests passed
```

后续现场复核又发现两个底层问题：

1. `getJointInfo()[16]` 是 parent link，不是 child link。此前预抓取位置、
   手—物体碰撞过滤和高摩擦被写到了掌根/父连杆，真正的手指碰撞 link 没有
   得到设置。现在统一使用 `child_link = joint_index`，并增加回归测试。
2. H1-2 的拇指—中指最优位形仍有约 `12.96 mm` 间隙，原优化器以 `1 mm`
   为成功判据，因此直接丢弃 middle pinch 位形，表现为“拇指—中指相碰时手不动”。
   middle pinch 现在接受 H1-2 可达到的 `15 mm` 最优接触位形；这是机器人
   关节限位决定的最小间隙，不是忽略手势。

本轮重新验证：

```text
normalized Dex + task audit + hand pinch:
72 passed, 11 subtests passed
```

局部手势进一步收口：

- `independent_pinch_pose(index/middle)` 完成后，把不参与该 pinch 的三根手指
  恢复到 `q_reference`，避免拇指—食指或拇指—中指动作带着其他三指一起收缩；
- `open_guard` 只作用于 index/middle/ring/pinky，不再覆盖任何拇指关节；
- 只有 Dex 四指误闭合度 `>=0.20` 且没有明确抓取手势时才启动 open guard；
- H1-2 middle pinch 的最优拇指—中指间隙约 `12.96 mm`，采用 `15 mm`
  可达容差生成位形，不再跳过 middle pinch；
- 手部接触参数改写到真实 child link（joint index），并同时提高 robot body
  的 friction fallback，避免 PyBullet link 参数查询差异。

回归：

```text
normalized Dex + task audit: 64 passed, 5 subtests passed
native hand pinch signals: 10 passed, 6 subtests passed
```

### 2026-11-23 腕姿态保持与抽动修复

最新摄像头报告中，右手共 `1039` 帧，但只有约 `381` 帧有有效的绝对掌面姿态；
其余帧 `hand_frame_target=None`。这会让机械臂在姿态 IK 和位置 IK 之间反复
切换，表现为腕部不转或抽动。

现在 `RealtimeArmBridge` 会保留最后一个有效绝对掌面姿态：

- 手部 world 关键点短暂丢失时，姿态目标保持最多 `PALM_HOLD_S=0.5 s`；
- 超时后才退回纯位置模式；
- 恢复手部数据时重新开始保持计时；
- 原有姿态角速度和单帧步长限制继续生效。

同时保留本轮的 Dex 关节低通滤波和 `600 N` 手部电机力，避免手指抖动。

验证：

```text
test_arm_realtime_bridge.py:
192 passed, 18 subtests passed
```

### 2026-11-23 球形 cage 触发距离修复

现场复核发现，H1-2 球形 cage 的实际球心距手掌基座约 `15 cm`，但旧逻辑使用
固定的 `12 cm` 掌心距离作为触发门槛，导致球位于 cage 内部时仍无法进入球形
包络位形。

现在触发距离由 `independent_sphere_cage_pose()` 返回的实际 cage 球心计算：

```text
allowed_distance = ||cage_center|| + 50 mm
```

报告中的 camera 配置同时记录 `sphere_cage_gap_m`，便于复核现场是否真正触发
球形 cage。该改动只决定何时选择真实关节位形，不创建手—球约束或吸附。

验证：

```text
tests.test_task_audit.CameraHandPolicyTests:
23 passed
```

### 2026-11-23 球体碰撞安全壳与双手启动修复

现场反馈手指仍可能穿过可见球面。确定性物理探针显示，当前 H1-2 cage 在重力下
能形成 1-5 个真实手指接触点，但 Bullet 接触求解在负载下会允许约 `4 mm` 的
几何穿透。继续提高摩擦系数不会解决这个问题。

现在 `balltrashcan` 的球保持 `30 mm` 可见半径，同时重建为带 `5 mm` 不可见碰
撞安全壳的球体（碰撞半径 `35 mm`）。这层壳体只参与真实接触，不创建手—球约束
或吸附；其目的是让求解器允许的接触穿透仍发生在可见球面之外。

同时修正两处诊断/启动问题：

- 球形 cage 的“球在掌心附近”判断改为手当前位姿下的实际 cage 球心，不再拿
  手掌基座位置代替抓取中心；
- 双手 Dex 控制入口在导入摄像头坐标模块前显式加载 PyTorch，修复 Windows 上
  `torch/lib/shm.dll` 的 `WinError 127`，该错误会让双手窗口启动后立即退出。

验证：

```text
tests.test_task_audit: 59 passed
tests.test_application_entrypoints: 7 passed
full unittest discovery (with torch preloaded): 669 passed, 5 skipped
dual-hand H1-2 Dex selection: left + right ready
```

### 2026-11-24 球体接触与穿透复测

使用当前 `a4d70b7` 重新执行 H1-2 右手球形 cage 的确定性物理测试，共
`960` 个物理步：

```text
真实接触帧：960/960
最少接触连杆：2
碰撞壳最大穿透：4.104 mm
可见球面最大穿透：0 mm
静置漂移：87.05 mm
```

安全壳测试通过，手指没有进入可见球体；静置漂移仍不合格，说明 cage 尚未形成
稳定的抗重力支撑。随后启动 `balltrashcan` 实时摄像头/鼠标交互窗口做现场复核，
未启用吸附或抓取约束。

### 2026-11-24 掌面朝镜头握拳被误判为食指捏合

现场日志显示用户完整握拳时：

```text
world fist strength = 0.994
image index pinch   = 0.736
selected gesture    = index
```

掌面正对镜头时，拇指和食指在图像空间严重缩短，容易被误判为捏合；世界坐标中的
四指卷曲仍然完整。此前要求 world/image 都判定为 fist，导致真正握拳只持续一帧，
Dex fist 目标只插值到约 `0.36`，所以视觉上只有轻微弯曲。

现在增加有约束的仲裁规则：world 四指 fist 强度 `>= 0.85`，且 image 是
index/middle 捏合时，采用 world fist；图像明确张开时仍会否决 world-only
false fist。报告同时记录 `sphere_cage_triggered` 与
`sphere_ball_gap_mm`，用于区分普通 fist 与球在掌心时的球形 cage。

验证：

```text
NativeHandPinchSignalTests: 9 passed
CameraHandPolicyTests: 24 passed
```

为改善球在掌心时 cage 看起来“只轻微弯曲”的问题，额外搜索了 27 个食指/
无名指/小指卷曲组合。最像握拳的候选把归一化闭手程度从 `0.116` 提高到
`0.575`，前 480 步仍保持真实接触和零可见穿透；但延长到 960 步时球漂移
`145.16 mm`，明显差于现位形的 `87.05 mm`。因此本轮没有替换现 cage：它仍是
接触最稳、但外观不像完整握拳的 H1-2 专用托球位形。

普通握拳已由新增仲裁规则正确识别为 fist；只有球实际位于 cage 附近时，才把
fist 替换为该球形接触位形。

### 2026-11-24 任务窗口复用右手链路驱动双手

此前启动的 `teleoperation robot control` 双手入口使用另一套统一命令管线，与
`task_eval` 已经调好的右手 `CameraPolicy`、`RealtimeArmBridge`、paper IK 和手腕
姿态逻辑不同，因此现场表现不能代表已验收的右手链路。

现在 `task_eval --side both` 直接创建左右两个独立 `CameraPolicy`：

- 两侧共用同一路摄像头帧和同一个 `world hand` 观测，只采集一次；
- 每侧分别运行原来右手使用的 `RealtimeArmBridge`、手腕 `hand_base` 目标、
  jitter filter、每帧 20 度腕关节限制和 paper IK；
- 每侧只合并自己手臂和手指的动作，再统一写回 38 维原生动作；
- `balltrashcan` 场景仍以右手作为抓球侧，左手可同步运动；
- 碰撞增强和任务场景的 `side=both` 处理现在覆盖 24 个手部连杆。

离线双侧回放 `outputs/tmp_probe/frames_hold3.npz`，400 帧结果：

```text
left  bridge valid=213, hand_frame_source=hand_base,
      hand_frame_error=0.39 deg, IK residual=8.25 mm
right bridge valid=353, hand_frame_source=hand_base,
      hand_frame_error=0.22 deg, IK residual=6.80 mm
```

验证：

```text
CameraHandPolicyTests: 26 passed
NativeHandPinchSignalTests: 9 passed
```

### 2026-11-24 真握拳替代球形 cage，垃圾桶左移

现场要求明确握拳行为：球位于掌心时也执行真正的四指握拳，不再自动切换成
拇指—中指/食指的球形 cage。此前 `independent_fist_pose()` 从 index pinch 派生，
因此即使其余三指卷到限位，拇指仍停在食指旁。

H1-2 fist 现改为独立位形：

```text
index/middle/ring/pinky = 1.7 rad（关节上限）
thumb proximal yaw      = 1.2 rad
thumb proximal pitch    = 0 rad
归一化四指闭手程度      = 1.0
拇指—食指最小网格距离   = 约 9 mm
```

`CameraPolicy` 不再用 `independent_sphere_cage_pose()` 替换显式 fist；球形 cage
代码保留为物理诊断工具，但不参与相机握拳控制。

`balltrashcan` 场景中的垃圾桶沿机器人自身左侧（`+y`）移动 `10 cm`，避免挡住
左手工作空间。报告新增 `trashcan_left_shift_m` 和 `grasp_pose=true_fist`。

验证：

```text
test_normalized_dex: 6 passed
CameraHandPolicyTests + balltrashcan scene: 27 passed
explicit-fist contact-stop guard: 2 passed
```

`contact_grip` 的接触停车只保留给食指/中指捏合。显式 fist 不再因为手碰到
垃圾桶、球或桌面而停在半握状态，四指会持续闭合到目标位形。

### 2026-11-24 垃圾桶继续向机器人前方移位

现场复核仍发现左手容易碰到垃圾桶。垃圾桶在原有左移 `10 cm` 的基础上，再沿
机器人正前方（`+x`）移动 `6 cm`：

```text
初始中心约 [0.441, 0.249, ...] -> [0.501, 0.249, ...]
新增 trashcan_forward_shift_m = 0.06
```

新位置仍由桌面 AABB 限制在支撑范围内。选择 `6 cm` 而不是继续大幅前移，是因为
paper IK 探针显示再往前 `10-12 cm` 会把右侧残差从约 `155 mm` 提高到
`231-250 mm`，垃圾桶将更难到达。验证：`balltrashcan` 场景测试通过，球落入
新位置垃圾桶的任务判据仍能触发。

### 2026-11-24 遮挡握拳识别与手势保持

现场从桌下取出并托住小球时，球和桌面遮挡手指，MediaPipe 的 fist 在
`0.1-0.8` 之间跳动；Dex 四指闭手值也多次短暂下降，导致机器人拳形在完整闭合
前被撤销。

调整：

- 四指卷曲 fist 的下四分位门槛从 `0.65` 降到 `0.50`，允许球遮挡造成的轻度
  弯曲损失；
- world fist 覆盖 image 假捏合的强度门槛从 `0.85` 降到 `0.75`；
- world+image fist 一致时，image fist 仍要求 `>=0.65`，图像明确张开时继续否决
  world-only false fist；
- 已确认 fist 后保持 8 个摄像头帧，只要四指 raw closure 仍 `>=0.20`，短暂
  分类掉帧不会切回 index/open；
- Dex 手势日志加入 `camera:left/right` 侧别；
- 显式 fist 继续绕过 contact grip 的接触停车，手指不会因碰到球而停在半握。

验证：

```text
NativeHandPinchSignalTests: 10 passed
CameraHandPolicyTests: 28 passed
```

### 2026-11-24 半握连续映射与双手托球稳定性

现场两只手半握时，机器人会跳到完整拳形。根因是 fist correction 仍把识别结果
当作二值：只要进入 fist，目标强度就取 `max(pinch_strength, raw_closure)`，
半握也容易达到 1.0。

现在 fist correction 改为连续映射：

```text
fist_target = 0.10 + 0.55 * fist_confidence + 0.35 * dex_closure
```

仅当 fist 置信度 `>=0.82`、Dex 闭手 `>=0.12` 时，目标才提升到 `>=0.88`；
例如置信度 `0.50`、Dex 闭手 `0.30` 时目标约 `0.48`，保持半握。掉帧保持期间
会沿用上一次目标强度的 85%，而不是直接拉满。

托球不稳定不是球太重：任务球质量仅 `30 g`。现场日志显示主要是球形物体接触点少、
左右机器人手可能同时挤球，加上手部 600 N 位置电机上限过硬。交互测试改用
`350 N` 手部电机上限，减少完全握拳时的挤球，不改变物体质量、摩擦或吸附规则。

验证：

```text
CameraHandPolicyTests: 29 passed
NativeHandPinchSignalTests: 10 passed
```

### 2026-11-24 手指穿透、无意图收缩和手抖的物理修复

用户现场再次确认球仍会穿过手指，同时两只手准备托球时会出现无意图收缩和抖动。

球体碰撞：

- 可见球半径仍为 `30 mm`；
- 不可见碰撞壳由 `5 mm` 增加到 `12 mm`，碰撞半径变为 `42 mm`；
- 所有手指连杆设置 `ccdSweptSphereRadius=4 mm`、
  `collisionMargin=3 mm`、`jointDamping=0.35`；
- 相机任务启用每物理步 `2` 个子步、`80` 次求解迭代和
  `allowedCcdPenetration=1e-5`。

高速“张开到全部握拳”物理测试 720 步：

```text
碰撞壳最大求解穿透：10.785 mm
12 mm 安全壳扣除后可见球面穿透：0 mm
```

手抖与无意图收缩：

- Dex 目标增加关节死区 `0.008 rad`；
- 无明确手势时每摄像头帧最多变化 `0.125 rad`；
- 明确 pinch/fist 时允许 `0.5 rad/帧`，避免正常动作变迟钝；
- 无手势且 Dex 闭手值 `<0.12` 时，目标拉回开手参考姿态，而不是跟随
  MediaPipe 的微量闭合噪声；
- 手指连杆增加关节阻尼。

验证：

```text
Camera policy + contact reinforcement: 31 passed
dense-contact physics settings: OK
```

### 2026-11-24 摄像头静止帧仍导致机器人移动

现场双手已经保持静止，但摄像头预览里的手节点和肩/肘/腕节点仍持续变化，说明
MediaPipe 原始关键点噪声被当成了控制动作。

本轮在控制链前后同时处理：

- 手臂关键点静止截止频率从 `1.0 Hz` 降到 `0.6 Hz`；
- 速度对滤波带宽的增益从 `8.0` 降到 `3.0`，减少噪声被误判成快速动作；
- 腕姿态静止截止频率从 `0.8 Hz` 降到 `0.5 Hz`；
- Dex 关节目标前增加死区、无手势开手锁定和关节级限速；
- 实时窗口把腕目标死区提高到 `5 mm`。

预览窗口仍显示 MediaPipe **原始**关键点，所以肉眼仍可能看到轻微点抖动；控制端
使用滤波后的目标，两者不再等价。

验证：

```text
tests.test_arm_realtime_bridge (torch preloaded): 192 passed
CameraHandPolicyTests: 30 passed
```

### 2026-11-24 静止关键点门控与握拳确认

进一步对比现场行为后确认：仅做低通仍会把“连续小幅漂移”当作缓慢动作，而且
球遮住手时单帧 fist 可能误触发。

新增：

- `LandmarkStationaryGate` 分别监视 21 点手关键点和肩/肘/腕三点；
- 相对手掌尺度的手点帧间变化 `<=2.2%` 连续 3 帧，冻结上一帧 Dex 手指目标；
- 相对臂长的臂点帧间变化 `<=1.8%` 连续 3 帧，并且手也静止时，冻结上一帧双臂 IK
  输出；
- 只冻结手、不冻结臂或相反的情况仍允许跟随，因此单独拧腕不会被误冻结；
- fist 必须连续 4 帧确认，强 fist（`>=0.85`）也要连续 2 帧；
- 手已经静止且此前不是 fist 时，强度 `<0.90` 的突发 fist 直接抑制，避免球遮挡
  导致误握。

报告新增 `hand_landmark_stationary/motion`、`arm_landmark_stationary/motion`
和 `suppressed_fist`，用于现场区分真实动作与静止噪声。

验证：

```text
CameraHandPolicyTests: 31 passed
test_arm_realtime_bridge (torch preloaded): 192 passed
```

第二轮现场日志显示 2.2% / 1.8% 的静止门控仍被 MediaPipe 的漂移穿过，因此进一步：

- 手部静止阈值提高到 `4.0%` 手掌尺度，连续 3 帧冻结；
- 臂部静止阈值提高到 `2.5%` 臂长尺度，连续 3 帧冻结；
- 只要肩/肘/腕静止，就冻结机械臂笛卡尔位置；手仍在动时继续解算腕姿态；
- fist 四指卷曲入门阈值恢复为 `0.65`，并要求连续 4 帧确认，强 fist 连续 2 帧；
- 静止且此前不是 fist 时，`<0.90` 的突发 fist 继续直接抑制。

验证：

```text
NativeHandPinchSignalTests + CameraHandPolicyTests: 41 passed
```

### 2026-11-25 物体尺寸感知抓取与掌心对准

物理测试确认原“把拇指和食指捏到相碰”的接触目标不适合 60 mm 球：

```text
40-70 mm 指间目标：球在重力下快速滑落
90 mm 指间目标：720 步持续接触，但长时漂移仍较大
```

因此新增物体尺寸感知捏合接口：

- `independent_pinch_pose(..., target_gap_m=...)` 可优化到指定指间距；
- `pinch_pose_center()` 返回两指尖中点作为球心；
- 该接口保留为后续盒子/杯子接触规划基础。

球桶任务使用已验证的 H1-2 接触包络作为任务抓取位形，并增加掌心自动对准：

- 显式 fist 且球在掌心附近时，系统计算球心对应的掌心位姿；
- 机械臂腕目标每摄像头帧最多向该位姿修正 `25 mm`；
- 只在操作者保持握取意图时生效；
- 不创建手—球约束，不改变球质量或吸附。

穿透处理同时调整：

- 球的不可见碰撞壳从 `12 mm` 缩回 `3 mm`，避免碰撞直径膨胀到 `84 mm`；
- 每个物理步检查残余手—球重叠，最多沿分离方向修正 `1.5 mm`；
- 同步移除朝向手部的违法速度，保持球由真实接触和摩擦驱动。

验证与物理压力测试：

```text
object-aware pinch + task audit: 38 passed
3 mm shell + contact correction, 960 steps:
  contact every step, drift 46.7 mm, visible penetration 0 mm
```

### 2026-11-25 逐帧测试遥测

新增 `--camera-telemetry FILE.jsonl`，`side=both` 时自动生成左右手两个文件。
每个摄像头帧记录：

- MediaPipe world/image 手势、selected/stabilized pinch、fist 抑制原因；
- Dex 目标、实际每个手部关节、掌根世界位姿；
- 肩/肘/腕观测、腕目标与实际腕位、IK 状态；
- 球的位置、朝向、线速度、角速度；
- 每个手—球接触连杆、距离和法向力；
- sphere cage 触发、掌心对准、静止门控和失败原因。

球在掌心附近时，任何明确的 fist/index/middle 抓取意图都会提前进入专用接触包络，
不再等手势完全分类成 fist；这样不会先用直线捏合把球顶飞。

验证：

```text
object-aware pinch + CameraHandPolicyTests: 38 passed
```

首次现场遥测只记录到第 1 帧，原因是后续帧的 `last_hand/arm_info` 含有 NumPy
标量，`json.dumps` 抛出的 `TypeError` 被静默捕获。现在遥测使用 NumPy
scalar/array 的 JSON 转换器。2 秒离线回放验证左右手各写入 `40` 帧，不再丢帧。

修复后的现场遥测（右侧 318-347 帧）找到了抓球失败的直接原因：

```text
world fist: 0.78-0.82（连续稳定）
image: 拇指—食指 pinch 1.0
world-fist-over-image-pinch: 正确选择 fist
sphere cage: 已触发
掌心对准: 每帧 25 mm
```

但“手静止且此前不是 fist 时抑制 <0.90 突发 fist”的规则把你的真实握拳连续
压掉，cage 只保持数帧后退回 open/index，手指闭合值停在约 0.18。

现在删除该错误抑制，只保留连续 4 帧确认（强 fist 2 帧），并把 world fist
覆盖图像假捏合的门槛从 `0.75` 降到 `0.70`。这样在球遮挡食指时，world 四指
卷曲仍能连续保持抓取包络。

验证：

```text
NativeHandPinchSignalTests + CameraHandPolicyTests: 42 passed
live telemetry: 左右各 347 帧，确认 cage、接触和掌心对准路径
```

下一次实时遥测捕获到 cage 后接触正在形成时的失败序列：

```text
frame 455-456: world fist 0.769-0.815, cage=True,
               thumb/middle 接触已出现
frame 457-459: selected fist 仍为 0.769, 但 raw Dex closure 过低,
               strong_fist 被撤销，cage=False
frame 460+:   手势切到 image index，接触全部丢失
```

根因是 fist 保持仍依赖 Dex raw closure：MediaPipe 正确识别拳头时，Dex 因球遮挡
没有给出足够闭手值，包络被错误撤销。

修正：

- 已确认 fist 不再要求 Dex raw closure 才能维持；
- fist 置信度 `>=0.80` 时，即使 raw closure 为 0，接触目标也至少为 `0.80`；
- 球在掌心附近时，任何 fist/index/middle 意图都可触发接触包络；
- 包络一旦触发锁定 24 个摄像头帧，短暂分类抖动不会撤销；
- 显式 fist 的保持使用 `max(raw_closure, pinch_strength)`。

验证：

```text
CameraHandPolicyTests + NativeHandPinchSignalTests: 42 passed
```

### 2026-11-25 两点捏合取代三指包络

现场确认 H1-2 三指包络无法封住 60 mm 球，掌心侧仍会漏球。重新测试缩小后的
`3 mm` 碰撞壳、逐物理步接触修正和不同指间目标间距：

```text
55-75 mm：接触很快丢失，球掉落
80 mm：720 步全程接触，至少 2 个接触点，
       漂移 42.5 mm，优于三指 cage 的 46.7 mm
```

球桶任务因此改为拇指—食指两点对夹：

- 目标指间距 `80 mm`，为球保留直径而不是把两指尖捏到相碰；
- 球心取两指尖中点；
- 球在掌心附近且出现明确 fist/index/middle 意图时选择该捏合位形；
- 掌心对准每帧最多修正 `25 mm`；
- 抓取意图保持 24 帧，不因图像空间短暂误分类撤销；
- 不创建手—球约束，球仍完全由物理接触和摩擦带动。

遥测新增 `ball_pinch_triggered` 和 `ball_pinch_gap_mm`，可直接检查是否进入
两点捏合以及当前球心偏差。

验证：

```text
normalized Dex + Camera policy + ball scene: 40 passed
```

现场进一步确认两点捏合仍不适合此任务，决定保留三指抓取，但增大三指闭合幅度。

搜索后在 47 个至少两连杆静态接触的候选里，选出纯三指位形：

```text
thumb proximal yaw = 0.35 rad
index proximal      = 1.25 rad
middle proximal     = 1.30 rad
ring / pinky        = 0.0
thumb pitch         = 0.244 rad
球心（手掌系）      = [-0.0530, -0.1192, -0.0310] m
```

与三指相碰的旧位形相比，食指闭合从 `0.263` 提高到 `1.25 rad`，中指从
`1.104` 提高到 `1.30 rad`。无名指和小指不参与，避免再次形成漏球开口。

接触控制改为：

- 三指主动闭合；
- 首次出现两个不同手部连杆接触球时，立即冻结整只手在实测关节角；
- 不再继续向目标挤压；
- 松开后经释放确认再恢复手指控制。

960 步物理测试：

```text
接触帧：958 / 960
球漂移：8.79 mm
```

验证：

```text
updated three-finger contact hold test: passed
```

进一步按“五指包络”要求搜索后，五根手指同时接触 60 mm 球的位形在 H1-2 上
不稳定。最终采用三点承力 + 五面包围：

```text
thumb yaw = 0.35
index     = 1.25
middle    = 1.30
ring      = 0.80
pinky     = 0.60
thumb pitch = 0.244
```

接触后只冻结拇指、食指、中指；无名指和小指继续合拢形成外包围，但不参与挤压。
960 步测试：

```text
接触帧：958 / 960
球漂移：17.06 mm
```

回归测试同时确认无名指不会被写入接触锁定的目标。

### 2026-11-25 追球距离与抓取意图保持

对 `ball_grasp_fivefinger_20261125_right.jsonl` 的 2336 帧逐帧检查后确认：

```text
ball_pinch_triggered = True
ball_pinch_gap ≈ 99.7-105.5 mm
hand-球中心距 ≈ 200 mm
contact links = 0
```

失败并非手指闭合不到位，而是手指在手掌离球约 20 cm 时已经到达接触目标。
原先掌心对准每帧最多修正 `25 mm`，但摄像头手臂目标在下一帧又会把腕目标拉回，
导致机械手反复悬停在球外；没有接触时，球当然不会被抬起。

本轮将掌心对准单帧最大修正量提高到 `50 mm`，并将球附近确认后的抓取意图保持
从 `24` 帧提高到 `50` 帧，使手指闭合期间持续保留掌心追球目标。该调整仍只移动
真实机械臂并使用真实接触与摩擦，不创建手—球约束、不使用吸附。

验证：

```text
CameraHandPolicyTests: 33 passed
py_compile(task_eval.py): OK
```

现场测试参数尚待下一轮遥测确认。

### 2026-11-25 抓球现场复测与根因

使用 `camera`、`side=both`、真实接触和摩擦运行 `balltrashcan` 300 秒。
结束时正式判据为 `0/1`，遥测共 `1156` 帧：

```text
contact frames: 194
max contact points: 6
max ball z: 1.226 m（桌面高度约 1.147 m）
final ball: [0.589, 0.122, 1.147]
final contacts: 0
```

这次确实把球抬起了约 `79 mm`，但随后接触从 6 点降到 1 点并在空中滑脱。
逐帧发现直接缺陷：球接触发生时，如果掌心对准窗口尚未触发专用包络，
`finger=fist` 会让 `_update_contact_grip()` 直接返回，手指继续向关节端点挤压，
而不是在两指以上真实接触后冻结。也就是说，成功抬起的那一段并没有启用接触保持。

第二个独立缺陷是右臂短暂丢失 Pose landmarks 时，虽然报告了 `held=True`，
`_read_frame()` 仍使用桥接层给出的诊断目标；该目标包含不完整的映射状态，最终漂到
`[2.079, 5.316, 0.511] m`，实际要求的位置误差达到 `5.6 m`。这会让手臂卡死，
也使后续动作失去测试意义。

修正：

- 球任务中出现 `fist/index/middle` 抓取意图时，真实手—球接触可独立启动接触保持，
  不再依赖掌心对准窗口先触发；
- 接触保持仍只冻结实测关节目标，不创建任何手—球约束；
- 手臂目标 `held=True` 或 `valid=False` 时，复用上一帧已接受的腕目标；
- 抓取追球时仍允许在该安全目标基础上做有限掌心对准修正。

新增回归测试覆盖“球在专用对准窗口外、拳头已真实接触”时仍会启动接触保持。

验证：

```text
tests.test_task_audit: 69 passed
py_compile(task_eval.py, test_task_audit.py): OK
```

完整 `unittest discover` 运行 576 项时有 31 项错误，均发生在同一进程重复初始化
Torch、或历史测试引用已移动的 `hand.predictor`；这些错误不来自本轮修改，
本轮改动范围由上述 69 项任务审计测试完整覆盖。

### 2026-11-25 接触保持修复后复测

修复后再次启动 `balltrashcan` 交互窗口，运行上限 240 秒。实际报告：

```text
camera frames: 2692
left valid hand frames: 0
right valid hand frames: 0
ball: [0.362, -0.180, 1.147]（未移动）
robot-object contacts: 0
success: false
```

摄像头窗口当时正对空墙，操作者没有进入画面，左右手始终为 `L=0 R=0`；
校准没有完成，机器人因此一直停在启动保持位。这一轮只验证了“无输入时手臂不会
被错误目标带走”，不能用于评价新的接触保持效果。接触保持修复本身已由 69 项
任务审计测试覆盖。

### 2026-11-25 球附近手臂闪动与错误早冻结

操作者回到镜头后，新一轮现场遥测在球附近记录到明显的腕部闪动：

```text
near-ball frames: 307
hand step median: 9.6 mm
hand step p95: 45.4 mm
hand step max: 136.9 mm
```

同一段遥测显示，旧逻辑在拇指与食指刚接触时就冻结，真正确认三指承托要到下一帧：

```text
frame 432: thumb + index
frame 433: thumb + index + middle
frame 437: 接触全部丢失，球仍停留在桌面高度
```

本轮调整：

- 球抓取意图有效时，不再让摄像头逐帧抖动直接改写腕目标；
- 腕目标保持在上一条已接受命令，只允许受限的球心对准修正跟随球；
- 球冻结条件改为“拇指 + 两根不同手指”，避免两指刚碰到就停止闭合；
- 无名指和小指继续合拢形成外侧包围，但不承担接触锁定目标；
- 五根手指同时接触不作为判据；H1-2 的拇指无法形成人手式对掌笼，
  实际采用三指承托加掌心/外侧物理包围。

验证：

```text
CameraHandPolicyTests: 36 passed
py_compile(task_eval.py, test_task_audit.py): OK
```

### 2026-11-25 目标越界与过早闭手

用户在球附近观察到机械手持续闪动。实时遥测显示真实腕位基本固定：

```text
actual wrist: [0.396, 0.072, 1.222] m
internal target: [1.017 ... 5.268, 1.456, 1.805] m
after pose loss: [3.541, 0.891, 1.531] m
```

根因是越界目标一旦写入 `last_commanded_target`，后续 held 帧会把它当成安全
目标继续复用；追球修正也可能在少量帧内累计到数米。现在增加三层保护：

- 当保存的命令离实测腕位超过 `200 mm` 时，直接恢复到实测腕位；
- 每帧最终腕目标按实测肩点和“上臂 + 前臂”长度截回可达球；
- 追球修正只允许在当前手部帧有效时执行。

第二个现场问题是手掌还在球外约 `85 mm` 时就切换成握球位形，导致中/无名指
先撞球并把球推走。现在分成两步：

```text
球心偏差 <= 180 mm：锁定腕部并追球，但手指保持张开
球心偏差 <= 60 mm：再切换到三指承托位形
```

这仍然只控制真实关节，不创建吸附或手—球固定约束。

### 2026-11-25 闪动修复后的现场验证

重新校准后运行 `grasp_recal_20261125_v8_right.jsonl`，共 `840` 帧。此前
米级漂移没有再出现：

```text
valid hand frames: 433
arm reach-clamped frames: 717
target recovered frames: 2
target-to-actual error median: 95.4 mm
p95: 119.6 mm
max: 127.2 mm
```

越界目标最大只剩 `127 mm`，而修复前会达到数米。实际腕位在末端被可达域
限幅时仍会沿边界移动，说明操作者输入长期要求超出 H1-2 工作空间，而不是
控制器自身随机跳动。该轮最终手位约 `[-0.286, -0.512, 1.362] m`，球在
`[0.544, -0.070, 1.147] m`，两者相距过远，未形成抓取，因此不计任务成功。

下一次现场校准应在机械臂中性位时把右手放在胸前中央，校准完成后只做小幅
短距离移动；若连续出现 `arm_reach_clamped=True`，应先重新居中，而不是继续
向边界推手。

### 2026-11-25 接触穿透与手部电机柔性

对 `grasp_reach_20261125_v5_right.jsonl` 的 296 条接触记录统计：

```text
minimum contact distance: -13.9 mm
penetrating records: 147
maximum normal force: 332.5 N
```

因此“指尖穿球”不是错觉。但同一遥测里，手部逐帧位移反而是：

```text
contact frames: median 6.2 mm, p95 24.4 mm, max 69.0 mm
clear frames:   median 11.3 mm, p95 52.4 mm, max 136.9 mm
```

所以穿模需要修正，但它不是先前大幅晃动的主要来源；主要来源仍是已修复的
腕目标越界。为进一步减少硬挤和残余穿透：

- 手—球已经真实接触后，手指电机力从 `250 N` 降到最多 `120 N`；
- 物理子步从 `2` 提到 `4`，求解迭代从 `80` 提到 `120`；
- CCD 允许穿透降到 `1e-6 m`；
- 每个物理步的残余分离修正上限从 `1.5 mm` 提到 `3 mm`。

仍不创建手—球约束，也不改变可见球半径。

### 2026-11-25 鼠标拖动与桌面高度复核

用户报告小球悬浮且无法拖动。遥测先确认球的物理状态正常：

```text
ball center z: 1.154 m
table top:     1.114 m
ball radius:   0.030 m
linear velocity: near zero
hand contacts: 0
```

中心高度等于桌面加半径，因此球实际上停在桌面上。随后用
`--allow-gui-mouse-picking` 重开窗口，球从
`[0.362, -0.188]` 移动到 `[0.487, -0.095]`，松手后速度归零并保持
`z=1.154 m`，证明鼠标刚体拖动链路有效。

PyBullet 的拖动物体操作是 `Ctrl + 鼠标左键`，不是普通左键；右键用于转视角。
鼠标改变物体后的结果只属于演示，不进入正式成功率。

### 2026-11-25 映射回退，仅保留碰撞修复

现场确认连续几轮对抓取映射的试验改变了原有手/臂操作手感。根据用户要求，
`devtools/task_eval.py` 与 `tests/test_task_audit.py` 已恢复到
`15271df` 的操作映射基线：

- 恢复原来的追球距离和抓取意图保持；
- 恢复原来的手腕跟随与接触冻结条件；
- 不再强制手臂工作空间限幅；
- 不再改变手部电机力；
- 不改动机器人本体名称、URDF、关节映射或 `src/` 下机器人代码。

只保留与机器人—物体穿插相关的物理修复：

```text
numSubSteps: 2 -> 4
numSolverIterations: 80 -> 120
allowedCcdPenetration: 1e-5 -> 1e-6 m
contactBreakingThreshold: 0.02 -> 0.01 m
residual sphere separation cap: 1.5 -> 3 mm
```

小球碰撞壳仍使用已验证的 `3 mm` 外部 padding，没有恢复会导致抓取失败的
`12 mm` 膨胀碰撞直径。

### 2026-11-25 映射恢复后现场复核

恢复原映射后，双臂均完成校准。右腕能正常下降到球的桌面高度，帧 124-135
记录到食指与球接触，接触距离为 `0.00 mm`，没有再次出现先前 `-13.9 mm`
的明显穿透。

该轮后续中，机器人与球没有接触时，球仍从 `z=1.147 m` 被抬到 `1.287 m`，
而机械手已下降到约 `z=0.86 m`。这只能是鼠标拾取改变物体，不能作为机器人
抓取证据。该轮不计任务成功，也不用于评价手部映射。

### 2026-11-25 五指位姿实测、张开释放与遮挡握取

按用户要求，五指角度不再手工指定。使用固定随机种子
`2026112504` 在 H1-2 的真实碰撞模型中搜索 320 个候选
`(6 个独立关节 + 球心偏移)`，并对候选执行 100 个物理步。

最终选取同时在 100/100 步记录到拇指、食指、中指、无名指、小指接触的位姿：

```text
pose = [1.188739, 1.022305, 0.865083,
        1.584212, 1.472319, 0.309204]
ball center in hand frame =
        [-0.050285, -0.134736, -0.004541] m
contacts: thumb/index/middle/ring/pinky
contact steps: 100/100
```

另两个现场问题的修正：

- 物理手掌张开且 Dex 原始闭合度 `<= 0.15` 时，连续两帧就取消抓取意图保持；
- `contact_grip_active` 收到该释放意图后立即清除，不再等待长释放窗口；
- 球遮住分类器导致 `pinch=None` 时，只要 Dex 原始闭合度 `>= 0.35`，
  仍会请求球抓取，不再要求手稍微偏移后才响应。

这些修改只影响球任务的手势释放/触发和实测抓取位姿，不改变手臂或手部的基础映射。

现场复核 `cage_measured_20261125_v12_right.jsonl`：

- 帧 749-750 实际同时记录到五根手指的 5-6 个接触点；
- 球仍在桌面 `z≈1.147 m`，机械手随后抬到约 `z=1.22 m`，接触在下一帧断开；
- 帧 751 起明确张开手后，`grasp_release_requested` 连续为真，实际手部关节总和
  从约 `12.1 rad` 降到 `2.1 rad`，说明张开释放已修正；
- 后续重新握拳时球已不在抓取区，没有再次形成稳定承托。

结论：五指同时接触已实现，但该位姿仍未形成可靠的抗重力底部支撑。不能把
“五指接触”记录为抓取成功。

### 2026-11-25 五指闭合时序修正

进一步把“抓取过程”本身和“基础映射”分开。球任务不再在拇指加一根手指刚接触时
冻结，而是要求五个指组全部出现接触后才进入锁定：

```text
thumb + index + middle + ring + pinky
```

锁定后：

- 冻结全部 12 个手部关节，而不是只冻结拇指/食指/中指；
- 保持锁定时的腕位 8 个摄像头帧；
- 保持掌面姿态不变，等待接触稳定；
- 8 帧后才恢复操作者的抬腕输入。

张开手仍然会立即清除锁定和稳定窗口。该时序只作用于球任务；普通手臂映射、
预抓取姿态和其他物体的抓取逻辑保持原样。

### 2026-11-25 五指接触后的低速抬升

现场遥测 `fivefinger_sequence_20261125_v14_right.jsonl` 显示，帧 420-430
已经出现 5-8 个接触点，球仍在桌面高度 `1.15 m`，手部姿态稳定在 `1.18-1.19 m`。
稳定窗口结束后，帧 431 的腕高直接跳到 `1.23 m`，接触随即全部消失。

因此增加球抓取专用低速抬升阶段：

- 五指全部接触后先保持 8 帧；
- 从球刚离桌到上升不超过 `30 mm` 的阶段，腕目标每个摄像头帧最多移动 `4 mm`；
- 超过该高度后恢复正常腕部跟随速度；
- 张开手仍然立即取消低速阶段。

该限制只作用于已经形成五指接触的球，不改变空手移动、预抓取和其他任务速度。

### 2026-11-25 H1-2 小指侧摆自由度检查

检查 H1-2 右手 URDF 的全部手指关节后确认：

```text
R_index_proximal/intermediate  axis=(0, 0, 1)
R_middle_proximal/intermediate axis=(0, 0, 1)
R_ring_proximal/intermediate   axis=(0, 0, 1)
R_pinky_proximal/intermediate  axis=(0, 0, 1)
R_thumb_proximal_yaw           axis=(0, 0, -1)
R_thumb_proximal_pitch         axis=(0, 0, 1)
```

四根非拇指手指都只有同轴屈伸自由度，没有横向侧摆关节。因此小指无法在
现有关节约束下“从侧边横向靠向拇指”。通过软件继续增大手指角不能改变小指与
无名指、中指、食指的横向相对位置，只能改变各手指的弯曲深度。

当前能够验证的是五指在特定掌内球心与腕向下同时接触；视觉上的三指承力来自
拇指对掌能力不足，以及不同手指接触先后。若要求人手式五面对掌，必须修改手部
URDF/硬件自由度，不能仅靠重定向参数实现。

按“小指关节侧挡而非指尖”的要求，球五指锁定条件进一步收紧：

```text
拇指 + 食指 + 中指 + 无名指 + 小指全部接触
且
至少一个 ring/pinky proximal 或 intermediate 连杆接触
```

因此只有小指尖轻碰不会触发抓取锁定；`R_pinky_intermediate`（中间关节侧挡）
是有效接触，`R_pinky_distal` 单独接触则不算侧墙。该判定不增加关节自由度，
也不要求小指横向对掌。

`knuckle_sidewall_20261125_v16_right.jsonl` 帧 292-299 进一步发现：五指侧挡
刚形成时，实际关节仍明显没有闭合到实测目标。例如目标/实际为：

```text
拇指偏航: 1.189 / 0.622 rad
环指近端: 1.540 / 1.046 rad
小指近端: 1.458 / 1.257 rad
```

根因是旧的球接触锁定在第一次五指浅接触时冻结了实际关节，后续闭合被阻止。
现在球任务在形成“五指 + 无名指/小指关节侧挡”后不再冻结手指，而是继续驱动到
实测五指目标位姿；只冻结腕位 8 帧并进入低速抬升。接触保持状态仍用于记录和
张开释放，但不再覆盖手指目标。

### 2026-11-25 五指抓取资料与连续碰撞面

用户提供的 CNKI 原版阅读链接只返回需要登录/JavaScript 阅读器的页面，无法直接
取得正文。改用开放论文核对抓取判据：

- UniFucGrasp（RA-L 2025）：每个接触点按摩擦系数构造摩擦锥，六条边方向生成
  接触力旋量 `wrench=[f; p x f]`，再用这些旋量的凸包是否包含原点判断力闭合；
- TaskDexGrasp：用 Grasp Wrench Space 与 Task Wrench Space 判断抓取是否能
  承受任务所需外力；
- RealDex：强调接触后的连续抓取动作，而不是只匹配一个静态手型。

对应链接：

```text
https://arxiv.org/abs/2508.03339
https://arxiv.org/abs/2309.13586
https://arxiv.org/abs/2402.13853
```

现场“三指之间漏球”还与手指连杆的离散碰撞面有关，因此将手指碰撞设置从
`collisionMargin=3 mm / CCD=4 mm` 提高到
`collisionMargin=6 mm / CCD=8 mm`。这只是不可见碰撞壳，不改变 URDF、可见
几何、关节角或手臂映射。

进一步加入 UniFucGrasp 式力闭合检查。对每个有效正压力接触点：

```text
摩擦锥半角 = atan(mu)
六个摩擦锥边方向 -> force
wrench = [force; ((contact_position - ball_center) x force) / 0.03 m]
```

随后用线性规划检查这些六维 wrench 的非负凸锥是否包含原点。只有通过力闭合
检查，五指包络才允许进入腕部稳定和低速抬升；单纯接触点数量不再代表可抓取。

### 2026-11-25 逐指接触停止与假手势过滤

现场确认“没有握拳但机器人先闭合”来自图像空间的假 `index` 捏合：实际 Dex
闭合度只有约 `0.23`。球任务现在要求图像单独检测的食指/中指捏合至少达到
`0.30` 的真实手指闭合度，否则不进入抓取；世界坐标确认的捏合不受影响。

球闭合过程也改为逐指接触停止：

- 每根手指一旦对球产生实际正压力，就冻结该手指当前关节；
- 尚未接触的手指继续闭合；
- 小指或无名指关节形成侧挡、五指组齐全且力闭合通过后，才进入腕部稳定和抬升；
- 不再让三根先接触的手指继续压球，等待另外两指。

### 2026-11-25 限力预紧、力闭合符号与承重位姿复核

用户反馈“逐指一碰就冻结”会过松，且三指先接触后继续硬挤会把球弹飞。因此不再采用
“碰到即冻结”或继续用大电机力硬顶，而是改成接触后的限力阻抗预紧：

```text
未接触：向操作者闭合目标缓慢靠近
低力接触：每步再闭合一个很小的增量
目标力带：保持当前关节目标
高力接触：向张开方向小步回退
```

球的每个指组使用目标法向力 `3 N`、上限 `6 N`；球抓取阶段手指电机力上限为
`20 N`。接触后的关节目标会持续根据实测法向力调整，不再冻结。

同时修正了力闭合诊断中的法向符号。PyBullet 的 `contactNormalOnB` 从物体指向
机械手，作用在球上的手部接触力应取其反方向；之前直接使用原法向，会把真实包围
误判为无力闭合。

查阅并对照了以下工作：

- UniFucGrasp 的六方向摩擦锥与六维 wrench 凸锥判据：
  `https://arxiv.org/abs/2508.03339`
- TaskDexGrasp 的任务力空间判据：
  `https://arxiv.org/abs/2309.13586`
- RealDex 的连续接触抓取动作：
  `https://arxiv.org/abs/2402.13853`

用户提供的 CNKI 阅读链接仍只返回需要登录/JavaScript 阅读器的 HTML，无法直接取得
正文；上述开放论文用于核对摩擦锥和连续接触控制，不把任何抓取约束或吸附加入仿真。

进一步复盘 H1-2 模型发现 URDF 的手指导轨没有惯性块，PyBullet 因此把每个手指
连杆默认为 `1 kg`，整只手的碰撞动力学远重于真实的几十克手指。这会在球只有
`0.03 kg` 时产生数百到数千牛的接触冲量。现在仅在 H1-2 的球任务运行期把手指
碰撞连杆质量校准为 `0.03 kg`；不改关节名、关节限位、动作映射、可见几何或
URDF 文件。

用固定机器人、开启重力和真实摩擦做了 `4 x 80` 个候选搜索。最终位姿与掌内球心为：

```text
pose = [1.251770, 1.103450, 0.955700,
        1.418860, 1.467590, 0.203380]
ball center in hand frame =
        [-0.037160, -0.115870, 0.018710] m
```

端到端物理预跑使用上述限力预紧，不使用手—球约束、吸附或鼠标拖动：

```text
contact frames: 719 / 720
friction-cone force-closure frames: 718 / 720
wrist lift: 27.4 mm
ball lift:  17.2 mm
```

先前的“整体旋转机器人底座并每帧向上平移底座”方案已明确判定为无效实验，未恢复。
当前候选仍需现场摄像头复核球是否能稳定抬升并真正进入垃圾桶；在正式判据成立前
不计任务成功。

### 2026-11-26 现场滑移复盘与操作者手型恢复

对 `contact_preload_20261126_v25_right.jsonl` 的 1208 帧现场数据复核后发现，
抓不起来不只是“力太大/太小”：

```text
有五指接触并进入力闭合的区间：
  帧 267-273
  帧 1124-1162
接触切向力 / 法向力：
  p50 = 0.245
  p95 = 1.000
  max = 1.000
最大单点法向力：
  ≈ 394 N
```

也就是说，接触经常已经到达摩擦极限并在滑动，单纯增加法向力会制造更大的碰撞
冲量，单纯减小法向力又会立刻失去支撑。

另一个直接缺陷是：球的五指导引位姿会在接近球时覆盖操作者自己的 Dex 手型。
现场遥测里操作者是 `fist`，但 `pinch_correction_gesture=index` 且
`pinch_correction_alpha≈0.98`，说明手型几乎完全被固定位姿替换。这正是这一轮
“没有之前五个手指一起握的效果好”的原因，也会在接触瞬间产生额外关节位移。

本轮按以下文献调整：

- TacDexGrasp（`https://arxiv.org/abs/2603.07040`）：
  - 用每个接触的 `sqrt(f_t1² + f_t2²) / f_n` 作为滑移前兆；
  - 法向力下界由测得的切向力决定，而不是固定挤压力；
  - 只继续闭合尚未接触的手指；
  - 先建立稳定抓取，再用温和抬升阶段运动。
- Adaptive Grasping Force Tracking
  （`https://arxiv.org/abs/2412.02335`）：
  - 对非理想接触使用有界、连续的实际力跟踪，避免突然改变抓取力；
  - 不直接用固定刚度反推目标位移。

实现变化：

- 球任务不再用固定五指位姿覆盖操作者的 Dex 手型，保留原来的手部映射手感；
- 修正 PyBullet 接触元组的使用错误：`contact[10]` 和 `contact[12]` 是切向力，
  不是摩擦系数；力闭合统一使用保守的 `μ=0.75`；
- 每根手指的法向力目标由实测切向力计算：

  ```text
  desired_normal =
      clamp(max(1.5 N, tangential / (0.78 * 0.75)),
            1.5 N, 6.0 N)
  ```

- 只有连续 3 个摄像头帧满足“五指有正压力 + 力闭合 + 滑动裕量合格”才进入抓取；
- 进入抓取后先保持 16 帧建立预紧力，再以每帧 `1 mm` 缓慢抬升；
- 一旦力闭合或滑动裕量失效，腕部立即停住并继续调整手指预紧，不再边滑边抬；
- 遥测增加每根手指的切向力、滑动比、闭合连续帧和抬升许可状态。

此前另一个离线对比实验得到：

```text
固定关节目标：球抬 56.6 mm，最大法向力 1198.3 N
旧限力伺服：  球抬 43.7 mm，最大法向力 1130.6 N
```

旧伺服虽降低了平均挤压力，但仍允许在滑动比达到 `1.0` 时持续抬升。本轮把
“滑动比”和“闭合连续帧”作为腕部运动的硬门控，避免继续用碰撞冲量碰运气。

验证：

```text
py_compile: OK
tests.test_task_audit: 79 passed
```

### 2026-11-26 无名指/小指侧墙补偿

恢复操作者原始 Dex 手型后的现场试验（`contact_preload_20261126_v26_right.jsonl`）
表明，原手型本身无法保证无名指和小指同时形成侧墙：

```text
接触帧：149 / 803
有接触的连杆：
  ring intermediate  75 帧
  middle intermediate 61 帧
  pinky intermediate  57 帧
  thumb proximal      57 帧
  index intermediate  52 帧
最大滑动比：1.0
球高始终约 1.147 m
```

当拇指、食指和中指先接触时，无名指或小指经常还没有闭合到球侧面，于是球可以从
掌侧空位漏出。这里没有再次覆盖整只手，而是采用 TacDexGrasp 的渐近闭合规则：

```text
拇指/食指/中指/掌腕：
    保持操作者 Dex 映射 + 接触力伺服

无名指/小指：
    若尚未接触球，则只在该指组上补到实测五指侧墙位形
    一旦接触，立即转为同样的切向/法向力闭环
```

侧墙补偿值取自已经验证过五指接触的
`MEASURED_BALL_CAGE_POSE`，且只提高闭合目标，不降低操作者当前要求。补偿状态
写入遥测 `ball_sidewall_assist`，可以逐帧检查是哪根手指在补侧墙。

回归测试：

```text
CameraHandPolicyTests: 43 passed
```

### 2026-11-26 拇指对掌与全指缺口补偿

下一轮现场反馈指出：拇指虽然碰到了球，但接触点仍靠近虎口，球会从拇指一侧
漏出。仅用“拇指任一连杆有接触”不能代表有效对掌，因此新增：

```text
有效拇指接触 = thumb_distal 或 thumb_intermediate
thumb_proximal（虎口/近端）单独接触不算对掌
```

球抓取意图强且至少一个指组已经接触后：

- 对尚未有效接触的拇指，用已实测五指位形只补该指组；
- 对尚未接触的无名指、小指，继续补侧墙；
- 已经有效接触的拇指、食指、中指仍保持操作者 Dex 手指动作和力伺服；
- 全部策略在一个接触周期内逐帧执行，不瞬间替换整只手。

遥测新增：

```text
ball_sidewall_assist
ball_enclosure_assist
```

其中 `ball_enclosure_assist` 会列出当前正在补位的拇指/食指/中指/无名指/小指；
`ball_sidewall_assist` 只记录无名指和小指侧墙。

验证：

```text
CameraHandPolicyTests: 44 passed
tests.test_task_audit: 80 passed
```

### 2026-11-26 接触捕获阶段：先稳住腕位再补手指

`contact_preload_20261126_v29_right.jsonl` 共 824 帧，其中 171 帧有球接触，
拇指远端、无名指中间关节、小指中间关节都曾接触过，但：

```text
力闭合帧：0
滑动裕量合格帧：27
缺口补偿帧：65
最大接触点：9
最大球高：1.201 m（没有持续承托）
```

这说明补偿目标本身能够碰到球，但操作者手腕仍在不断移动，球与掌心相对位置持续
变化，几个本应补位的手指无法在同一时刻形成有效接触。因此在接触建立阶段增加
“捕获窗口”：

```text
同一帧检测到至少 2 个球接触点
    -> 保持当前腕位 12 个摄像头帧
    -> 拇指/无名指/小指完成对掌和侧墙补偿
    -> 五指力闭合后进入 16 帧预紧与 1 mm/帧抬升
    -> 12 帧内仍未闭合则恢复操作者腕位
```

捕获期间仍允许手指关节闭合，但不再用球心追随手腕移动，避免“每帧追一下、
刚碰到又滑走”。遥测新增 `ball_capture_frames_remaining`。

### 2026-11-26 拇指运动学扫描与真正对掌位

现场反馈“拇指仍然靠近虎口”。对 H1-2 模型固定其余四指，只扫描拇指
`yaw`/`pitch` 并计算 `R_thumb_distal` 相对掌内球心的位置：

```text
原五指位姿拇指：yaw≈1.25, pitch≈0.20
    指腹仍在虎口附近，常见接触是 thumb_proximal

候选对掌位：yaw=1.10, pitch=0.50
    thumb_distal 到球心约 42.1 mm
    与食指/中指平均距离约 36 mm
```

从已经稳定的五指接触出发，只把拇指目标改到 `yaw=1.10, pitch=0.50`，
保持 180 步后：

```text
thumb:  359 contact steps
index:  180
middle: 186
ring:   180
pinky:  184
```

其中 `R_thumb_distal` 在 179/180 步接触，说明拇指指腹已经跨向其余手指一侧，
不是只靠虎口近端顶球。因此拇指补偿目标改为：

```text
yaw   = 1.10
pitch = 0.50
```

并规定实际拇指至少达到 `yaw>=1.00, pitch>=0.43`、且由
`thumb_distal/thumb_intermediate` 接触球，才允许进入力闭合与抬升。

现场复核进一步确认：即使捕获窗口生效，拇指仍会在碰到球后被普通“力带内保持”
规则冻结。遥测中拇指实际只到：

```text
yaw   ≈ 0.68
pitch ≈ 0.46
```

随后退回，因此拇指没有走完对掌动作。现在把拇指对掌作为接触前的姿态预备：

```text
球附近 + 抓取意图
    -> 先把拇指 yaw/pitch 连续转到对掌目标
    -> 此阶段不因 thumb_proximal 碰球而停止
    -> 达到对掌角后，才交给切向/法向力伺服
```

这样不会再发生“拇指刚在虎口碰到球、目标就被冻结”的情况。

### 2026-11-26 掌心对准门控与迟到的完整包络

对 `contact_preload_20261126_v35_right.jsonl` 计算“球心相对于预设掌内抓取中心”
的误差后发现，多指接触发生时球仍偏离抓取中心：

```text
典型误差：54-132 mm
最接近的一次：约 22 mm
```

这意味着两个手指已经碰到球时，球实际还没进入五指包络的中心，此时冻结腕位只会
把错误相对位置固定下来。因此：

- 只有球心进入预设掌内中心 `15 mm` 内，才启动 12 帧捕获；
- 捕获前继续做限速对准，每摄像头帧最多移动 `5 mm`；
- 捕获窗口内，所有尚未完成包络的手指都渐近转向已验证五指位形；
- 已经对齐并进入捕获后，才允许力伺服、稳定和抬升。

这相当于恢复此前“完整包络”的装配阶段，但把触发时机从“一碰到就切换”改成
“球进入掌心抓取区后才切换”。

### 2026-11-26 张手接近阶段的掌心预对准

`contact_preload_20261126_v36_right.jsonl` 中，第一次接触发生在手掌中心仍落后
球约 `10–13 cm` 的时候。例如帧 1201-1205：

```text
球 x：0.498 -> 0.513 m
手基座 x：0.373 -> 0.407 m
掌心抓取对准尚未启动
```

此时虽然手指伸到了球的外侧，但真正接触球的是手指近侧，弯曲手指会把球继续
推向前方。旧逻辑只在已经识别到抓取手势后才开始掌内对准，触发得太晚。

现在球任务在张手接近阶段就启用掌心预对准：

```text
手部有效 + 球距离目标掌心中心 <= 250 mm
    -> 每帧最多修正 5 mm
    -> 球进入掌心 15 mm 捕获区
    -> 再开始收指和完整包络
```

张开释放意图会立即关闭该预对准，避免影响有意把手移开。

远端现场复核 `contact_preload_20261126_v37_right.jsonl` 显示，三指接触后球仍在
继续向外滚。帧 498-507 的过程为：

```text
掌内对准误差：约 38 mm -> 74 mm
同时持续收指
帧 508 球获得速度并脱离所有手指
```

原因是指尖碰到球后，掌心尚未对准，但手指仍继续闭合；三指从同一侧挤压球，
无名指和小指没有形成对侧阻挡，球便从空口滚出。

现在增加“掌内对齐前的接触暂停”：

```text
已有多指接触 + 球心不在掌心 15 mm 内
    -> 冻结当前全部手部关节目标
    -> 只允许腕部每帧最多 5 mm 向掌心目标对准
    -> 球进入 15 mm 后，解除冻结并执行完整五指包络
```

接触暂停只作用于球任务，并记录在
`ball_pending_center_hold` 遥测字段中。

复测发现把“冻结全部手指”和“对准腕部”绑定后，三指一碰到球就停住，形成的是
三根平行筷子，而不是继续包住球的下方。现改为：

- 接触暂停只冻结腕部跟随和球心对准；
- 手指目标不冻结；
- 已接触手指继续力伺服，低于目标力继续收，超过 6 N 回退；
- 未接触的拇指、无名指、小指继续转向五指包络目标；
- 只要球仍接触，事件会刷新对准窗口，不会因为接触点短暂跳动而立刻恢复全速。

### 2026-11-26 近球腕目标限速

`contact_preload_20261126_v39_right.jsonl` 的 1370 帧统计显示：

```text
全部帧腕目标步长 p95：46.7 mm
球附近但未接触帧 p95：39.8 mm
实际腕位步长 p95：31.8 mm
真正接触帧实际腕位步长 p95：12.1 mm
```

因此“靠近球微调时抖”主要来自摄像头腕目标本身，而不是手指接触求解。
现在球距离掌心抓取区 `25 cm` 内时，腕目标相对上一帧最多移动 `4 mm`
（约 80 mm/s）；离开该区域后恢复正常的整体速度。该限制只作用于
`balltrashcan` 球任务，不改变其他任务或手臂映射。

## 2026-11-27 球捕获锁存、鼠标演示与初始球位

### 根因

- `CameraPolicy._update_contact_grip()` 在每帧球任务开始时把
  `_ball_capture_until_frame` 和 `_ball_center_hold_until_frame` 清零。
  即使某帧锁存成功，下一次调用也会立即失效。
- 旧捕获门同时要求“至少两个接触”和“掌内中心误差 `<= 15 mm`”。
  `contact_preload_20261127_v49_right.jsonl` 在误差 `14.08 mm` 时只有一个
  接触，所以没有触发捕获。
- 旧捕获只保持腕部位置，不保持掌向；同时短暂失去球距离候选会被
  `explicit fist without ball` 分支提前清掉捕获。
- v52 现场记录 `602` 帧、`120.04 s`，约 `5.02 FPS`。Dex 求解均值仅
  `6.08 ms`，不是低帧率主因。腕目标单帧步长 p50/p95 为
  `5.02 / 39.79 mm`，实际腕位为 `4.71 / 34.46 mm`。

### 修改

- 只改 `devtools/task_eval.py` 的球任务状态机和既有测试，不改手臂/手部映射。
- 掌内中心进入 `15 mm` 即锁存；`60 mm` 内也可先进入
  捕获，再由腕部闭环把球收回到 `15 mm`，不再要求当帧已有两个接触。
- 锁存窗口为 `90` 个摄像头帧；显式张开手仍立即释放，力闭合确认后退出捕获，
  进入原有预紧与抬升。
- 捕获期间保持掌向，腕部只做限速的掌心中心闭环；球与球的接触、摩擦、质量
  和成功判据不变。
- 捕获锁存期间不再因短暂 `ball_three_finger=false` 被
  `explicit fist without ball` 分支清除。
- 新增 `--camera-width` / `--camera-height`，用于 CPU 帧率对比；默认仍为
  `640x480`。
- `balltrashcan` 相机初始球心到桌面近边的安全距离从 `60 mm` 增至 `120 mm`。
- 鼠标拖动保留在显式演示档：
  `--allow-gui-mouse-picking`。该档小球保持动态，报告写
  `gui_mouse_picking_enabled=true` / `gui_mouse_picking_mode=always`，
  不能计入正式成功率。正式测试不传此开关。

### 验证

改前：

```text
pytest tests/test_task_audit.py -q
80 passed, 5 subtests passed
```

改后：

```text
pytest tests/test_task_audit.py -q
88 passed, 5 subtests passed

check_gbk_safe.py --strict
[OK]
```

全量测试使用 E 盘隔离环境：

```text
E:\cache\envs\teleop-pin\python.exe -m pytest tests -q
692 passed, 5 skipped, 549 subtests passed
5 subfailures (RobotRecording 子进程握手；与本次改动无关)
```

原 `E:\python3.11.7` 全量测试的第一处阻塞是缺少 Pinocchio：

```text
ModuleNotFoundError: No module named 'pinocchio'
```

已在 E 盘建立 conda-forge 隔离环境：

```text
E:\cache\envs\teleop-pin
pinocchio 4.1.0
```

并通过以下路径复用现有依赖：

```text
F:\simulation_platform\src
F:\simulation_platform\lib
E:\cache\teleop-pin-path
E:\python3.11.7\Lib\site-packages
```

### 现场遥测

- `ball_capture_latch_20261127_v51_right.jsonl`
  - `646` 帧；掌内误差最小 `31.60 mm`，因此没有触发捕获。
  - 接触帧 `157`，最大 `7` 个接触点；成功 `false`。
  - 结论是未进入 15 mm 门，不能用这轮评价锁存效果。
- `ball_capture_latch_20261127_v52_right.jsonl`
  - `602` 帧；约 `5.02 FPS`；手部有效 `461` 帧。
  - 第一轮在 `14.5 mm / 3 接触` 锁存，第二轮在 `14.0 mm / 1 接触` 锁存，
    证明“单接触可锁存”已生效。
  - 两轮力闭合均为 `0` 帧，任务成功 `false`。
  - `grasp_assist=false`、`gui_mouse_picking_enabled=false`。
  - 第一轮捕获内腕目标漂移 `7.46 mm`；旧代码随后被
    `explicit fist without ball` 取消。捕获保持修复在本轮之后完成。
- `ball_capture_latch_20261127_v54_right.jsonl`
  - `480x360`、`480` 帧、`86 s`，约 `5.58 FPS`。
  - 相比 `640x480` 的 `5.02 FPS` 只提升约 `11%`，未解决低帧率主因。
  - 未触发捕获，任务成功 `false`。
- `ball_mouse_demo_20261127_v55_right.jsonl`
  - 明确传入 `--allow-gui-mouse-picking`；报告记录
    `gui_mouse_picking_enabled=true`、`gui_mouse_picking_mode=always`。
  - 初始球心为 `[0.402, -0.188, 1.144] m`；当时安全距离为 `100 mm`，
    后续已增至 `120 mm`。
  - `1040` 帧 / `180.22 s`，约 `5.78 FPS`；手部有效 `523` 帧。
  - 掌内误差最小 `22.64 mm`，仍未进入 15 mm 门；任务成功 `false`。
  - 该轮只证明鼠标演示档和初始球位已生效，不能作为正式成功率。
- `ball_capture_force_v56_20261127_right.jsonl`
  - 初始球心已到 `[0.422, -0.188, 1.144] m`，距桌边 `120 mm`。
  - 掌内误差最小 `27.38 mm`，旧 15 mm 门未触发；接触帧 `58`，最大
    `5` 个接触点，力闭合 `0` 帧。
  - 运行中手动关闭 GUI，没有最终 JSON；不计成功或失败样本。
- `ball_thumb_first_v58_20261127_right.jsonl`
  - 在 `29.7 mm / 2 接触` 进入新的接触捕获门。
  - 帧 405 拇指达到 `yaw=1.164 / pitch=0.607`，并由
    `thumb_intermediate` 真实接触，说明拇指已从虎口跨到指腹对掌。
  - 帧 407 因接触微调回到 `yaw=0.981`，旧门当帧关闭，随后拇指接触丢失。
    这证明剩余根因是门控阈值抖动，不是拇指完全没有对掌。
  - 这是用户在发现问题后主动停止前的 **partial trial**：JSONL 已 flush
    `722` 帧、捕获 `14` 帧、力闭合仅 `1` 帧；没有最终 JSON，不能计成功或失败样本。

### 拇指先行与接触抖动修复

- 捕获后先锁存拇指对掌：其他四指保持，只驱动拇指到实测
  `yaw=1.10 / pitch=0.50` 位姿。
- 只有 `thumb_distal/intermediate` 接触且实际姿态达标后，才放行其余四指。
- 对掌门开启后在当前捕获周期内保持锁存，不因 yaw 在 `0.98-1.0`
  附近受接触力微调而反复关闭。
- 球接触电机上限从 `20 N` 降到 `6 N`；未接触指组使用正常接近步长，
  已接触指组才进入切向/法向力伺服。
- 接触力在接触短暂消失时按 `0.82` 系数衰减，不再瞬间归零后重新闭合。
- 球接触伺服从每个 `240 Hz` 物理步更新改为每 `3` 个物理步更新，
  `contact_servo` 回退步由 `0.004` 降到 `0.002 rad`。
- 这些修改只为消除接触边沿振荡；最终五指力闭合、滑动裕量和抬升门控未放宽。

现场反馈“三指从外侧碰到球后抖动”与代码行为一致：瞬时接触力常报数百牛，
原控制器在 `继续闭合 / 回退` 之间频繁切换。新参数先经过单元测试；由于后续
摄像头设备在启动时读取失败，尚未取得这一版完整现场 trial。

### 拇指对掌锁存与粉指独侧墙（按最新现场要求）

`ball_mouse_always_v62_20261127_right.jsonl` 是带鼠标的 partial trial，共
`666` 帧。捕获窗口持续 `51` 帧，掌内误差最小 `12.48 mm`，但
`ball_thumb_gate_open` 只有 `2` 帧，力闭合 `0` 帧。定位到两个直接问题：

1. 球任务的每帧瞬态初始化仍把 `_ball_thumb_gate_open` 清零，导致对掌门
   刚建立就失效。
2. 操作者 `fist` 给出的拇指目标大于实测接触位姿，代码取
   `max(operator, cage)` 后实际下发到 `yaw≈1.29 / pitch≈0.97`，而验证过的
   对掌位是 `1.10 / 0.50`；结果 yaw 到位时 pitch 被压回，pitch 到位时 yaw
   又偏开。

处理：

- 移除每帧对拇指门的清零；只在释放、显式拳头离开球任务或捕获最终结束时清掉。
- 捕获期间对拇指使用实测对掌位姿作为精确目标，不再被操作者更大的关节目标覆盖。
- 四指仍等到拇指指腹接触且姿态达标后才放开闭合。

最新分工固定为：

```text
抓取手指：thumb + index + middle + ring
唯一侧挡：pinky proximal / intermediate
```

`ring` 不再计入侧墙，只参与抓取和力闭合。最终判据仍要求五指都真实接触，
粉指近端或中间关节形成侧挡，并通过摩擦锥 wrench 力闭合。

`ball_thumb_latched_v63_20261127_right.jsonl` 是另一次 partial trial：
`605` 帧，捕获窗口恰好 `90` 帧，但拇指门 `0` 帧。该轮在修复前运行，
用于确认“如果对掌姿态没有同时满足，系统仍不会放开四指或误抬升”。

`ball_pinky_grasp_v64_20261127_right.jsonl` 为鼠标始终开启的 partial trial：

```text
帧数              590
捕获起点          210, 461
捕获帧            100
拇指门帧          4
力闭合帧          0
接触帧            70
最大接触点        6
最小掌内误差      11.91 mm
最终球位          [0.338, -0.021, 1.147] m
```

该轮又定位到一个门控缺陷：捕获计时仍在，但手部手势或球距离候选短暂丢失时，
`ball_three_finger` 会变为 false，`_update_contact_grip()` 直接返回，导致此后
仍执行操作者手型，拇指目标冻结在 `yaw≈0.77`。现在捕获窗口本身视为持续抓取
意图；只有显式释放会退出，持握期间即使分类短时丢失也继续执行接触闭环。

本轮同时确认最终分工已改为：

```text
拇指、食指、中指、无名指负责抓取
小指 proximal/intermediate 是唯一侧挡
```

`R_ring_*` 不再加入 `ball_sidewall_assist`，也不能代替小指满足侧挡条件。

### 主抓取三指与接触制动（按最新手型要求）

最新现场要求改为：

```text
主抓取：thumb + index + middle
辅助：ring 只做约 25% 的低幅屈曲，不强制挤球
侧挡：pinky proximal/intermediate
```

对应实现：

- 无名指目标不再取完整五指包络，而取实测包络最大值的 `0.25`；电机上限
  `2 N`。
- 小指侧挡电机上限 `3 N`，仍要求 proximal 或 intermediate 接触。
- 拇指/食指/中指保持 `6 N` 上限。
- 最终力闭合至少要求 `thumb/index/middle/pinky` 四组真实接触；ring
  可选接触但不作为硬门控。
- 第一次真实接触时，命令目标立即回收到该关节实测角，并保持
  `8` 个接触伺服周期，避免继续向球内顶；随后才允许小幅力伺服。
- 捕获窗口本身视为持续抓取意图，不再因手部手势短时丢失而跳过接触闭环。

相关测试：

```text
pytest tests/test_task_audit.py -q -k "thumb or ball_servo or ball_capture or pinky or motor_budget"
12 passed
```

`ball_live_test_20261127_v67_right.jsonl` 是严格分工修改后的 live partial trial：

```text
帧数              756
捕获帧            90
拇指门帧          0
力闭合帧          0
接触帧            116
最大接触点        9
最小掌内误差      12.23 mm
最终球位          [0.507, -0.119, 1.147] m
```

该轮没有完成抓取，但发现精确拇指目标仍被后续 `assist_finger` 分支用
`max(operator, cage)` 覆盖，实际下发仍是 `yaw≈1.20 / pitch≈0.60`。
现在精确对掌目标改到包络补偿之后执行，最终目标不会被再次抬高。

`ball_live_test_20261127_v68_right.jsonl` 为另一段 live partial trial：
`417` 帧、无捕获触发、最大 `6` 个接触点、掌内误差最小 `47.84 mm`。
这说明现场能接触但长期难以进入旧 35 mm 入口。现在入口调整为：误差
`<=60 mm` 时先进入捕获，再由腕部闭环主动收回到 `15 mm`；最终力闭合
和抬升判据没有放宽。

`ball_live_test_20261127_v70_right.jsonl` 的完整 trial 为：

```text
success             false
sim_time            46.104 s
frames              923
hand_valid_frames   490
capture_started     294
capture_frames      90
min_alignment       35.06 mm
force_closure       0 frames
thumb_gate          0 frames
gui_mouse_picking   true
```

这轮说明问题不是“没触发捕获”，而是捕获后拇指在球仍偏离掌心中心
`35-50 mm` 时先闭合，把球从 `x=0.450 m` 推到 `x=0.338 m`；手腕追赶速度
低于球被推出的速度。最终拇指实际达到 `1.10/0.50`，但球已经离开接触区。

因此现在进一步明确两个阶段：

```text
60 mm 内：锁存捕获，但冻结全部手指
15 mm 内：只驱动拇指对掌
拇指指腹接触并锁存后：食指/中指抓取，ring 低幅，pinky 侧挡
```

也就是说，掌心中心未达到 15 mm 前，任何手指都不再继续闭合，避免先碰球把球推走。

### 官方 TeleOpBench/DexPilot 源码对照

重新阅读了参考源码：

- `teleop/robot_control/dex_retargeting/optimizer.py`
  - `DexPilotOptimizer` 在拇指和其他手指的相对距离进入
    `project_dist=0.03 m` 时启用投影，到 `escape_dist=0.05 m` 才退出；
  - 对手指间距离使用高权重 `200`，对标指间耦合使用 `400`；
  - 目标是保持拇指与其他手指之间的包络距离，而不是等接触后再决定是否收指。
- `teleop/robot_control/camera_ik_h1_2_media.py`
  - MediaPipe 的输出经 vector retargeting 直接写成 12 个手关节目标；
  - 原仓库没有我们后来加入的 240 Hz 接触“继续/回退”状态机。

据此修正了我们与上游最大的行为差异：

- 掌心进入 15 mm 后，拇指姿态达到 `yaw>=1.00 / pitch>=0.43` 就锁存对掌门；
- 不再要求拇指先“已经接触”才允许其余手指闭合；
- 其余手指先按包络姿态闭合，最终仍必须由真实
  `thumb_distal/intermediate + index + middle + pinky sidewall`
  接触和 wrench 力闭合才能抬升；
- 这样不会出现“拇指已经摆好、但因球尚未接触，其他手指永远不动”的死锁。

进一步吸收官方流程的“先形成手型、再与物体接触”原则：

- 捕获进入 60 mm 区后，不沿用操作者当前可能已经半握的手型；
- 到 15 mm 之前，所有手指以机器人张手参考位姿为目标；
- 捕获期间解除这一阶段的接触制动，避免半闭的手指把球推走；
- 腕部独立完成 60 -> 15 mm 的对准；
- 进入 15 mm 后才启动拇指对掌、主抓取指闭合和小指侧挡。

相关测试仍为 `88 passed, 5 subtests passed`（完整任务测试文件）。

进一步核对完整 trial 后，发现旧辅助函数
`stabilize_sphere_hand_contact()` 在每个物理步直接重置球位来消除穿透：

```text
v51 累计位置修正 1683.566 mm
v70 累计位置修正  491.338 mm
```

这不是固定约束，但同样会向球注入非物理位移，造成球被弹走和“接触后抖动”。
正式 trial 已停止调用该位置重置；球只能由碰撞、接触力、摩擦和重力改变状态。
回归测试检查 `balltrashcan` trial 不再调用
`resetBasePositionAndOrientation`，报告中的
`sphere_contact_correction_steps` 必须为 0。

### 倒扣漏斗根因与预抓取腕姿

现场观察到手指闭合后形成“倒扣漏斗”：拇指和食指构成漏口顶点，球从掌尺侧滑出。
这与 v70 中“手掌尚未对准就开始闭指”一致，也说明只锁腕位置、不修正腕掌方向不够。

现在 `CameraPolicy` 在场景重置后记录机器人自身的几何手掌坐标系
`hand_geometry_base(side)`；该姿态就是摆球时使用的预抓取姿态。

捕获时：

1. 使用该已验证掌向，而不是操作者当时倾斜的掌向；
2. 保持腕位闭环进入 15 mm；
3. 手指在居中阶段保持张开；
4. 居中后进入拇指对掌和主抓取。

这直接针对“拇指/食指形成漏斗顶点、另一侧漏球”的接触拓扑问题。

现场进一步确认，若捕获后继续追实时滚动的球，腕部会被带离原预抓取点。
现在捕获瞬间同时锁存：球心、腕目标、掌向。捕获窗口内腕部只趋向这份球位快照；
球被碰动后不会继续追随，避免“手指推球、腕部追球”的正反馈。

### Windows 摄像头后端

现场 MSMF 偶发能打开设备但首帧读取失败（`OnReadSample` / `grabFrame`）。
同一相机用 OpenCV DirectShow 后端可稳定读取 `640x480` 首帧。因此
`CameraPolicy` 新增 `--camera-backend {default,dshow}`，Windows 默认
使用 `dshow`；只替换 OpenCV 的 `VideoCapture` 后端，不修改 MediaPipe、
手部映射或任务判据。

### 资料核对

- [ManiSkill PickCube](https://github.com/mani-skill/ManiSkill)
  的成功评价同时检查物体到达目标、机器人静止和 `is_grasped`，不把鼠标拖动当抓取。
- [diverse-and-stable-grasp](https://github.com/tengyu-liu/diverse-and-stable-grasp)
  使用可微力闭合估计；与本项目已有的摩擦锥 wrench 检查方向一致。
- [UniFucGrasp](https://arxiv.org/abs/2508.03339)、
  [TaskDexGrasp](https://arxiv.org/abs/2309.13586)、
  [RealDex](https://arxiv.org/abs/2402.13853) 支持“接触分阶段建立、
  多指依次闭合、力闭合后再抬升”的原则。
- [dex-retargeting](https://github.com/dexsuite/dex-retargeting)
  用作现有 18D/原生手映射的上游参考，本次没有改动映射参数。
- 知网检索页在未登录时返回安全验证/JavaScript 页面，无法取得可核验正文；
  未把不可读页面内容当作方法依据。

### 帧率边界

同一场景、无 GUI、关闭手部输出但保留 MediaPipe pose 的 `20.02 s` 基准为
`144` 帧，约 `7.19 FPS`。因此当前 `5.0-5.8 FPS` 不是单一 Dex 求解造成：
MediaPipe 推理、GUI/PyBullet 渲染和手部窗口后处理都在同一进程争用 CPU。
`480x360` 只带来约 11% 增益。现阶段不通过“降低物理步数”换帧率，因为那会改变
遥操作时间尺度；后续若继续优化，应单独做 pose/hand 推理降频并保持时间戳与动作
下发语义，不能把低帧率掩盖成抓取成功。

### 2026-11-27 捕获手架位姿：从构造姿态改为捕获瞬间实际姿态

#### 根因

逐帧检查
`outputs/telemetry/ball_funnel_fix_v75_20261127_right.jsonl`：

```text
frame 1014: align=60.79 mm, capture=true, contacts=5
frame 1015: align=163.01 mm, capture=true, contacts=0
```

第 1015 帧的手基四元数相对第 1014 帧发生约 `113.5 deg` 的单帧跳变。
这不是手指接触伺服造成的，而是捕获时使用了构造场景时记录的
`ball_prepose_hand_frame_base`。该姿态是静态预抓取姿态，可能位于与操作者
当前腕关节分支不同的旋转分支；捕获后突然切过去会把手掌整体翻走，球仍在桌面，
掌内误差随即从 `60.79 mm` 跳到 `163.01 mm`，拇指门始终没有打开。

#### 修改

`CameraPolicy._latch_ball_capture()` 的掌向锁存优先级改为：

```text
捕获瞬间 adapter.hand_geometry_base(side)
-> bridge.hand_frame_target()[side]
-> 构造时的 ball_prepose_hand_frame_base（仅兜底）
```

不修改 MediaPipe、Dex retargeting、手臂映射、手部关节目标或任务判据。

#### 离线物理台架

新增
`tests/test_task_audit.py::test_measured_ball_cage_pose_can_hold_and_lift_with_physics`：

1. 固定 H1-2 基座，球保持自由刚体；
2. 使用已验证 `MEASURED_BALL_CAGE_POSE` 和掌内球心
   `MEASURED_BALL_CAGE_CENTER`；
3. 零重力装配 cage，随后恢复 `-9.81 m/s^2`；
4. 恢复重力后仍必须满足五指真实接触和摩擦锥 wrench 力闭合；
5. 抬升关节目标在独立空手场景中预计算，接触后不再调用 IK 瞬移；
6. 球真实抬升超过 `20 mm` 且继续保持，才算通过。

实测结果：五指接触、`force_closure=True`，并成功抬升、保持。该台架同时证明
当前 Cage 几何本身具有真实承载能力；“从张手状态直接把球悬在最终掌心中心再闭合”
会因张开的手不能承托球而失败，因此不能把这种夹具问题误判为五指抓取失败。

#### 运行命令与结果

```powershell
$env:Path="E:\cache\envs\teleop-pin;E:\cache\envs\teleop-pin\Library\bin;$env:Path"
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
$env:PYTHONUTF8='1'
E:\cache\envs\teleop-pin\python.exe -m pytest tests\test_task_audit.py -q
```

结果：`92 passed, 5 subtests passed`。下一步仍需摄像头现场测试，确认第 1015 帧
不再出现腕掌翻转；离线台架通过不能替代正式 `balltrashcan` 任务成功。

### 2026-11-27 v76/v77：捕获翻转已修复，剩余问题移到拇指接触拓扑

#### v76：掌向不再翻转

遥测：
`outputs/telemetry/ball_capture_frame_v76_20261127_right_right.jsonl`。

多次捕获后的手基四元数连续，`hand_frame_error_deg` 基本保持在 `0–1 deg`；
v75 的 `113.5 deg` 单帧翻转没有复现。该轮没有形成力闭合，`force_closure` 全为
false。

在最佳捕获中：

```text
min alignment = 15.62 mm
thumb gate = false
```

当时拇指门仍绑在“掌内误差 <= 15 mm”上，因此只差 `0.62 mm` 也不允许对掌。

#### v77：拇指门与居中小误差解耦

修改：捕获窗口内允许拇指开始对掌；食指、中指、无名指、小指仍必须等掌内误差
进入 15 mm 后才闭合。

遥测：
`outputs/telemetry/ball_thumb_early_v77_20261127_right_right.jsonl`。

```text
thumb_gate true frames = 106
min alignment           = 12.56 mm
max contacts            = 5
force closure frames    = 0
```

逐帧拓扑显示，部分帧虽然有五个手指组，但拇指只接触
`R_thumb_proximal`，没有 `thumb_distal/intermediate`。因此失败根因已经明确为：
拇指停在虎口/近端，没有用指腹跨到球对侧。

#### 接触参数扫描

在固定掌姿、掌内球心、正式 `reinforce_hand_object_contacts()` 参数下扫描
`thumb_yaw × thumb_pitch` 和球心偏移。可用候选必须同时满足：

```text
index/middle/ring/pinky 真实接触
thumb_distal 或 thumb_intermediate 真实接触
pinky proximal/intermediate 侧挡
contact_wrench_force_closure == true
```

最终采用：

```text
MEASURED_BALL_CAGE_POSE =
  (1.251770, 1.103450, 0.955700, 1.418860, 1.467590, 0.400000)
MEASURED_BALL_CAGE_CENTER =
  (-0.037160, -0.118870, 0.012710)
BALL_THUMB_OPPOSITION_YAW = 1.25
BALL_THUMB_OPPOSITION_PITCH = 0.40
```

未使用吸附、鼠标拖动、手球固定约束或球位逐步修正。

#### 物理抬升台架结果

`tests/test_task_audit.py::test_measured_ball_cage_pose_can_hold_and_lift_with_physics`
现在要求：

1. 使用正式手部碰撞强化参数；
2. 五指接触，其中拇指必须是 distal/intermediate；
3. 小指必须是 proximal/intermediate 侧挡；
4. wrench 力闭合；
5. 恢复真实重力后保持；
6. 用独立空手场景预计算“位置 + 固定掌姿”的连续关节轨迹；
7. 正式速度抬升，球真实上升超过 20 mm 并继续保持。

实测结果：动态抬升全程保持 10 个真实接触点和 `force_closure=True`，测试通过。
测试文件完整结果：

```text
92 passed, 5 subtests passed in 97.10s
```

#### v78 边界

已启动 v78 摄像头测试，但连续多帧未检测到右手，标定停在 `cal=right=0/30`，
没有产生有效机器人输入。该次运行被主动停止，不记为任务失败，也不计入成功率。
摄像头现场抓取仍待下一次有人在镜头前完成复测。

### 2026-11-28 接触后指节约束（proxy）：从 hand base 改为实际手指

#### 策略变更

用户明确要求：纯物理抓取难度过高，允许在“捏稳那一刻”创建闭合约束，
让手指粘住物体。该模式只作为 `physics proxy` 报告，不冒充纯物理成功率。

最初的 `--camera-grasp-assist on` 会把物体固定到
`R_hand_base_link`。v79 现场已经触发：

```text
grasp attached: ball (hand gap 106 mm)
```

但用户指出这不是手指粘球，而是球被吸到手的其他位置，因此改为：

1. 只在真实接触中寻找 `thumb/index/middle` 指节；
2. 约束 parent 使用实际接触指节，不使用 hand base；
3. 球相对该指节的当前位姿保持不变，不在创建约束时移动；
4. 绑定后临时关闭这只手的指球碰撞，避免固定约束和接触求解器互顶；
5. 张开手释放时恢复碰撞并删除约束。

#### 现场问题与修正

v80/v81：

- 约束可以触发，但当时仍锚定到 `R_thumb_proximal`；
- 绑定后 9–12 个高刚度接触同时存在，单帧接触力达到数千牛；
- 腕部跟随滞后一度达到 `102 mm`，用户反馈“捏稳后手和手臂无法移动”。

v82：

- `contact grip stop: trashcan` 会在球任务中错误冻结手部关节；
- 已在球任务中禁止把垃圾桶等非目标物体作为 contact-grip 对象；
- 球任务仍只允许 `ball` 进入手部接触锁存。

v83/v84：

- 球 pinch 阈值由 `0.35` 调整为 `0.25`，因为现场稳定 pinch 实测约
  `0.30–0.31`；
- 候选接触允许短暂闪断，不再一帧无候选就立即清零；
- 拇指与食指/中指接触组出现 2 个物理步后即创建指节约束；
- 绑定后关闭右手全部指节与该球的碰撞，释放时恢复。

#### v84 结果

报告：
`outputs/task_eval/balltrashcan_live_test_20261128_v84_proxy.json`。

```text
grasp_constraint_mode       = contact_finger_proxy
grasp_constraint_parent     = R_thumb_proximal
grasp_attach_count          = 1
grasp_release_count         = 0
last_arm_error_mm           = 6.66
final ball position         = [0.358706, 0.134539, 1.594054]
gui_mouse_picking_mode      = always
sphere_contact_correction_steps = 0
task success                = false
```

结论：

- “捏稳后手和手臂不能移动”已解决，腕部最终跟随误差约 `6.66 mm`；
- 球随指节约束被抬到 `z=1.594 m`；
- 当前仍未完成任务，原因是球没有进入垃圾桶，不是抓取或抬臂阶段；
- 该成功条件属于 proxy，不能计入纯物理成功率。

测试结果：

```text
93 passed, 5 subtests passed
```

### 2026-11-28 稳定捏合后焊接到接触指腹

修改前检查点：
`checkpoint-20261128-1340-ball-weld-stability`，提交 `3cc93ea`。

#### 根因

v98 现场日志在球心误差约 `55-58 mm` 时出现过 `contacts=3`，但旧代码仍要求
球心进入掌心 `20 mm` 才允许焊接，因此三指已经碰到球也不会进入约束阶段。
同时，第一版权威门用**世界坐标**比较接触点漂移；操作者的手和手臂移动时，
即使手指与球的相对位置没变，世界坐标也会移动，稳定计数会不断归零。

#### 修改

1. 移除球心 `20 mm` 的焊接门。焊接是否成立由真实三指接触决定；
2. 仍要求拇指、食指、中指三组真实指腹接触；
3. 接触点在选中的手指 link 局部坐标中连续保持 `6` 个物理步
   （约 `25 ms`），拒绝单帧碰撞；
4. 同一窗口内锚点指节不得改变，手指局部接触点漂移不得超过 `6 mm`；
5. 当前手部帧必须有效，避免复用上一帧的 pinch 强度进行隔空焊接；
6. 焊接时把同一个实际接触点分别换算到手指 link 和球局部坐标，
   `createConstraint(JOINT_FIXED)` 不在创建时移动球；
7. 遥测新增 `grasp_weld_confirm_steps`、`grasp_candidate_steps`、
   `grasp_candidate_parent_link`、`grasp_candidate_anchor_world/local`；
8. 手部只在共享标定完成后等待，不再要求先移动手臂 `5 cm` 才接受手指输入。

#### 运行命令

```powershell
. .\devtools\env_e_drive_cache.ps1
$env:Path="E:\cache\envs\teleop-pin;E:\cache\envs\teleop-pin\Library\bin;$env:Path"
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib;E:\cache\teleop-pin-path;E:\python3.11.7\Lib\site-packages"
$env:PYTHONUTF8='1'

E:\python3.11.7\python.exe -m unittest tests.test_task_audit.CameraHandPolicyTests -q
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -q
E:\python3.11.7\python.exe devtools\check_gbk_safe.py --strict

E:\cache\envs\teleop-pin\python.exe devtools\task_eval.py `
  --task balltrashcan --robot h1_2 --policy camera --side right `
  --camera-backend dshow --camera-hand-force 600 `
  --camera-grasp-assist on `
  --camera-telemetry outputs\telemetry\local_anchor_weld_v99_20261128.jsonl `
  --allow-gui-mouse-picking --render --preview --demo-keep-open
```

#### 单元测试

```text
CameraHandPolicyTests: Ran 55 tests / OK
tests.test_task_audit: Ran 93 tests / OK
check_gbk_safe.py --strict: [OK]
```

测试覆盖三点：无效手部帧不得焊接；世界坐标移动但 finger-local 锚点稳定时
仍可焊接；接触点相对手指发生 `10 mm` 漂移时稳定计数必须重置。

#### 现场证据

遥测：
`outputs/telemetry/local_anchor_weld_v99_20261128_right.jsonl`。

本轮成功触发两次焊接：

```text
grasp attached: ball -> R_index_intermediate (hand gap 72 mm)
grasp attached: ball -> R_thumb_intermediate (hand gap 39 mm)
```

第二次焊接后，指球碰撞点变为 `0` 是固定约束接管后的预期现象。遥测第
`786-865` 帧中，手基座 `z` 从约 `1.134 m` 降到 `1.075 m`，球
`z` 同步从约 `1.147 m` 降到 `1.069 m`，证明球跟随手指约束移动，
没有留在桌面，也没有吸附到手腕。随后检测到持续张手，约束正常释放。

#### 结论边界

本条证明“稳定三指接触 -> 创建接触指腹约束 -> 球随手指移动”的 proxy
抓取链路可用，不证明纯摩擦抓取，也不证明 `balltrashcan` 任务已经成功。
本轮由用户手动关闭窗口，没有生成完整 trial JSON，不计入任务成功率。

### 2026-11-28 焊接保持：真实接触优先，明确张手才释放

修改前检查点：
`checkpoint-20261128-1535-contact-latch-release`，提交 `8e7ce25`。

#### 根因

v99 实际上已经触发两次焊接，但用户仍感觉“焊不住”。遥测显示两个独立的
状态判断冲突：

1. 焊接候选要求当前 MediaPipe 手部帧有效。三根手指接触球后，球容易遮住
   手部关键点，`hand window is not ready` 会让真实三指接触被丢弃；
2. 焊接后只要 pinch 分类短暂变成 `none`，旧逻辑就开始释放倒计时。
   握拳遮住球时 pinch 标签会闪断，但手掌并没有张开，因此球会被错误释放。

#### 修改

1. 焊接候选以真实三指物理接触为准，不再要求当前手部 21 点帧有效；
2. pinch 强度只保留为操作者闭合意图的锁存条件；
3. 焊接后的释放必须由手部链路连续两帧明确观察到张手
   （`grasp_release_requested`），pinch 标签暂时丢失不再释放；
4. 每帧遥测增加 `grasp_constraint_active`、
   `grasp_constraint_parent_link/name`、`grasp_constraint_anchor_world`
   和 `grasp_release_requested`。

#### 验证

```text
CameraHandPolicyTests: Ran 55 tests / OK
tests.test_task_audit: Ran 93 tests / OK
check_gbk_safe.py --strict: [OK]
```

现场命令与 v99 相同，遥测改为：
`outputs/telemetry/contact_latch_v100_20261128_right.jsonl`。

v100 日志：

```text
grasp attached: ball -> R_index_intermediate (hand gap 54 mm)
```

从第 `302` 帧到第 `507` 帧，`grasp_constraint_active=true` 连续保持
`206` 个摄像头帧；约束 parent 始终为 `R_index_intermediate`。
球从初始 `z≈1.147 m` 被抬到 `z≈1.398 m`，同时手基座也从
`z≈1.201 m` 上升到约 `z≈1.327 m`。这证明“三指接触后焊接到指腹，
且手和球能一起移动”已经实际发生。

现场窗口由测试主动停止，未生成完整 trial JSON，因此本条仍不计
`balltrashcan` 任务成功，只证明抓取/焊接阶段通过。

### 2026-11-28 焊接后保持三指夹形与降低手部延迟

修改前检查点：
`checkpoint-20261128-1620-grasp-shape-latency`，提交 `7ba70fd`。

#### v100 日志根因

v100 中焊接前拇指已经进入对掌位置：

```text
frame 300: actual thumb_yaw = 1.24861 rad
frame 302: actual thumb_yaw = 1.20818 rad, grasp_constraint_active = true
```

但焊接后的下一帧，任务层因为已有固定约束而停止球接触伺服；手部 Dex
目标随即把拇指 yaw 拉回：

```text
frame 303: native thumb_yaw target = 0.519468
frame 303: actual thumb_yaw        = 0.367020
frame 377: native thumb_yaw target = 0.283000
```

因此球虽然被固定约束带到空中，三指夹形却已经散开，不再夹在球的中间。
这不是球没有焊住，而是焊接后没有保持经过接触验证的拇指对掌目标。

#### 延迟数据

v100 的 Dex 求解耗时：

```text
solve_ms p50 = 5.491
solve_ms p95 = 8.570
```

求解器不是主要延迟。延迟主要来自手部手势确认和两层低通：

```text
PinchSignalStabilizer confirm_frames = 3
高强度 fist 连续确认 = 2 帧
Dex hand_smoothing = 0.25
```

#### 修改

1. 球约束激活后，持续复用焊接前已验证的 `_ball_finger_servo`
   关节目标，直到检测到明确张手释放；
2. 拇指继续保持在 `BALL_THUMB_OPPOSITION_YAW = 1.25 rad`、
   `BALL_THUMB_OPPOSITION_PITCH = 0.40 rad` 的夹形附近；
3. 手指目标仍来自操作者 Dex 映射，但在焊接保持阶段不再被原始 fist
   目标覆盖；
4. pinch 确认从 3 个相机帧降为 1 帧；
5. 强度 `>=0.75` 的 fist 第一帧即可进入闭合判断；
6. Dex `hand_smoothing` 默认从 `0.25` 调整为 `0.50`，降低闭环响应延迟；
7. 约束保持参照 MuJoCo `equality/weld` 在 site 上建立固定关系的做法：

```text
https://github.com/google-deepmind/mujoco/blob/main/test/engine/testdata/equality_site.xml
```

本项目在 PyBullet 中的对应实现是：把同一真实接触点换算到手指 link
和球局部坐标，再用 `JOINT_FIXED` 建立 weld。

#### 测试

```text
CameraHandPolicyTests: Ran 56 tests / OK
tests.test_task_audit: Ran 94 tests / OK
```

新增用例
`test_attached_ball_preserves_the_validated_three_finger_shape`：
约束激活后把 `policy.action` 改成偏低的新手部目标，下一物理步必须恢复
焊接前的拇指 `1.25`、食指 `1.45`、中指 `1.60` 闭合目标。

#### v101 边界

v101 已用新参数启动，但摄像头连续 `610` 帧均为 `hands L=0 R=0`，
标定停在 `cal=right=0/30`。因此 v101 没有有效手部输入，不用于判断
响应速度或夹形保持；本条只确认代码、单元测试和静态遥测字段已就绪，
现场验收仍待下一次有人完整入镜。

### 2026-11-28 真实三指接触优先与已验证三指焊接姿态

修改前检查点：
`checkpoint-20261128-1645-three-finger-weld-pose`，提交 `f7bd2d7`。

#### v103 根因：分类强度门先于真实接触

v103 的第 `393-397` 帧已经同时存在：

```text
R_thumb_distal
R_index_intermediate
R_middle_intermediate
```

但图像侧把 middle pinch 估为 `0.059`，低于 `0.35` 的旧门限。
`_update_grasp_assist()` 在检查真实接触之前就把候选计数清零，所以
三指已经碰到球仍然永远进不了六步稳定窗口。

#### 修改

1. 球任务以真实三指接触为主判据，移除 `pinch_strength >= 0.35`
   的提前返回；非球物体仍保留原门限；
2. 焊接时不仅保持当前接触伺服目标，还把拇指、食指、中指替换为已验证的
   `MEASURED_BALL_CAGE_POSE` 三指目标：

```text
R_thumb_proximal_yaw_joint      1.25
R_thumb_proximal_pitch_joint    0.40
R_index_proximal/intermediate   1.10345
R_middle_proximal/intermediate  0.95570
```

3. 其余手指继续服从各自策略，不强制把无名指、小指纳入三指夹形；
4. 保持到检测到明确张手释放，之后恢复手部实时目标。

#### 验证

```text
CameraHandPolicyTests: Ran 56 tests / OK
tests.test_task_audit: Ran 94 tests / OK
check_gbk_safe.py --strict: [OK]
```

现场 v104 日志：

```text
grasp attached: ball -> R_thumb_distal (hand gap 39 mm)
```

遥测：
`outputs/telemetry/contact_authority_v104_20261128_right.jsonl`。

v104 的约束从第 `408` 帧保持到第 `538` 帧，共 `131` 个摄像头帧。
焊接后稳定阶段的实际关节为：

```text
thumb_yaw     = 1.25 rad
thumb_pitch   = 0.40 rad
index_inter   = 1.10345 rad
middle_inter  = 0.95570 rad
```

球随手指从 `z≈1.165 m` 抬到 `z≈1.397 m`。第 `538` 帧检测到明确张手，
`grasp_release_requested=true`，拇指才回到约 `0.22 rad` 并释放球。

本轮证明以下链路现场可用：

```text
真实三指接触 -> 稳定焊接 -> 三指 cage 夹形保持 -> 球随手抬升
-> 明确张手释放
```

仍属于 `proxy weld`，不等同于纯摩擦抓取，也未证明 `balltrashcan`
完整任务成功。

### 2026-11-28 松开手掌与释放小球的双延迟

修改前检查点：
`checkpoint-20261128-1715-explicit-open-release`，提交 `35f08f9`。

#### v104 实测时间线

机器人手指开始松开：

```text
frame 515  dex_raw_finger_closure = 0.292, pinch 已经为 none
frame 530  explicit_open_requested 才变为 true
frame 531  grasp_release_requested = true
frame 532  index_intermediate 实际值从 1.10345 -> 0.20218
frame 538  grasp_constraint_active 仍为 true
frame 539  grasp_constraint_active 才变为 false
```

因此有两个独立延迟：

1. Dex 闭合度 `0.292` 时手掌已经明显在张开，但旧阈值要求
   `<=0.15`，第一段多等约 15 个视频帧；
2. 第 531 帧确认释放后，手指第 532 帧已经打开，但约束还要等
   `grasp_release_confirm_steps = 96` 个物理步，第二段又多等约 8 个视频帧。

#### 修改

1. `explicit_open_requested()` 的 Dex 闭合度阈值从 `0.15` 调整为 `0.30`；
2. 仍要求连续两帧张手，避免单帧 landmark 闪断误释放；
3. `grasp_release_confirm_steps` 从 `substeps * 8 = 96` 个物理步
   降为 `substeps = 12` 个物理步，约一个相机周期、50 ms；
4. 非球物体的接触关闭仍使用相同释放步数，避免两套释放行为不一致。

#### 验证

```text
CameraHandPolicyTests: Ran 56 tests / OK
tests.test_task_audit: Ran 94 tests / OK
check_gbk_safe.py --strict: [OK]
```

新增边界断言：

```text
explicit_open_requested(None, 0.29) == true
explicit_open_requested(None, 0.31) == false
```

#### v105 边界

v105 使用新释放参数运行 60 秒，但本轮没有形成稳定三指焊接，因此没有
“焊接后松手”的有效现场样本，不能把释放延迟写成现场已验收。
遥测保留在：
`outputs/telemetry/fast_release_v105_20261128_right.jsonl`。

### 2026-11-28 手臂流畅度：移除任务层腕位冻结

#### 与 `run_arm_quickcheck.py` 的差异

现场确认 quickcheck 的手臂/手腕映射手感较好。对照后，当前
`CameraPolicy` 已经使用同一条 `RealtimeArmBridge`，且以下口径一致：

```text
arm_map              = posture
jitter_filter        = on
orientation          = hand_base
orientation_scope    = wrist
hand_roll_deg        = 180
ik_mode              = pose
ik_solver            = paper
arm target rate      = 600 mm/s, 40 mm/frame ceiling
```

真正差异在任务代码额外加了腕位冻结：手臂关键点和手部关键点都静止时，
`CameraPolicy` 会直接保持整条手臂；进入球捕获窗口或掌内保持窗口时，也会
冻结腕目标。这些冻结不在 quickcheck 路径中，会造成“开始移动时先卡住、
随后追赶”的顿挫。

#### 修改

只修改 `devtools/task_eval.py`：

- 删除“肩/肘/腕静止 -> 整臂 hold”分支；
- 删除 `ball_capture_hold`、`ball_center_hold` 对腕目标的冻结；
- 保留抓取完成后的 `grasp_settle_hold` 短稳定窗口；
- 不修改 `RealtimeArmBridge`、One-Euro 滤波、Paper IK、手腕映射、
  MediaPipe 或 Dex 手部映射。

#### 现场验证

测试档：

```powershell
devtools/task_eval.py --task balltrashcan --robot h1_2 \
  --policy camera --side right --camera-backend dshow \
  --camera-hand-force 600 --camera-grasp-assist off \
  --allow-gui-mouse-picking --render --preview --demo-keep-open
```

用户现场反馈：**“效果还行”**。

该场遥测：
`outputs/telemetry/arm_smooth_v86_20261128_right_right.jsonl`。
测试窗口由用户结束，未生成完整 trial JSON；因此这条记录只证明手感与连续
跟随改善，不用于任务成功率。

回归结果：

```text
93 passed, 5 subtests passed in 48.21s
```

### 2026-11-28 约束锚点：从手腕内侧改到实际手指中远节

v84 报告中 constraint parent 为 `R_thumb_proximal`，视觉上是手腕内侧。
v87 遥测进一步显示：第 176–178 帧已经存在
`thumb_distal + index_intermediate + middle_intermediate` 接触且 pinch=1，
但没有建立约束。原因是旧的 12 cm 距离检查使用
`R_hand_base_link -> ball`，实测为 13.5–13.9 cm；指尖伸出去捏球时，
掌根距离自然会超过该阈值。

修改：

1. 增加指节优先级：

```text
index/middle distal > index/middle intermediate
> thumb distal > thumb intermediate
> 其他
```

2. 禁止把 proximal/掌根优先作为锚点；
3. 球 proxy 的距离检查改为“选中的指节 -> 球”，不再用 hand base；
4. 仍需同时存在拇指和食指/中指接触。

修改前检查点：
`checkpoint-20261128-1214-finger-anchor`，提交 `4f05449`。

v88 现场日志：

```text
grasp attached: ball -> R_middle_intermediate
```

这证明约束已经挂在手指中间节，不再挂到手腕内侧。
相关单测通过；完整任务测试与提交在后一条穿透保护记录之前完成。

### 2026-11-28 指腹表面接触、三点夹持与操作者闭合

修改前检查点：
`checkpoint-20261128-1222-contact-depth-guard`，提交 `60923f0`。

#### 遥控数据证据

v89 遥测中，球第一次出现明显速度时，接触 link 不是指腹，而是：

```text
R_hand_base_link
R_thumb_proximal_base
R_thumb_proximal
```

单帧最大法向力约 `471 N`，球速约 `0.59 m/s`。说明球是被掌根/拇指基座撞飞，
而不是被指尖夹住。

v95 中用户已经握拳，但机器人实际拇指：

```text
thumb_yaw:   0.81 -> -0.11
thumb_pitch: 0.26 -> 0.57
```

食指、中指已经收缩，但拇指 yaw 反而缩回虎口。根因是任务层在球未居中时
强制把手指目标改成“张开”，并且拇指门未成立时冻结食指/中指。

#### 修改

1. `hand collision margin` 从 `6 mm` 降到 `1 mm`，CCD 从 `8 mm` 降到 `3 mm`；
2. ball proxy 模式只保留 `distal/intermediate` 指腹与球的碰撞，关闭掌根、
   拇指基座和 proximal 指节碰撞；
3. 接触伺服每物理步更新；
4. 接触穿透超过 `1 mm` 时反向退出；
5. 约束锚点使用当前真实 `positionOnA/positionOnB` 接触点，不使用指节原点；
6. 只有 `thumb + index + middle` 三个接触组同时成立，且掌内误差
   `<=20 mm`，才允许创建约束；
7. 操作者握拳后，手指不再被任务层强制张开；
8. 进入球捕获窗口后，拇指立即执行已验证对掌目标，其他手指继续服从当前
   MediaPipe/Dex 映射；自动 cage 补位与 weld 仍等待三点夹持条件。

#### 验证边界

v92 在严格三指条件未满足时 `grasp_attach_count=0`，不再出现“球悬空吸附”。
v94 检测到掌根/近端撞击路径已被关闭。

现场窗口多次因手离开画面提前结束，尚未取得一次有人完整完成三点夹持的
有效 trial。因此本条只确认：

- 代码不再强制张开；
- 拇指对掌目标已恢复；
- weld 不再挂到固定指节原点；
- 三点夹持条件由真实接触数据决定。

回归测试：

```text
93 passed, 5 subtests passed
```

### 2026-11-28 三指预闭合：不再等待单指先碰球

修改前检查点：
`checkpoint-20261128-1745-three-finger-preshape`，提交 `f587a52`。

#### v106 根因

v106 共 1200 帧，`grasp_constraint_active` 始终为 false；60 个球接触帧中
没有一帧同时出现拇指、食指、中指。原逻辑只有在已经出现至少一个接触力后，
才让无接触手指使用 cage 目标，因此常由小指/侧指先碰，前三个手指错过
闭合窗口。

#### 修改

1. 球进入 capture 窗口且存在闭合意图时，拇指、食指、中指无需等待
   其他手指先接触，直接向已验证的三指 cage 预闭合；
2. 球没有居中时也允许前三指继续闭合，侧壁手指保持保守；
3. 无名指不进入强制闭合集合，小指仍只作为侧挡；
4. 真正焊接仍要求三类指腹接触和稳定锚点，预闭合不创建约束。

#### 验证

```text
CameraHandPolicyTests: Ran 57 tests / OK
```

v107 现场遥测：
`outputs/telemetry/three_finger_preshape_v107_20261128_right.jsonl`。

第 `662-880` 帧存在 `grasp_constraint_active=true`，共 219 帧，说明
预闭合后三指焊接已经形成。下一步单独处理焊接后的手臂映射问题。

### 2026-11-28 焊接后手臂恢复实时跟随

修改前检查点：
`checkpoint-20261128-1810-post-grasp-arm-follow`，提交 `8a7536f`。

#### v107 根因

v107 焊接后的 219 帧中：

```text
arm_info.held = false
arm_info.valid = true
arm_info.reason = ""
```

因此现场看到的“重启”不是重新标定，也不是 startup hold。实际原因是
proxy 焊接后仍保留了两套球任务层限制：

1. `ball_capture_hold=true`，即使用户已经开始抬臂，掌向仍锁定在捕获
   瞬间；v107 中该锁持续到第 `752` 帧；
2. `BALL_LIFT_SLOW_STEP_M=0.001 m/帧` 和
   `BALL_NEAR_WRIST_STEP_M=0.004 m/帧` 继续限制手腕目标。用户正常移动
   时，目标不断超前，实测滞后从 `2 mm` 增至 `150 mm`。

另外，第 `858` 帧手部关键点短暂无效时，臂桥进入正常 hold；这进一步放大
了“手突然停住”的感觉，但不是重启。

#### 修改

1. 指尖 proxy 焊接成功后立即清除 `_ball_capture_until_frame`、
   `_ball_capture_hand_frame` 和 `_ball_capture_target_position`；
2. 掌向锁只在真正焊接前存在，焊接后手腕姿态直接跟随操作者；
3. proxy 焊接后绕过 `BALL_LIFT_SLOW_STEP_M`；
4. proxy 焊接后绕过 `BALL_NEAR_WRIST_STEP_M`；
5. 仍保留通用手臂目标速率限制、One-Euro 滤波和短时 landmark hold。

#### 验证

```text
CameraHandPolicyTests: Ran 57 tests / OK
```

v108 用于现场复测，但该轮没有形成稳定焊接，因此不计为“抓后抬臂”
现场验收。遥测保留在：
`outputs/telemetry/post_grasp_arm_v108_20261128_right.jsonl`。

### 2026-11-28 松手弹球：延迟恢复碰撞并清除释放冲量

修改前检查点：
`checkpoint-20261128-1855-staged-ball-release`，提交 `4c652ae`。

#### v109 根因

焊接期间手—球碰撞被关闭，手指可以合法重叠球表面。旧释放顺序是：

```text
删除 weld -> 同一帧恢复所有手-球碰撞 -> 手指随后才打开
```

碰撞恢复时手指仍为闭合姿态，穿透修正直接给球一个横向冲量。v109：

```text
第一次释放球速 0.003 -> 0.532 m/s
第二次释放获得水平 y 速度约 0.175 m/s
```

焊接点若不在三指几何中心，重叠和弹射会更明显。

#### 修改

1. 删除 weld 后继续关闭手—球碰撞至少 48 个物理步（约 4 个相机周期），让手指
   先张开、球先离开重叠区；
2. 释放瞬间将球的水平速度和角速度清零，只保留向下速度，再由重力接管；
3. 碰撞恢复按原指腹/近端过滤规则执行；
4. `grasp_release_confirm_steps` 改为 `1`，张手连续两帧确认后下一物理步
   就删除 weld，避免手指继续带球移动。

#### 验证

```text
CameraHandPolicyTests: Ran 59 tests / OK
tests.test_task_audit: Ran 97 tests / OK
```

v110 首次释放已看到碰撞恢复延迟生效：

```text
release_collision_restore_steps = 23 -> 11 -> 0
```

但仍继承了 weld 的释放速度。

v112 加上释放速度清零后：

```text
释放后水平速度 = 0.0000 m/s
随后仅沿重力方向下落
```

遥测：
`outputs/telemetry/natural_release_v112_20261128_right.jsonl`。

v113 没有形成有效抓取，不作为现场释放验收。

v114 在最新“下一物理步删除 weld”版本上完成了有效释放：

```text
释放前水平速度 = 0.0000 m/s
释放后水平速度 = 0.0000 m/s
水平坐标在释放前后保持不变
球随后仅沿 z 方向下落
```

遥测：
`outputs/telemetry/natural_release_v114_20261128_right.jsonl`。

后续 Task 01 遥测显示，24 步恢复碰撞仍然太早：weld 删除时水平速度已归零，
但碰撞恢复后立方体再次获得约 `0.37 m/s` 的横向速度。因此统一提高为
`RELEASED_COLLISION_HOLD_STEPS=48`，并要求至少 4 个相机周期。

### 2026-11-28 pushcube 缩小到 4 cm

现场反馈 6 cm 方块明显大于球形抓取物体。原任务 `pushcube` 的
`load_box(..., [0.03, 0.03, 0.03], ...)` 是半边长，因此真实尺寸为
6 cm，对角约 8.5 cm；`pickcube` / `pickplacecube` 已经是 4 cm。

修改前检查点：
`checkpoint-20261128-1930-pushcube-4cm`，提交 `da11dc8`。

通过场景层把 `pushcube` 的 cube 设为半边长 `0.02 m`，即
`4 cm x 4 cm x 4 cm`。未修改任务源码、判据、质量和摩擦。

验证：

```text
SceneRegistryTests: Ran 5 tests / OK
```

### 2026-11-28 方块改为拇指-食指两指捏取

修改前检查点：
`checkpoint-20261128-1950-cube-three-finger`，提交 `b8b2c5b`。

现场最终确认方块不需要中指参与：拇指和食指对捏即可。

修改：

1. `pushcube` / `pickcube` / `pickplacecube` 使用独立的
   `cube_two_finger_tip_link()`；
2. 只保留拇指、食指 distal/intermediate 与 cube 的碰撞；
3. 掌根、proximal、中指、无名指和小指与 cube 的碰撞关闭；
4. 焊接要求 thumb/index 两组真实接触，并使用实际接触点；
5. 焊接后继续锁定拇指和食指的关节目标；
6. 方块释放复用自然下落处理：立即删 weld、延迟恢复碰撞、清除横向冲量。

验证：

```text
CameraHandPolicyTests: Ran 62 tests / OK
tests.test_task_audit: Ran 101 tests / OK
```

### 2026-11-28 30 任务统一入口与顺序执行

修改前检查点：
`checkpoint-20261128-2210-camera30-entrypoints`，提交 `4df983e`。

新增统一清单 `devtools/camera30_manifest.json`、中央运行器
`devtools/run_camera_task.ps1` 和 30 个双击入口
`devtools/task_entries/run_NN_<task>.cmd`。

中央运行器统一设置：

```text
robot = h1_2
policy = camera
mouse picking = always
hand force = 600
hand smoothing = 0.50
max wall = 120 s
```

清单为双手任务 `ballbimanual/potbimanual/pottray/plateoven` 指定
`side=both`，其余为右手。顺序门检查前一项的 `_state/*.done` 标记；
调试时可用 `-Force` 跳过，正式采集不使用。

静态验证：

```text
manifest tasks = 30
entry wrappers = 30
PowerShell syntax = OK
Task 2 before Task 1 -> rejected
tests.test_task_audit: Ran 102 tests / OK
```

### 2026-11-28 pushcube 目标位置内移

修改前检查点：
`checkpoint-20261128-2345-pushcube-target`，提交 `6fb70de`。

旧摄像头场景 target 约为 `[0.378, 0.101, 1.124]`，离桌面近沿只有约
`8.8 cm`，且横向偏离机器人中线。新增
`TaskScene._place_pushcube_target_camera()`：

- target 相对 cube 前移 `+0.05 m`；
- 相对桌面 AABB 近沿保留至少 `0.14 m`；
- y 调整到机器人中线附近 `0.03 m`；
- 保持 target 原有 z 和所有正式成功判据不变。

场景测试得到 `target=[0.423, 0.03, ...]`，近沿余量 `0.340 m`。

#### 两指提前冻结修复

现场 `pushcube` 控制台反复出现：

```text
contact grip stop: cube on 2 hand links
```

通用 `_update_contact_grip()` 在方块已有两指接触时冻结手部关节，
导致两指尖无法继续完成拇指-食指对捏。

现在未焊接的 `pushcube/pickcube/pickplacecube` 会跳过两指 contact-grip，
保持两指继续闭合；焊接后仍由 `grasp_hold_targets` 锁定拇指和食指目标。
同一轮补充了 cube 的通用遥测：`grasp_object` 和 `contacts` 不再只记录
球的接触。

验证：

```text
CameraHandPolicyTests: Ran 62 tests / OK
```

### 2026-11-28 任务入口初始手腕与操作者不一致

修改前检查点：
`checkpoint-20261128-2355-camera-track-calibration`。

现场反馈 Task 04 启动时机器人手腕角度与操作者不一致，而
`devtools/run_arm_quickcheck.py` 的手臂/手腕手感正常。代码对照确认根因：
quickcheck 链路使用 `calibrate_mode=track`，任务评估
`CameraPolicy` 却把同一桥接写死为 `calibrate_mode=hold`。`hold` 在
中性姿势的 30 帧标定完成前保持机器人加载姿势，因此启动阶段掌面朝向
不可能与操作者一致。

只修改标定模式：

- `CameraPolicy` 新增 `arm_calibrate_mode`，默认 `track`；
- 新增 `--camera-arm-calibrate-mode {hold,track}`，默认 `track`；
- Python/PowerShell 两个30任务中央入口都显式传 `track`；
- 报告 `camera.calibrate_mode` 记录实际模式；
- 不改 `orientation=wrist`、`orientation_mode=hand_base`、
  `hand_roll_deg=180`、`jitter_filter=True`、Dex 手部映射和 IK 参数。

先运行相关单测，再运行完整任务审计：

```powershell
E:\python3.11.7\python.exe -m unittest tests.test_task_audit.PolicyOptionTests -v
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v
```

结果：

```text
PolicyOptionTests: Ran 2 tests / OK
tests.test_task_audit: Ran 104 tests / OK
```

截至本节写入时尚未重新运行摄像头 Task 04，因此这里只证明参数接线与任务
审计通过；初始手腕一致性仍需下一份现场遥测和报告确认。

### 2026-11-28 仅旋转手腕时机器人掌面仍竖直

修改前检查点：
`checkpoint-20261128-startup-wrist-orientation`，提交 `0ffbcf9`。

Task 04 的 `track` 现场运行已有遥测：

```text
outputs/paper_eval/camera30_20261128/telemetry_04_uprearcup_right.jsonl
帧数 = 514
首次有效右臂帧 = 305
标定完成 = 341
```

窗口在完整 trial 前被关闭，因此没有 JSON 报告，也没有 `.done` 标记。
该次运行不能算 Task 04 成功。

用户进一步反馈：手掌水平张开时，机器人掌面仍竖直。检查
`_update_startup_gate()` 发现，启动门只接受腕目标平移超过 `50 mm`；
仅仅旋转手腕不会打开启动门。门关闭时 `_read_frame()` 在 IK 之前返回，
机械臂继续被强电机锁在加载姿态，因此 `hand_base` 掌面映射根本没有执行。

修改：

- 启动门继续保留原来的 `50 mm` 平移条件；
- 新增 `15°` 掌面旋转条件，必须连续确认 `3` 帧；
- 同时比较当前目标掌面与机器人实际掌面、标定起点掌面，避免操作者一开始
  就摆水平掌面时漏检；
- 启动门关闭时记录 `startup_orientation_error_deg`、阈值、最大值以及
  目标/实际掌面帧是否可用；
- 不改 `hand_base`、`hand_roll_deg=180`、腕部 IK、Dex 手部和位置映射；
- Python/PowerShell 两个30任务入口显式传
  `--camera-startup-orientation-deg 15`。

先运行针对性单测：

```powershell
E:\python3.11.7\python.exe -m unittest `
  tests.test_task_audit.CameraHandPolicyTests.test_startup_gate_requires_confirmed_motion_from_calibrated_target `
  tests.test_task_audit.CameraHandPolicyTests.test_a_wrist_rotation_opens_the_startup_gate_without_translation `
  tests.test_task_audit.CameraHandPolicyTests.test_cli_defaults_enable_camera_hands_with_faithful_limits -v
```

结果：

```text
Ran 3 tests / OK
py_compile: OK
git diff --check: OK
```

完整任务审计：

```powershell
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v
```

结果：

```text
Ran 105 tests / OK
```

摄像头现场复测在下一小节记录；在取得新遥测前，不把单元测试当作掌面朝向
已经修好的现场证据。

#### 现场复测证据

命令：

```powershell
E:\python3.11.7\python.exe `
  F:\simulation_platform\devtools\task_entries\task_04_uprearcup.py
```

窗口在 trial 完成前被关闭，因此没有 JSON 报告和 `.done` 标记，Task 04
仍不计成功。逐帧遥测：

```text
outputs/paper_eval/camera30_20261128/telemetry_04_uprearcup_right.jsonl
```

关键证据：

```text
总摄像头帧 = 365
第 290 帧标定完成
第 291-304 帧启动门保持
第 304 帧平移量 = 26.82 mm（未达到原 50 mm 门限）
第 304 帧掌面旋转误差 = 82.08°（连续确认第 2 帧）
第 305 帧启动门打开
第 356-365 帧 hand_frame_error_deg = 0.44-4.79°
```

因此这次解锁确实由手腕旋转触发，而不是由平移或鼠标造成。掌面从加载姿态
转向目标后，`hand_base` 三轴跟踪误差低于约 `5°`。该结果只证明启动门与
手掌姿态链路已打通；完整 uprearcup 任务仍待一次不中断的正式 trial。

### 2026-11-28 quickcheck 与任务入口的掌面轴审计

修改前检查点：
`checkpoint-20261128-palm-axis-audit`。

用户指出 quickcheck 手感正常、任务入口手掌仍竖直，不能再只按“两边都调用
`RealtimeArmBridge`”认定控制路径相同。逐行对比发现至少两处真实差异：

1. `ArmSceneDriver.solve_each()` 调用一次
   `PyBulletArmIK.solve()`；`CameraPolicy._read_frame()` 在同一个解之后还会
   调用 `refine_orientation()`，第二次改写腕链关节；
2. 任务遥测以前只记录机器人实际 `hand_base_orientation`，没有记录
   MediaPipe 原始掌面轴、映射后目标掌面轴和 IK 求解后的掌面轴，因此无法
   区分“输入目标本来就是竖的”和“输入目标水平但 IK 改成了竖的”。

本轮先补只读诊断，不改控制：

- `RealtimeArmBridge` 保存并暴露 `hand_frame_world_target()`；
- Task 遥测 `arm_info` 增加 `hand_world_*`、`hand_target_*` 和
  `hand_solved_*` 三组手指/拇指/掌面法向轴；
- 原有 `hand_frame_target()`、IK、误差和启动门逻辑不变。

验证：

```powershell
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib"
E:\python3.11.7\python.exe -m unittest `
  tests.test_arm_realtime_bridge.WristLocalOrientationTests -v

E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v
```

结果：

```text
WristLocalOrientationTests: Ran 9 tests / OK
tests.test_task_audit: Ran 105 tests / OK
py_compile: OK
git diff --check: OK
```

下一份现场遥测必须同时检查：

- 手掌水平时 `hand_world_normal` 是否接近世界竖直轴；
- `hand_target_normal` 是否仍竖直；
- `hand_solved_normal` 是否被 IK 改成水平；
- `hand_base_orientation` 对应的实际掌面法向。

这四组轴是下一步选择“修输入坐标”还是“去掉/修正重复 IK 精修”的判据。

#### 四段轴现场结果

重新运行 Task 04 后，操作者手掌水平时，第 403 帧遥测为：

```text
hand_world_normal  = [-0.09556, 0.87663, -0.47158]
hand_target_normal = [-0.49167, 0.04722, 0.86950]
hand_solved_normal = [-0.49266, 0.04931, 0.86882]
hand_frame_error_deg = 0.14
```

MediaPipe 掌面法向的竖直分量主要落在 world y（相机坐标的上下轴）；
经过默认 `AxisMap` 后，机器人基座系 z 分量为 `0.8695`，即掌面法向基本
竖直，掌心平面水平。`refine_orientation()` 前后目标与解只差约 `0.2°`，
因此这次不是 IK 把水平掌面改成了竖直。

第 403 帧对应遥测：

```text
outputs/paper_eval/camera30_20261128/telemetry_04_uprearcup_right.jsonl
```

该窗口再次在完整 trial 前关闭，Task 04 仍无正式报告、无 `.done` 标记。
如果画面观感仍不对，下一步只需检查 H1-2 可见手掌网格的局部轴是否与
`hand_frame_local` 的几何轴一致；不应再改已经逐轴对齐的 `AxisMap` 或 IK。

#### 可见手掌网格的严格水平测试

为排除“几何轴水平、可见网格仍竖直”，对 H1-2 右手直接指定：

```text
手指方向 = robot-base +X
拇指方向 = robot-base +Y
掌面法向 = robot-base +Z
```

经 `hand_target_orientation()`、`solve()`、`refine_orientation()` 后：

```text
目标掌面法向 = [0.0000, 0.0000, 1.0000]
求解掌面法向 = [-0.0502, 0.0808, 0.9955]
掌面法向误差 = 5.457°
```

离屏顶视图
`outputs/tmp_task_eval/palm_horizontal_top.png` 中，机器人右手四指
沿桌面水平展开，拇指在侧面；可见网格与几何掌面轴一致。

另一个容易被误判的事实：Task 04 统一入口为 `side=right`，只驱动机器人
右手。机器人左手仍在加载姿态，掌面竖直且不会响应操作者。现场应确认观察
的是机器人右手，而不是静止的左手。

### 2026-11-28 场景结算改变掌面安装矩阵

修改前检查点：
`checkpoint-20261128-hand-frame-reference-pose`。

用户指出 Task 04 与前三项使用相同控制代码时，手腕朝向仍不同。逐任务比较
场景准备后的机器人数据后发现，两者基座位置和姿态完全相同：

```text
pushcube  base_orn = [0, 0, 0, 1]
uprearcup base_orn = [0, 0, 0, 1]
```

但 `PyBulletArmIK.hand_frame_local["right"]` 明显不同。根因不是
`RealtimeArmBridge`、`AxisMap` 或 IK：`measure_hand_frame()` 用当前手指
连杆位置现算掌面三轴；TaskScene 在创建 IK 前执行 600 步 settle，不同任务
留下了不同手指弯曲姿态，于是同一机器人得到不同的掌面安装矩阵。

修改 `PyBulletArmIK` 的构造：

- 读取目标手的 `load_hand_spec().q_reference` 标准张手姿态；
- 临时把该手关节设为参考姿态；
- 在该姿态测量 `hand_frame_local`；
- 立即恢复所有手指关节的位置和速度；
- 运行时的 IK、Dex 手部目标、`AxisMap` 和 `hand_roll_deg=180` 不变。

场景级量化：

```text
修复前 pushcube/uprearcup 掌面矩阵差异：明显不同
修复后最大元素差：2.7049e-07
```

回归：

```powershell
$env:PYTHONPATH="F:\simulation_platform\src;F:\simulation_platform\lib"
E:\python3.11.7\python.exe -m unittest `
  tests.test_arm_ik_multi_robot.HandBaseOrientationTests.test_palm_mount_is_independent_of_the_task_specific_finger_pose -v
E:\python3.11.7\python.exe -m unittest tests.test_arm_ik_multi_robot -v
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v
```

结果：

```text
targeted palm-mount regression: 1 test / OK
tests.test_arm_ik_multi_robot: 62 tests / OK
tests.test_task_audit: 105 tests / OK
py_compile: OK
git diff --check: OK
```

摄像头现场复测仍是下一步；本节只证明任务场景不再改变手掌安装坐标。

#### Task 04 完整现场复测

命令：

```powershell
E:\python3.11.7\python.exe `
  F:\simulation_platform\devtools\task_entries\task_04_uprearcup.py
```

本次产生完整报告和完成标记：

```text
outputs/paper_eval/camera30_20261128/vision_04_uprearcup.json
outputs/paper_eval/camera30_20261128/telemetry_04_uprearcup_right.jsonl
outputs/paper_eval/camera30_20261128/_state/task_04_uprearcup.done
status=failed
```

遥测统计：

```text
camera frames = 752
valid hand frames = 390
valid target palm frames = 487
hand_frame_error_deg median = 0.47
hand_frame_error_deg p95 = 38.98
target palm normal z median = 0.914
solved palm normal z median = 0.905
```

p95 偏大来自快速转动/追踪丢失后的姿态变化；稳态中位数说明水平掌面目标
和 IK 解一致。该次正式 trial 中杯子由
`[0.192, -0.231, 0.930]` 变为 `[0.353, -0.258, 0.930] m`，没有完成
`uprearcup` 成功判据，实际耗时 `37.6 s` 后记为失败。

因此本轮解决了“任务场景改变手掌安装矩阵”和“手腕旋转不能启动”的两个
根因；Task 04 的后续问题已转为真实任务操作/接触失败，不再归因于摄像头
掌面映射。

### 2026-11-28 Task 04 手臂控制弱于前三项

修改前检查点：
`checkpoint-20261128-uprearcup-shared-workspace`。

对比正式报告中的同口径指标：

| 任务 | 腕 IK 误差 p90 | 前臂方向误差 p90 | 肩部行程 |
|---|---:|---:|---:|
| pushcube | 22.28 mm | 9.11° | 71.54° |
| pickcube | 23.28 mm | 5.78° | 82.19° |
| pickplacecube | 21.20 mm | 4.54° | 88.31° |
| uprearcup | **72.22 mm** | **20.50°** | **222.12°** |

根因是 Task 04 的摄像头专用工作区把机器人下降 `3 cm`、桌面设为
`0.89 m`，杯子预抓取中心约 `0.93 m`。相比前三项的桌面约 `1.114 m`，
操作者必须把手腕压低约 `20 cm`，机械臂被推到更大、更接近边界的关节
行程，因此虽然控制代码相同，跟踪质量和顺滑度明显变差。

`uprearcup` 的正式判据只要求杯子最终竖直且 `z > 0.42`，不需要矮桌。
现在 Task 04 使用与前三项相同的：

```text
robot_drop_m = 0.0
table_top_m = 1.114
layout_forward_m = 0.38
```

只保留 `layout_table_min_x_m=0.08`，让更长的侧放杯体有桌面支撑。
机器人高度、手臂工作高度、腕部工作带、映射、增益与前三项一致。

验证：

```powershell
E:\python3.11.7\python.exe -m unittest `
  tests.test_task_audit.SceneLayerTests.test_camera_uprearcup_has_rolling_resistance -v
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v
```

结果：

```text
targeted uprearcup scene test: 1 test / OK
tests.test_task_audit: 105 tests / OK
py_compile: OK
git diff --check: OK
```

摄像头现场复测在下一次 Task 04 trial 中记录。

#### 共享工作区的杯子预抓取修正

第一次共享桌高复测在标定阶段停止，没有完成 trial。启动日志显示：

```text
table top=1.114 near_edge=0.080
camera uprearcup: cup pre-grasp center
  [-0.203, -0.238, 1.154]
```

通用布局已经把杯子放在可达桌面；随后任务专用的
`_place_uprearcup_camera_grasp()` 又按 settle 后的当前手位置搬杯子，
把它移到了机器人躯干后方。这个步骤正是前三项没有的场景差异。

现在取消 Task 04 的“杯子直接塞进当前手心”步骤，只保留：

- 杯体防滚复合形状；
- 与前三项相同的通用 IK 可达布局；
- 真实接触、抓取和任务判据。

测试同时增加了杯体桌面支撑和“杯子必须在机器人前方可达区”的断言。

验证：

```text
targeted uprearcup scene test: 1 test / OK
tests.test_task_audit: 105 tests / OK
```

该次中断运行没有报告、没有 `.done` 覆盖，不计成功或失败结果。

随后再次启动 Task 04，场景已正确得到：

```text
table top = 1.114 m
cup initial = [0.337, -0.003, 1.154] m
```

杯子位于机器人前方桌面，不再进入躯干后方。该次运行 675 帧内左右手始终
为 `L=0 R=0`，标定没有开始，因此主动停止；没有覆盖旧报告或 `.done`，
不计成功或失败。手臂控制质量仍需下一次操作者完整入镜后验证。

### 2026-11-28 手臂无法横在胸前

修改前检查点：
`checkpoint-20261128-cross-body-position-first`。

共享工作区后的 Task 04 正式报告仍然失败：

```text
camera frames = 598
right-arm valid frames = 348
wrist task error p90 = 205.23 mm
wrist task error max = 316.08 mm
upper-arm direction error p90 = 27.52°
forearm direction error p90 = 72.13°
shoulder travel = 324.87°
```

第 367 帧是最直接证据：

```text
腕目标       = [0.245, 0.012, 0.223] m（基座系）
肘目标       = [0.161, -0.199, 0.197] m
腕目标世界系 = [0.244, -0.026, 1.157] m
要求前臂方向 = [0.368, 0.923, 0.114]
实际前臂方向 = [0.855, -0.517, 0.049]
方向误差     = 99.05°
IK 残差      = 306.01 mm
```

目标确实要求前臂从机器人右侧横到身体中线；失败不是目标点不可达，而是
“位置 + 肋姿”同时求解时，掌面姿态把肘锁在向右外侧的支路。

用同一帧离线 A/B：

| 解算顺序 | 腕残差 | 掌面误差 |
|---|---:|---:|
| 姿态 + 位置一起解 | 17.2 mm | 0.0° |
| 先腕/肘位置，再腕姿态精修 | **2.8 mm** | **0.0°** |

任务控制现在增加自动 fallback：

- 原路径仍先执行；
- 当前掌面帧可用、姿态目标存在且 IK 残差超过 `25 mm` 时；
- 重新用 `orientation=None` 解腕+肘位置；
- 然后在肩肘固定的解上调用 `refine_orientation()` 精修掌面；
- 记录 `position_first_fallback` 和累计次数。

正常帧不会进入 fallback，避免改变前三项已经验收过的控制。

回归：

```text
targeted fallback test: 1 test / OK
tests.test_task_audit: 106 tests / OK
py_compile: OK
git diff --check: OK
```

摄像头现场复测在下一小节记录。

#### fallback 分支抖动修复

现场报告指标：

```text
任务          手部有效率  腕误差 p90  上臂误差 p90  前臂误差 p90
pushcube         47%       22.28 mm      3.87°         9.11°
pickcube         81%       23.28 mm      2.85°         5.78°
pickplacecube    65%       21.20 mm      3.79°         4.54°
uprearcup        65%       27.56 mm      4.92°         7.77°
```

Task 04 的力/速度/增益与前三项相同，腕 p90 也已接近，但仍略差。逐帧检查
发现位置优先 fallback 在相邻帧之间切换了 `33` 次：

```text
frame 183 enter
frame 190 exit
frame 191 enter
...
```

两套求解分支快速交替会让机械臂看起来不连续。现在 fallback 带
`12` 个摄像头帧（约 0.6 s）的锁存与滞回：

- 首次超过阈值时进入位置优先；
- 至少保持 12 帧，不因下一帧残差变低立即切回；
- 手部/姿态输入无效时立即清除；
- 报告分别统计 fallback 帧数和触发次数。

验证：

```text
targeted fallback hysteresis tests: 2 tests / OK
tests.test_task_audit: 107 tests / OK
py_compile: OK
git diff --check: OK
```

现场复测在下一小节记录。

### 2026-11-28 所有摄像头任务统一手臂解算顺序

修改前检查点：
`checkpoint-20261128-universal-position-first`。

为了彻底满足“前几项与 Task 04 使用同一套手臂控制”，不再保留按残差阈值
开启的任务相关 fallback。所有带 `hand_base` 掌面目标的摄像头任务现在统一：

1. 先解腕和肘的笛卡尔位置（`orientation=None`）；
2. 肩肘固定后，调用 `refine_orientation()` 单独精修掌面姿态。

相对腕姿态模式仍保留原路径。这样前三项和 Task 04 真正使用同一条手臂求解
链，不存在任务名触发、fallback 锁存或两套分支来回切换。

验证：

```text
targeted unified-solve-order test: 1 test / OK
tests.test_task_audit: 106 tests / OK
py_compile: OK
git diff --check: OK
```

摄像头现场复测待下一次完整 trial。

### 2026-11-28 圆柱体接触锚定焊接

修改前检查点：
`checkpoint-20261128-cup-contact-weld`。

现场反馈两个同源问题：

- 手指碰到圆柱体后继续收缩，机械手抖动；
- 整只手包住圆柱后仍不能靠转腕把它立起来。

旧逻辑对杯子使用通用 `contact grip stop`：两指一接触就冻结手指，随后
接触消失又恢复实时目标，造成闭合与回退反复切换。进入普通抓取辅助后，
也没有固定整只手的最终包络形状。

`uprearcup` 现在使用独立的接触锚定流程：

1. 未焊接时跳过通用两指 contact-grip，让手指持续完成包络；
2. 需要拇指 + 至少两根其他手指的真实接触；
3. 焊接锚点使用实际接触点，优先手掌内表面，其次拇指/手指指腹；
4. 确定捏稳后创建 hand-link ↔ cup 的固定 proxy 约束；
5. 锁定全部 12 个手部关节的当前目标，避免 Dex 继续挤压；
6. 焊接期间关闭手—杯碰撞，防止内部穿透产生弹力；
7. 明确张手时删除约束，清除携带速度，延迟恢复碰撞。

注意：这里的“焊接”只允许在真实接触和包络满足后发生，锚点是实际接触
点，不属于吸附、鼠标拖动或固定到腕部的伪成功。

验证：

```text
targeted cup contact/anchor tests: 2 tests / OK
tests.test_task_audit: 107 tests / OK
py_compile: OK
git diff --check: OK
```

摄像头现场测试仍需验证焊接帧、锚点链、手型锁定和转腕扶正。

#### 杯子焊接首次现场结果

现场已经成功出现：

```text
[camera] grasp attached: cup -> R_thumb_distal (hand gap 64 mm)
```

说明锚点确实取在真实拇指指腹接触点，而不是腕部或物体中心。但下一帧
Dex 因杯子遮挡报出 `open raw=0.10 corrected=0.55`，旧的松手确认只有
`1` 个物理步，焊接立即被解除。

杯子现在要求连续 `12` 个物理步的明确张手才解锁，约 `0.05 s`；短暂
遮挡误判和手指接触抖动不会拆焊。完整任务审计仍为 107/107 通过。

逐帧遥测同时补齐了杯子的 `grasp_object.position/orientation` 和
`task_success`，下一次现场可以区分“杯子没有跟手旋转”和“已经旋转但
尚未满足正式竖直判据”。

### 2026-11-28 杯子穿模、手抖与圆柱轴向

修改前检查点：
`checkpoint-20261128-cup-contact-weld`。

现场观察到三个独立问题：

1. 杯子遮挡时 Dex 短暂报 open，首次 `12` 物理步的去抖仍可能在同一
   摄像头帧内完成；
2. H1-2 指节 URDF 缺少惯性块，PyBullet 默认约 `1 kg/指节`，旧代码只在
   ball 任务改成 `30 g`，因此 Task 04 的接触手更重、更容易抖；
3. 圆柱长轴与手指方向点积约 `-0.94`，几乎平行；此时拧腕只会让圆柱
   自转，不可能靠腕部转动把它立起。

修改：

- 杯子焊接后的明确张手确认提高到 `120` 个物理步，并要求至少连续
  `4` 个摄像头帧识别为张手；
- 所有 H1-2 摄像头任务统一使用 `30 g` 指节质量，不再只对 ball 生效；
- 杯子碰撞圆柱半径比可见半径外扩 `3 mm`，长度同步外扩，降低视觉穿模；
- Task 04 的侧放圆柱长轴改为机器人基座 `Y`，与右手接近方向横跨；
- 遥测记录杯子自身位置/姿态和逐帧正式判据。

验证：

```text
targeted contact/cup scene tests: 2 tests / OK
tests.test_task_audit: 107 tests / OK
py_compile: OK
git diff --check: OK
```

摄像头现场仍需验证：手指接触不得进入可见圆柱、手型焊接后不得抖动、
转腕时圆柱轴应从水平 Y 转向竖直 Z。

#### 圆柱轴向与焊接保持现场结果

最新 Task 04 trial：

```text
camera frames = 690
grasp attach count = 1
grasp release count = 1
welded frames = 61
anchor = R_thumb_intermediate
release open_hand_streak = 22 camera frames
```

焊接稳定保持了约 3 秒，期间握拳导致 Dex 多次误报 open 也没有拆焊；
只有最终持续张手才释放。说明遮挡去抖已生效。

杯子长轴变化：

```text
焊接初期 long axis ≈ [0.067, 0.642, -0.763]
转腕后   long axis ≈ [-0.083, 0.959, 0.271]
目标     long axis ≈ [0, 0, 1]
```

圆柱轴已经明显从横向转向竖直，但 Z 分量只到 `0.271`，没有达到正式
竖直判据；该 trial 仍未成功。

手臂控制指标：

```text
腕任务误差 p90 = 41.31 mm
上臂方向误差 p90 = 6.41°
前臂方向误差 p90 = 9.08°
```

H1-2 指节质量已在所有摄像头任务中统一为 `30 g`；后续手抖问题若仍出现，
应直接看接触力/帧时遥测，不应再引入 Task 04 专用增益。

### 2026-11-29 Task 05 balltrashcan 正式成功

修改前检查点：
`checkpoint-20261129-event-snapshots`。

PyCharm 中运行的 Task 05 已按正式报告核验，不是只看窗口：

```text
task = balltrashcan
report success = true
completion = 44.271 s
simulation steps = 10625
camera frames = 886
right-hand valid frames = 469
grasp attach count = 2
grasp release count = 2
success criterion frames = 877-886
```

完成标记：

```text
outputs/paper_eval/camera30_20261128/_state/task_05_balltrashcan.done
status=success
```

正式判据首次成立（frame 877）时的球位置：

```text
ball = [0.468978, 0.203761, 1.257506] m
```

正式判据保持到 frame 886；trial 结束帧球位置为
`[0.484678, 0.202137, 1.162390] m`，不把成功瞬间位置误写成最终位置。

已有 trial 结束截图：

```text
outputs/paper_eval/camera30_20261128/snapshots/balltrashcan_h1_2_t0.png
```

该截图只能证明最终状态，缺少稳定抓取阶段。现在统一任务策略会在焊接成功
时自动保存 `grasp` 事件截图，在明确松手时保存 `release` 截图，trial 结束
继续保存最终截图；报告中的 `camera.event_snapshots` 记录事件、帧号和路径。

截图建议：

1. 稳定抓取后：证明物体确实在手指接触点/包络中；
2. 搬运到目标附近：证明目标任务正在发生；
3. 正式判据成立后：证明最终结果。

如果只能选一张，稳定抓取后的截图最有排障价值；但成功验收仍必须使用
最终报告和正式判据。

事件截图实现后的回归验证：

```powershell
E:\python3.11.7\python.exe -m unittest `
  tests.test_task_audit.CameraHandPolicyTests.test_ball_assist_welds_to_contacting_finger_not_hand_base `
  tests.test_task_audit.CameraHandPolicyTests.test_grasp_assist_requires_contact_confirmation_and_distance `
  tests.test_task_audit.CameraHandPolicyTests.test_manual_grasp_attaches_without_contact_but_stays_near_the_palm `
  tests.test_task_audit.CameraHandPolicyTests.test_grasp_event_snapshot_is_saved_and_recorded -v
```

根因是部分测试直接构造未初始化完整属性的策略对象，而截图方法直接读取新增
的 `event_snapshot_dir/event_snapshots`。方法现已对这两个字段使用兼容默认值。
针对性测试 `4/4` 通过，完整任务审计 `108/108` 通过，耗时 `26.691 s`。

任务 06 开始时，入口会继续传入 `snapshot_dir`，因此抓取任务无需额外参数
即可生成 `grasp`、`release` 和最终状态截图。

### 2026-11-29 论文实验图库分类

原先所有任务截图都写入同一个
`outputs/paper_eval/camera30_20261128/snapshots/`，写报告和论文时无法区分
任务、阶段和正式性。现在新增独立图库：

```text
F:\simulation_platform\paper_figures\
  task_01_pushcube\
  ...
  task_30_breadtoaster\
    process\start\    任务开始
    process\grasp\    真实接触建立抓取约束
    process\release\  明确张手释放
    final\            trial 结束状态
    legacy\           不能作为当前正式证据的旧截图
    README.md         状态、证据路径和图注模板
    status.json       机器可读状态
```

`devtools/run_camera_task.py` 现在自动创建对应任务目录，并把开始、抓取、
释放和最终截图分别传入稳定路径。根目录 `README.md` 与 `figure_index.csv`
自动汇总 30 个任务的状态和各类图片数量。

已有截图采用保守归档：

- Task 01–05 有正式完成标记，trial 结束图进入各自 `final/`；
- Task 04 的状态保持 `failed`，截图作为失败过程记录；
- Task 06–07 没有当前正式完成标记，旧图只进入 `legacy/`；
- Task 05 运行早于过程截图功能，不补造 `start/grasp/release` 图。

图库同步命令：

```powershell
E:\python3.11.7\python.exe devtools\paper_figures.py
```

当前结果：30 个任务目录、7 张历史截图归档；图片只作为过程证据，任务成功
仍以 JSON 报告中的正式判据为准。此次没有修改手臂映射、手部映射、碰撞、
摩擦、抓取约束或鼠标 picking。

截图构图也改为优先聚焦任务物体，而不是桌面坐标：有球时聚焦 `ball`，
否则依次选择方块、杯子、锅等；没有具名物体时才取可动物体中心或桌面。
这只改变取证相机目标，不改变物理与控制器。

回归测试：

```powershell
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v
```

结果 `112/112` 通过。此前的 Task 01–05 截图保持原样归档；新构图从下一次
现场运行开始生效。

#### Task 06 启动前问题与无效试次

首次启动发现 `paper_figures.task_paths()` 没有暴露 `process` 父目录，
摄像头入口在创建命令时触发 `KeyError`，仿真未启动。现已补齐该路径键并
增加回归断言；相关测试通过。

随后两次启动都没有形成有效 Task 06 trial：

- 第一次在标定前关闭窗口，日志始终为 `right=0/30, hands R=0`，
  仿真 8.5 s 后判失败；
- 第二次在场景 settle 阶段关闭窗口，未生成完整报告。

这两次不能用于评价 `ballmug` 的抓取策略。Task 06 仍为未完成，修复后必须
在窗口保持到标定完成并实际完成操作后再验收。

#### Task 06 杯子几何与判据修正

现场截图确认 `BallMug` 的 `mug` 由 `load_cylinder` 创建，视觉和碰撞都是
实心圆柱；旧判据也只要求球位于圆柱中心上方，不能证明球进入杯子。

现在改为 `load_hollow_cylinder`：外半径 `50 mm`、高 `100 mm`、壁厚和底厚
均为 `6 mm`、12 段；任务判据改为球心始终位于杯口以下，且球体水平方向
完整落在杯内壁以内。审计 oracle 同步改为把球放到杯内中心。

相关命令与结果：

```powershell
E:\python3.11.7\python.exe -m unittest `
  tests.test_task_audit.TaskChecksTests.test_ballmug_uses_an_open_cup_and_requires_the_ball_inside `
  tests.test_task_audit.TaskChecksTests.test_ballmug_is_evaluable_with_the_open_cup -v
```

`2/2` 通过：杯体为复合空腔几何，重置时判据不成立，球放入杯内后成立，
球停在杯口上方不成立。

修正后的现场窗口已确认杯体显示为开口容器。但本次运行 900 个摄像头帧中
人体/手检测始终为 `L=0 R=0`，右手标定保持 `0/30`，没有任何抓取动作；
45 s 仿真结束后报告为 `failed`，`grasp_attach_count=0`。因此这是摄像头
画面中无人导致的无操作试次，不是杯体或抓取策略失败。

空腔杯改为动态复合体后，旧初始中心 `z=0.42 m` 会让杯底嵌入桌面并导致
审计漂移 `0.73 m`。初始高度已改为杯底贴桌面的 `z=0.47 m`，球的球心高度
改为 `z=0.445 m`。完整任务审计最终 `114/114` 通过。

首次有效现场 trial 中，球心曾对准到 `9.15 mm`，但接触组始终为空或只有
小拇指，拇指/食指/中指未接触；45 s 后 `grasp_attach_count=0`，球被推移。
Task 05 使用专用掌心抓取布景，而 Task 06 仍走通用布景。

现为 Task 06 增加独立布景：按当前右手掌心和三指指尖计算球的可达抓取
中心，增加 `3 mm` 球碰撞壳；绿色杯右移 `0.10 m`、前移 `0.03 m` 并固定
直立。Task 05 的布景代码未改动。Task 06 布景与 Task 05 回归测试均通过，
完整审计 `115/115` 通过；等待摄像头复测。

专用布景后的有效现场 trial 中，最近球心误差为 `12.01 mm`，最后几帧短暂
出现“拇指 + 中指”接触，但 45 s 到时前没有形成完整包络：
`grasp_attach_count=0`。摄像头入口原先把默认 60 s 评测窗口硬编码为
45 s；现恢复为 `--max-sim-s 60 --max-wall-s 180`，成功判据和物理参数
不变。

随后抓取成功但球卡在杯口。单独落球实验和相机场景复现确认：共用空腔几何
的杯壁方块少了 `90 deg` 周向旋转，实际把径向长度伸向杯心，真实开口只有
约 `55 mm`，小于球碰撞直径 `56 mm`；视觉外径却是 `100 mm`。

`load_hollow_cylinder` 已把每个杯壁方块的朝向改为 `angle + pi/2`。修正后
真实落球从杯口上方自由下落到杯底，球心相对杯底为 `-16.0 mm`，正式判据
成立。该几何同时被垃圾桶和锅使用，完整任务审计现为 `115/115` 通过。

修复后的 Task 06 现场正式成功：

```text
success = true
completion = 26.542 s
steps = 6370
camera frames = 531
right-hand valid frames = 362
grasp attaches = 1
grasp releases = 1
success criterion frames = 522-531
final ball = [0.4223, 0.1607, 1.1483] m
final mug  = [0.4154, 0.1538, 1.1643] m
ball below cup centre = 16.0 mm
```

正式报告、完成标记和图片：

```text
outputs/paper_eval/camera30_20261128/vision_06_ballmug.json
outputs/paper_eval/camera30_20261128/_state/task_06_ballmug.done
paper_figures/task_06_ballmug/process/grasp/ballmug_h1_2_right_grasp_01_f0408.png
paper_figures/task_06_ballmug/process/release/ballmug_h1_2_right_release_02_f0520.png
paper_figures/task_06_ballmug/final/ballmug_h1_2_t0.png
```

之前中断试次生成的 `f0518` 抓取图和 `f0618` 释放图没有进入当前正式
报告，已移入 `paper_figures/task_06_ballmug/legacy/`，不得作为 Task 06
成功证据引用。

### 2026-11-29 Task 07 ballbimanual 正式成功

双手摄像头现场 trial 按正式报告成功：

```text
success = true
completion = 26.150 s
steps = 6276
camera frames = 523
success criterion frames = 514-523
success hold = 120 physics steps
final ball = [0.4656, -0.0789, 1.4685] m
```

任务判据要求球在身体中线 `|y| < 0.1 m`，且高于桌面 `0.15 m`；最终
`|y| = 0.0789 m`。报告记录左、右手两组过程图：左手在 frame 497 建立
抓取、frame 498 释放，右手在 frame 498 建立抓取，符合双手交接的现场
过程。鼠标 picking 模式仍为 `always`。

#### 跨胸 fallback 现场结果

摄像头试次完整生成报告：

```text
outputs/paper_eval/camera30_20261128/vision_04_uprearcup.json
outputs/paper_eval/camera30_20261128/telemetry_04_uprearcup_right.jsonl
status=failed
```

本次 fallback 触发 `77` 帧，控制指标相对上一轮：

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 腕任务误差 p90 | 205.23 mm | **27.56 mm** |
| 腕任务误差 max | 316.08 mm | 114.70 mm |
| 上臂方向误差 p90 | 27.52° | **4.92°** |
| 前臂方向误差 p90 | 72.13° | **7.77°** |

腕误差 p90 已接近前三项的 `21-23 mm`，上臂/前臂方向误差也回到单项任务
量级。用户反馈中“无法把手臂横在身前”的控制问题已经由遥测确认修复。

任务本身仍失败：摄像头 `678` 帧、右手有效 `441` 帧，杯子从
`[0.337, -0.003, 1.154]` 变为
`[0.492, -0.111, 1.166] m`，没有完成 `uprearcup` 扶正判据。下一阶段
问题已转到杯子接触、抓取和扶正，不再是手臂横摆或 IK 支路。

### 2026-11-29 Task 08 potbimanual 初始化抽动修正

Task 08 首次启动在摄像头初始化前失败：机器人静置期间锅被弹出。离线复现
显示 600 步初始化中手柄漂移 `0.205 m`；原测试只检查手柄约束存在，未检查
锅的静置稳定性。

现在仅对 `potbimanual` 在场景初始化静置期间临时固定锅和两个手柄的质量，
静置完成后恢复原质量和零速度；摄像头标定阶段继续由既有冻结机制保护。
回归新增锅直立与静置稳定断言，完整任务审计 `115/115` 通过。

首次失败没有完整 trial 报告，不能计入 Task 08 成败；修复后仍需摄像头
现场复测。

第二次复测发现报告在 `0.546 s`、有效手帧为 0 时即判成功，属于初始化假
成功：静置后恢复质量的首个物理段中，机器人前伸的手把锅顶起。为保留鼠标
picking，没有冻结锅；改为在 `potbimanual` 标定期间仅关闭机器人对锅和
两个手柄的碰撞。两侧均进入跟手状态、且机器人所有连杆离锅组至少 `5 mm`
后自动恢复碰撞，再允许真实抓取接触。该措施不改成功判据、物体质量或鼠标
控制能力。

现场随后指出原锅模型仍是低矮实心圆柱，手柄贴近桌面。Task 08 现已改为
真正的锅：外半径 `90 mm`、高 `130 mm`、壁厚/底厚 `8 mm`、12 段空腔锅；
锅底贴桌面，锅口高 `130 mm`，左右手柄固定在锅口两侧。新增几何测试检查
空腔、锅底高度、锅口手柄高度与左右分布；完整任务审计 `116/116` 通过。

进一步物理复现发现锅仍会自行弹起：刚性绑定把“子体相对父体的位移”错误
写进了子体局部坐标。约束建立时锚点不一致，求解器便施加强冲量。现已改成
标准固定约束：相对位姿写在父体局部坐标，子体锚点为零。带重力的 240 步
测试中锅保持直立且不触发成功；针对性测试通过。

该次 `29.200 s` 的完成由用户确认是鼠标拖动锅触发，不能计入 Task 08
正式成功。报告、完成标记、遥测和截图已改名移入 `legacy`，任务状态恢复为
`pending`。正式门控现要求左右机器人手在成功前 24 个物理步内分别真实接触
`handle_l` 与 `handle_r`；鼠标仍可拖动物体，但鼠标单独移动锅不能触发成功。

```text
invalidated mouse-only success
former completion = 29.200 s
reason = neither handle-contact success gate was satisfied
```

Task 08 修正后的有效现场 trial 保持 1200 个摄像头帧、60 秒仿真，锅最终
只抬升约 `4.2 cm`，未达到 `15 cm`，报告为 `failed`。按人工操作延时需求，
30 任务摄像头入口现把仿真窗口提高到 `120 s`、真实等待上限提高到 `300 s`；
成功判据与物理时长以外的参数均未改变。

启用长窗口后再次现场试跑；本次由用户关闭窗口，未生成完整报告。产生的
左右手抓取/释放过程图已移入 `legacy` 并标注 `interrupted`，Task 08 状态
保持 `pending`，不把中断试次或其截图算作成功。

该次中断试次的双侧遥测（各 1833 帧）进一步确认了锅被弹走的姿态原因：

- frame 1755-1762，左手掌心法向约为
  `[0.988, -0.123, -0.093]`，与竖直方向夹角约 `95 deg`，掌面基本朝向机器人
  侧面；右手掌心法向约为 `[0.523, -0.034, 0.851]`，夹角约 `32 deg`；
- 左手在 frame 1762 的欧拉角约 `[-11.1, 13.9, 81.4] deg`，右手约
  `[-172.8, 30.7, -45.8] deg`，两手没有形成镜像对称的夹持姿态；
- frame 1763/1767 的约束父连杆分别是 `L_hand_base_link` 和
  `R_hand_base_link`，说明仍由掌根/手基座带锅，不是两侧手柄上的指腹锚点；
- frame 1768-1780 左右手欧拉角发生数十度到百余度突变，接触约束与
  手腕姿态同时变化，锅因此被弹出。

结论：锅的几何和初始化约束已修正，但当前的双手接近方式仍是“手背/掌根从
两侧挤锅”，不是“左手指腹夹左柄、右手指腹夹右柄”。新的成功门控要求
左右手在 24 个物理步内分别真实接触左右手柄，只有该条件与正式锅高度判据
同时成立才计成功。

复核该 1833 帧遥测还确认：左右手约束同时存在的区段为 frame 1767-1786，
此时锅高度判据在 frame 1778-1802 连续成立 25 个摄像头帧。因此手确实把锅
抬到了桌面以上至少 `0.15 m`；但约束父连杆是 `L_hand_base_link` /
`R_hand_base_link`，左手绑到 `handle_r`、右手绑到锅体，仍不是合格的双侧
手柄夹持。该证据不能转化为正式成功。

Task 08 现改为专用双臂夹持：左右手、腕或前臂任一处真实接触锅/手柄，
双侧持续 6 个物理步后，以其中一个实际接触连杆和接触点建立单点固定约束；
夹持期间关闭该锅组与机器人之间的重复碰撞，避免约束和碰撞互相拉扯。通用
`hand_base_link` 抓取路径对 Task 08 已禁用。鼠标仍可拖动物体，但没有该双臂
夹持约束时不能通过成功门控。完整任务审计 `118/118` 通过。

首次现场验证发现双手张开/闭合识别短时跳变会拆夹并立即重新夹住，造成锅
再次抖动。正式 trial 现已改为：一旦双臂夹持建立，就保持到成功或窗口关闭；
结束流程再删除约束并恢复碰撞，避免反复夹放。

Task 08 的 `35.050 s` trial 使用了接触门控后的 proxy 吸附约束，按用户
要求不计完整成功，统一记为 `partial_proxy`。该 trial 中锅从
`z=1.1793 m` 抬到 `z=1.3379 m`，高于桌面 `0.2436 m`，说明双臂夹持与
高度控制有效；但它不是完整的纯物理双手夹取，不能进入 30 任务正式成功率。
报告已改名为
`vision_08_potbimanual.partial_proxy_arm_clamp_20261129.json`。

### 2026-11-29 Task 09 通用抓取锚点修正

Task 09 `pottomato` 首轮结果满足番茄相对锅的位置判据，但用户现场确认
番茄被吸附到手外。报告显示本轮抓取 `2` 次、释放 `1` 次，约束父连杆是
`R_hand_base_link`，且 `grasp_constraint_anchor_world=null`；根因是通用抓取
路径固定把父连杆设为掌根，没有使用实际手指接触点和接触连杆。

通用抓取现统一选择同侧真实接触连杆，顺序为指腹 > 手掌 > 腕 > 前臂，
并以 PyBullet 的 `contact[5]` 实际接触点建立约束。首轮报告、遥测和截图已
降级到 `legacy`，Task 09 状态恢复为 `failed`，等待修复后重测。

### 2026-11-29 通用抓取改为稳定接触点双表面锚定

用户进一步明确：稳定抓取时必须把物体表面焊在**当次真实接触点**，不能使用
预置固定点，也不能退到手腕或前臂。检查发现上一版虽然已使用 `contact[5]`，
但通用物体仍允许优先选择腕/前臂作为父连杆，而且只比较相邻物理步的父连杆
局部锚点，无法确认物体表面上的接触位置同样稳定。

修改内容：

- 通用物体的抓取锚点只接受手指或手掌接触，优先选择指腹；腕、前臂和掌根
  不再可作为通用物体验证通过的抓取锚点。
- 同时对真实接触点计算父连杆局部坐标和物体局部坐标。父连杆局部位置或
  物体表面局部位置任一项超过 `BALL_GRASP_ANCHOR_DRIFT_M` 即重新稳定计数。
- 达到确认步数后，以同一帧的真实世界接触点建立固定约束；父体和物体两侧
  的约束局部坐标均由该接触点反算，不读取任何预置焊接点。
- 遥测新增 `grasp_candidate_anchor_object_local`，便于复核接触点是否落在
  物体表面且保持稳定。
- 新增测试覆盖“腕/前臂接触不得挂接”和“真实食指接触点同时换算到手指与
  物体局部坐标”的完整路径。

根因证据：无效首轮报告
`outputs/paper_eval/camera30_20261128/vision_09_pottomato.invalid_handbase_success_20261129.json`
的父连杆为 `R_hand_base_link`，锚点为 `null`；对应遥测和截图已移入
`legacy`。

运行命令与结果：

```text
E:\python3.11.7\python.exe -m unittest tests.test_task_audit.CameraHandPolicyTests.test_generic_grasp_welds_the_stable_contact_on_both_surfaces -v
Ran 1 test / OK

E:\python3.11.7\python.exe -m py_compile devtools\task_eval.py tests\test_task_audit.py
exit=0

E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v
Ran 120 tests / OK
```

当前代码基线：分支 `restore/arm-1aaabb2`，HEAD `bc598b7`，本次修改尚未
提交。修改后尚未进行摄像头现场测试，因此 Task 09 仍不能记为成功；必须
重测并检查正式报告中约束父连杆为实际指腹/手掌、世界锚点非空、物体在锅
上方保持 120 个物理步。

### 2026-11-29 Task 09 正式门控补齐

复核发现上一版 `grasp_contact_link_priority()` 仍把任何名称含 `hand`
的连杆视为 3 分，而通用抓取门槛也是 3 分；因此 `R_hand_base_link` 仍可能
通过，和“只允许手指或手掌”的约束不一致。正式 trial 也没有任务级门控，
旧报告即使使用手基座 proxy，仍会被顶层 `success=true` 接收。

本次只修改通用接触锚点和 Task 09 成功验收：

- 指腹/中间指节优先级为 5，其他手指连杆为 4，明确 `*_hand_palm_link`
  为 3；`hand_base_link`、腕和前臂为 0，不能参与通用锚点选择。
- Task 09 只有同时满足“右手正在跟踪、proxy 约束仍活动、对象为 tomato、
  父连杆为实际手指/手掌、世界接触锚点非空且有限”才允许正式成功。
- 报告和逐帧遥测新增 `grasp_constraint_anchor_valid`，遥测同时明确
  `grasp_constraint_proxy`。鼠标 picking 保持常开，但鼠标单独移动不能
  产生上述约束，因此不能触发 Task 09 正式成功。

14:27 的最新文件
`outputs/paper_eval/camera30_20261128/telemetry_09_pottomato_right.jsonl`
只有 1128 帧且没有完整报告；全程 `contacts=0`、
`grasp_candidate_steps=0`，后半段手部与手臂输入均无效。这是没有形成接触
即中断的试次，不属于可供评价的抓取失败。

运行验证：

```text
E:\python3.11.7\python.exe -m py_compile devtools\task_eval.py tests\test_task_audit.py
exit=0

E:\python3.11.7\python.exe devtools\check_gbk_safe.py --strict
exit=0

E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v
Ran 121 tests / OK
```

14:27 中断试次只留下的开始图已从 `process/start/` 移入
`legacy/interrupted_no_contact_20261129_pottomato_h1_2_right_start_t0.png`。
Task 09 当前仍记为 `failed`，代码修复尚待摄像头正式 trial 验证。

### 2026-11-29 Task 09 锅固定到 Task 05 垃圾桶位置

用户要求 Task 09 的锅不能移动，并与 Task 05 垃圾桶使用同一桌面位置。
任务源码的对象 key 是 `pot`；Task 05 正式报告的垃圾桶初始位置为
`[0.5013, 0.1891, 1.1894]`。锅高 `0.12 m`，所以复用 x/y
`[0.5013, 0.1891]`，z 使用 Task 09 当前桌面高度加锅半高 `0.06 m`。

只在摄像头 Task 09 的场景准备末尾放置并固定锅：设置 `mass=0`、清除基座
速度。场景报告记录在 `camera_pottomato_setup`。通用任务源码、手臂、手腕、
Dex 手部映射、鼠标 picking 和 Task 05 均未改动。

新增
`SceneLayerTests.test_camera_pottomato_fixes_pot_at_balltrashcan_position`，
断言锅的 x/y 与 Task 05 垃圾桶一致、落在当前桌面上、质量为 0，并且再推进
240 个物理步仍不移动。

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

16:19 的无接触试次和 16:27 的 21 帧 `startup hold` 试次已分别归档；
Task 09 仍无新的正式成功报告，状态保持 `failed`。

### 2026-11-29 Task 09 接触与滚动参数对齐 Task 05

16:58 试次仍为 `contacts=0`、`grasp_candidate_steps=0`，说明焊点代码未收到
真实接触。番茄滚动明显，原因是缺少 Task 05 球的阻尼和碰撞壳参数。

现在 Task 05 球与 Task 09 番茄共用：

```text
lateralFriction=2.0
rollingFriction=0.12
spinningFriction=0.03
linearDamping=0.30
angularDamping=1.00
ballistic padding=3 mm
```

Task 09 固定锅的侧摩擦改为 Task 05 垃圾桶的 `1.2`。其他任务不套用该
动态参数，避免改变 `uprearcup` 的已验证倾倒行为。

```text
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v
Ran 122 tests / OK
```

Task 09 番茄半径随后从 `0.020 m` 调到 `0.025 m`；碰撞壳同步为
`25 mm` 原始半径加 `3 mm` padding。相关场景与成功判据测试通过，完整
`tests.test_task_audit` 为 `122/122 OK`。

### 2026-11-29 Task 09 抓取候选锁定与锅中心判据

17:19 试次显示候选父连杆在真实手指 `43/48` 之间交替。每次切换都会清零
抓取稳定计数，导致用户视觉上已握住番茄但迟迟不挂接。现在只要原候选手指
仍有同优先级真实接触，就保持该手指；接触消失才重新选择。

任务成功判据按锅面投影判定：番茄中心横向距锅中心小于锅半径 `0.08 m`，
且高于锅面，就算完成；锅边也算。新增相同优先级接触锁定和锅面范围判据测试。

```text
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v
Ran 123 tests / OK
```

17:27 试次中，番茄候选已达到 `8/12`、`11/12` 次，但接触在通用确认完成前
消失。番茄现使用与 Task 05 球相同的 `6` 次真实接触确认。完整测试仍为
`123/123 OK`。

Task 10 `pottray` 已确认路由到 `DualCameraPolicy`。左右手分别执行相同的
真实接触抓取策略，可各自焊在锅表面；托盘明确从抓取候选中排除。

最新试次左右手候选分别达到 `9/12` 次后丢失。Task 10 的锅现使用 `6` 次
真实接触确认；托盘质量设为 `0`，固定在 Task 05 垃圾桶 x/y
`[0.5013, 0.1891]`。新增测试确认托盘 240 个物理步不移动。

Task 10 锅的约束父连杆现允许同侧任意手臂 link，包括手指、手掌、手腕、
前臂、上臂和肩部；锚点仍取该帧真实 `contact[5]`。该放宽只对 Task 10
锅生效。

### 2026-12-02 相机手臂丢失后的软恢复

Task 10 正式成功报告用时 `67.604 s`。末段右臂有 `147/339` 帧完全没有
可用 pose 手臂点，同时进入 `held`；右腕目标与实际误差 p95 升至
`243.1 mm`，超过左臂的 `86.6 mm`。恢复帧存在超过 `25 cm` 的目标跳变，
即使常规 `40 mm` 限速仍会让 IK 追不上。

现在单帧手臂目标丢失时，命令基准直接对齐机器人实际腕点。重新获得姿态后
先按 `10 mm/相机帧` 限速恢复 `8` 帧，再回到常规速度。遥测记录
`tracking_recovery_frames`。

```text
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v
Ran 126 tests / OK
```

### 2026-12-02 30 场景统一 H1-2 摩擦参数

此前只有 Task 05 球和 Task 09 番茄保留 H1-2 的强接触参数，其余相机任务
仍使用 `rollingFriction=0.01`、`spinningFriction=0.05` 且没有统一阻尼，
所以 GR1-T2 下的球容易滚动。

`reinforce_hand_object_contacts()` 现对每个相机任务的所有动态物体统一设置：

```text
lateralFriction=2.0
rollingFriction=0.12
spinningFriction=0.03
linearDamping=0.30
angularDamping=1.00
```

固定容器仍使用 `lateralFriction=1.2`。完整
`tests.test_task_audit` 为 `126/126 OK`。

随后固定任务物体和桌面也统一改为强侧摩擦 `2.0`，移除固定容器
`lateralFriction=1.2` 的例外。完整测试仍为 `126/126 OK`。

### 2026-12-02 GR1-T2 穿模与右臂不可达目标

修改前检查点：
`checkpoint-20261202-2115-before-gr1-collision-arm-residual`，
提交 `749e0b3`。

最新 GR1-T2 Task 05 遥测
`outputs/paper_eval/camera30_20261128_gr1_t2/telemetry_05_balltrashcan_right.jsonl`
共 `966` 帧。根因有两处，不是 Dex/手臂映射被改：

1. 球任务碰撞过滤原本只适用于 H1-2 的轻量指腹策略，却同时套到了
   GR1-T2。GR1-T2 右手的 11 个手关节中只保留 `thumb_distal` 和四根
   `*_intermediate`，`r_hand_base_link`、拇指近端和四根手指近端都被关闭。
   因此手掌和近端指节可以穿过球。43 个真实接触帧也确实只落在保留的
   5 个 link 上。
2. 最后四分之一 `724-966` 帧中，相机手臂输入 `238/242` 帧仍有效，
   但腕目标与实际位置 p95 误差为 `236.7 mm`，IK
   `solution_residual_mm` p95 为 `234.5 mm`。旧逻辑只处理“输入丢失”，
   没有处理“输入有效但目标解不出来”。

修改：

- 球任务中，GR1-T2 的 12 个手部 link（11 个关节 link 加
  `r_hand_base_link`）全部保留碰撞；H1-2 仍使用原指腹过滤。
- IK 残差超过 `100 mm` 时拒绝该帧解，恢复求解前实测关节姿态，保留上一帧
  手臂指令，并把命令基准拉回实测腕点；随后按现有 `10 mm/相机帧`
  软恢复。遥测新增 `solution_rejected` 和 `solution_rejected_frames`。
- 不修改 MediaPipe、Dex、腕部或手指映射。

验证：

```text
E:\python3.11.7\python.exe -m py_compile devtools\task_eval.py tests\test_task_audit.py
exit=0

定向 CameraHandPolicyTests: Ran 4 tests / OK
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -v
Ran 128 tests / OK

$env:PYTHONPATH='F:\simulation_platform\src;F:\simulation_platform\devtools'
E:\python3.11.7\python.exe -m unittest discover -s tests -q
Ran 742 tests: 741 passed, 1 error, 15 skipped

GR1-T2 Task 05 无摄像头初始化检查：
kept 12 expected 12 missing [] extra []
```

全套唯一错误是原有
`test_native_control_alignment.test_camera_both_sides_use_paper_solver_and_replay_accepted_commands`
导入可选依赖 `pinocchio` 失败；当前 Python 环境未安装该包，与本次改动文件无关。

尚未做摄像头现场重测，因此本次只证明代码路径和回归测试通过，不能据此声明
GR1-T2 Task 05 已成功。

### 2026-12-02 GR1-T2 Task 05 首帧退出与地面球

修改前检查点：
`checkpoint-20261202-2122-before-task05-startup-fix`，
提交 `43616bb`。

用户现场日志
`C:\Users\王宪雨\.codex\attachments\1cccc5a0-9310-4e9f-be0c-3406a6624583\已粘贴的文本.txt`
显示两个独立根因：

1. 上一版新增的 IK 残差护栏在 `_read_frame()` 中引用了不存在的 `env`，
   摄像头第一帧触发
   `NameError: name 'env' is not defined`，GUI 随即关闭。
2. Task 05 的 `_place_balltrashcan_camera()` 用大写 `R_hand_base_link`
   查找 GR1-T2 的 link，但 PyBullet 实际返回小写 `r_hand_base_link`。
   函数在未找到 4 个目标 link 时静默返回，导致球停留在初始地面
   `z=0.03 m`，而垃圾桶在桌面 `z=1.091 m`。机器人启动后的正常姿态调整
   会碰走地面的球。

修改：

- IK 残差护栏改用 `self.env`。
- Task 05 预抓取摆球改为大小写无关的 link 匹配；H1-2 和 GR1-T2
  都使用同一逻辑。
- 新增 GR1-T2 SceneLayer 测试，要求
  `camera_balltrashcan_setup` 存在、球位于桌面预抓取点。

失败试次没有正式报告，只生成 1 帧遥测和开始图，已分别归档到：

```text
outputs\paper_eval\camera30_20261128_gr1_t2\legacy\
  telemetry_05_balltrashcan_right.invalid_startup_crash_20261202_211725.jsonl
paper_figures\gr1_t2\task_05_balltrashcan\legacy\
  balltrashcan_gr1_t2_right_start.invalid_startup_crash_20261202_211725.png
```

验证：

```text
E:\python3.11.7\python.exe -m py_compile devtools\task_eval.py tests\test_task_audit.py
exit=0

定向 Task 05 / GR1 测试: Ran 3 tests / OK
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -q
Ran 130 tests / OK
```

GR1-T2 场景测试实际输出：

```text
[scene] camera balltrashcan: ball pre-grasp [0.431, -0.182, 1.006];
trashcan fixed
```

无摄像头 `_read_frame()` 回放测试已纳入
`CameraHandPolicyTests.test_camera_frame_read_uses_the_policy_environment`：
35 帧全部执行完成，不再出现 `NameError`。

启动保持 240 个物理步：

```text
ball_start=[0.4182, -0.1833, 1.0459]
ball_end  =[0.4182, -0.1833, 1.0459]
drift_mm = 0.0
table_top_m = 1.0159
on_table = True
```

项目混合运行环境的全套测试当前仍受依赖 ABI 问题影响：`teleop-pin`
中的 `nlopt` 按 NumPy 1.x 编译，而当前 NumPy 为 2.4.6；同时该环境缺
`h5py`。因此全套不能作为本次干净通过证据。与本次改动直接相关的
`tests.test_task_audit` 为 `130/130 OK`。

尚未重新启动摄像头现场测试，因此不能据此声明任务完成。

### 2026-12-02 GR1-T2 Task 02 遗留运行锁

Task 02 启动时报：

```text
[Errno 17] File exists:
...camera30_20261128_gr1_t2\_state\camera30.lock
```

锁内容为 `pid=13632 task=2`。检查确认 PID `13632` 已退出，Task 02
报告已正常生成且 `success=true`、完成时间 `13.008 s`，
`task_02_pickcube.done` 也已存在，因此不是并发运行，而是进程退出前未清锁。

修改：

- 启动前解析锁文件 PID；Windows 使用
  `OpenProcess + GetExitCodeProcess` 判断进程是否仍存活。
- 锁主已退出时，将旧锁改名为
  `camera30.lock.stale-YYYYMMDD-HHMMSS`，再创建新锁。
- 锁主仍存活时仍抛出 `FileExistsError`，保持单任务顺序执行。

本次遗留锁已归档为
`outputs\paper_eval\camera30_20261128_gr1_t2\_state\camera30.lock.stale-20261202-2142`，
当前 `camera30.lock` 已清除。

验证：

```text
RunnerLockTests: Ran 3 tests / OK
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -q
Ran 133 tests / OK
```

Task 02 正式报告为 `success=true`、完成时间 `13.008 s`，且
`task_02_pickcube.done` 存在；其图库状态已按正式证据从 `running`
回填为 `success`。

### 2026-12-02 GR1-T2 Task 03 初始方块落在盘内

Task 03 是 `pickplacecube`：右手用拇指/食指夹起方块，再放到目标盘上。

首轮正式报告显示 `success=true`、用时 `7.087 s`，但检查场景后发现
初始方块中心与盘心只有 `53.7 mm`，视觉上已经在盘内；142 帧遥测中
`contacts=0`、`grasp_constraint_active=false`。因此该试次是初始重叠导致的
假成功，已作废并移入 `legacy`：

```text
outputs\paper_eval\camera30_20261128_gr1_t2\legacy\
  vision_03_pickplacecube.invalid_initial_overlap_20261202_214755.json
  telemetry_03_pickplacecube_right.invalid_initial_overlap_20261202_214755.jsonl
paper_figures\gr1_t2\task_03_pickplacecube\legacy\
  pickplacecube_gr1_t2_right_start.invalid_initial_overlap_20261202_214755.png
  pickplacecube_gr1_t2_final.invalid_initial_overlap_20261202_214755.png
```

对应 `.done` marker 也已改名为
`task_03_pickplacecube.invalid_initial_overlap_20261202_214755.done`。

根因：目标间距先被正确设置为 `152 mm`，随后 IK 可达性重排把方块和盘子
当成两个独立物体分别向机器人方向移动：

```text
cube moved 40 mm
plate moved 70 mm
final center spacing 53.7 mm
```

修改：

- Task 03 在 IK 重排后检查方块与盘心间距，最小要求 `100 mm`。
- 若间距不足，在真实 IK 可达域内重新搜索盘子位置；GR1-T2 当前解为：

```text
cube=[0.3781, -0.0738, 1.0359]
plate=[0.3405, 0.0295, 1.0210]
spacing=110 mm
cube IK residual=17.2 mm
plate IK residual=17.5 mm
criteria_at_reset=False
```

- 该重定位只用于 `camera_pickplace_spacing`，并记录
  `camera_pickplace_final_spacing`，不影响其他任务。

验证：

```text
定向 pickplace 测试: Ran 2 tests / OK
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -q
Ran 134 tests / OK
```

修复后重测已生成正式 JSON：`success=true`、完成时间 `97.142 s`，
方块初始与盘心间距 `110 mm`，最终进入盘子范围；Task 03 正式状态为
`success`。

### 2026-12-03 GR1-T2 Task 04 圆柱轴倾角判据

用户现场确认杯子当前姿态可以认为已经立起。检查遥测末帧：

```text
cup position = [0.343689, 0.219864, 1.180635]
quaternion   = [0.196779, -0.141646, 0.733872, 0.634544]
cylinder local +Z in world = [0.109060, -0.457630, 0.882429]
tilt from vertical = 28.06 deg
```

旧判据使用欧拉角 `roll/pitch < 0.2 rad`，把 yaw 变化混进了“是否立起”的
定义。现改为直接计算圆柱局部 `+Z` 轴与世界 `+Z` 的夹角，阈值取用户确认的
`30 deg`；同时要求杯子中心高于当前桌面 `20 mm`，不再使用场景抬升前的
绝对高度 `z > 0.42 m`。

当前试次只有 842 帧遥测，没有正式 JSON，因此不能直接改成成功。遥测中
`28.06 deg` 已连续保持 77 个相机帧，但该试次已按中断试次归档：

```text
outputs\paper_eval\camera30_20261128_gr1_t2\legacy\
  telemetry_04_uprearcup_right.incomplete_no_report_20261203_134703.jsonl
paper_figures\gr1_t2\task_04_uprearcup\legacy\
  uprearcup_gr1_t2_right_start.incomplete_no_report_20261203_134703.png
```

验证：

```text
TaskChecksTests.test_uprearcup_accepts_a_bounded_cylinder_tilt
Ran 1 test / OK

E:\python3.11.7\python.exe -m unittest tests.test_task_audit -q
Ran 135 tests / OK
```

修复后重测生成正式 JSON：`success=true`、完成时间 `43.000 s`，
末帧圆柱轴倾角 `20.40 deg`，Task 04 正式状态为 `success`。

### 2026-12-03 GR1-T2 Task 06 最好试次与证据覆盖修复

Task 06 进行了两次实验，用户确认取最好一次。第一次有效试次中，操作者
只用鼠标把异常掉落的初始球复位到桌面；后续抓取、移动和放入杯子由机器人
完成。该试次记录为：

```text
success=true
completion_time_s=56.737
steps=13617
camera_frames=1135
grasp_attach_count=2
grasp_release_count=2
final ball=[0.3649, 0.0418, 1.0469]
final mug =[0.3696, 0.0538, 1.0659]
```

6 张最好试次截图均已保留。原始完整 JSON/遥测在第二次同名运行中被覆盖，
因此不能伪造恢复。已从 Codex 会话日志提取确认字段，保存为：

```text
paper_figures\gr1_t2\task_06_ballmug\best_trial_recovery.json
```

该摘要明确标记 `formal_trial_report=false`。第二次失败试次的 JSON、
遥测、marker 和开始截图已分别归档到 `legacy`。

根因：`_place_ballmug_camera()` 对 GR1-T2 的 `r_hand_base_link`
仍使用大写查找并提前返回。现已改为大小写无关，新增 GR1 场景测试，
验证球在桌面预抓取点且启动保持 240 步不离开桌面。

同时修复实验证据覆盖：`run_camera_task.py` 现在启动新 trial 前，在持锁
状态下把旧 JSON、遥测和所有阶段截图改名为
`previous_YYYYMMDD_HHMMSS` 并移入 `legacy`。以后重复实验不会覆盖上一轮。

验证：

```text
RunnerLockTests + GR1 ballmug tests: Ran 6 tests / OK
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -q
Ran 137 tests / OK
```

Task 06 的状态按用户确认的“最好一次”记为 `success`；状态文件中的报告
指向恢复摘要而不是原始正式 JSON，避免把恢复摘要冒充完整原始报告。

### 2026-12-03 GR1 单侧任务未使用左臂停放

用户重新打开 Task 06 时，机器人左手伸进绿色杯子。FK 对比确认不是摄像头
映射问题，而是 GR1 的加载中性姿势：

```text
loaded left wrist = [0.3207, 0.1972, 1.0530]  # 在杯子上方
zero   left wrist = [0.0235, 0.2267, 0.7604]  # 垂在身体侧边
```

加载姿势的左肘为 `-1.218 rad`，使未使用左臂前伸到任务区域。现在
`--side left/right` 的 GR1 摄像头单侧任务会把另一侧 7 个手臂关节归零；
`--side both` 的双臂任务不调用该逻辑。右手控制、手部映射和双臂抓取均未改。

新增测试验证：左臂 7 关节归零、右臂关节逐位不变。离屏复核图：

```text
outputs\tmp_task_eval\task06_gr1_left_arm_parked.png
```

验证：

```text
GR1 left-arm park + ballmug scene tests: Ran 2 tests / OK
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -q
Ran 138 tests / OK
```

### 2026-12-03 GR1 Task 09 右臂失去控制与可达番茄起点

用户反馈 Task 09 运行时右小臂无法控制。Task 07/08 正式成功已确认：

```text
Task 07 ballbimanual: 62.413 s
Task 08 potbimanual:   8.254 s
```

Task 09 最新失败基线共 164 个相机帧：

```text
right arm valid: 143 / 163
held frames:       15 / 163
solution residual p50 / p95: 34.9 / 96.3 mm
wrist target error p50 / p95: 53.4 / 108.5 mm
target jumps p95 / max: 52.9 / 178.4 mm
grasp events: 0
```

因此不是 MediaPipe 完全丢手，也不是右臂映射失效。场景报告进一步显示，
番茄初始位置的右臂 IK 残差为 `86.3 mm`，锅为 `13.8 mm`；右臂从开局就在
追一个不舒服/近似不可达的番茄点。

网格搜索 GR1 右臂可达区域后，选择番茄起点：

```text
tomato start = [0.325, -0.025, table_top + 0.03]
IK residual  = 7.7 mm
pot          = 固定 Task 05 垃圾桶 x/y [0.5013, 0.1891]
criteria_at_reset = false
```

修改仅作用于 GR1 的 `camera_pottomato_setup`，并写入
`tomato_position_m`、`tomato_position_source` 和
`tomato_start_ik_residual_mm`。H1-2 原场景、右臂映射、手腕映射和 Dex 手部
映射均未改。

验证：

```text
GR1 Task 09 tomato + pot + left-arm park tests: Ran 3 tests / OK
E:\python3.11.7\python.exe -m unittest tests.test_task_audit -q
Ran 139 tests / OK
```

Task 09 当时仍为 `failed`，随后由下一条恢复记录收口。

### 2026-12-03 GR1 Task 07-10 结果收口

正式 JSON：

```text
Task 07 ballbimanual: success, 62.413 s
Task 08 potbimanual:  success, 8.254 s
Task 10 pottray:      success, 42.225 s
```

Task 09 最新试次在写正式 JSON 前退出，但遥测已经完整证明判据成立：

```text
camera frames = 387
success frames = 47
longest continuous success range = frames 345-387
minimum success hold = 516 physics steps (>120)
proxy constraint active frames = 111
attachments:
  frame 128 R_middle_intermediate [0.459201, -0.035103, 1.04838]
  frame 254 R_index_intermediate  [0.430634, -0.117022, 1.05894]
```

用户确认番茄停在锅面边缘但未掉落，按本次任务判据算在锅面上。已生成
明确标记 `formal_trial_report=false` 的遥测恢复摘要：

```text
paper_figures\gr1_t2\task_09_pottomato\best_trial_recovery.json
```

Task 09 状态记为 `success`，但不冒充原始完整 JSON。Task 10 有完整正式
报告、双腕遥测、开始/双手抓取/双手释放/结束截图。

### 2026-12-04 三台机器人 90 个入口与 G1 腕姿顺序

保留原有 30 个 `task_NN_<task>.py` 作为默认 GR1-T2 入口，新增 30 个
`h1_2_task_NN_<task>.py`。H1-2 入口固定传入 `--robot h1_2`，直接运行
无需 PyCharm Script parameters；GR1-T2 入口保持原行为和参数。

当前入口数量：

```text
GR1-T2: 30
H1-2:   30
G1:     30
总计:   90
```

新增 `g1_task_NN_<task>.py`，固定传入 `--robot g1`。同时修正 G1 摄像头
腕姿调用顺序：`run_arm_quickcheck.py` 在首遍 `solve()` 同时传入位置和姿态；
原任务入口先做位置、再调用 `refine_orientation()`。离屏同输入对比为：

```text
quickcheck 顺序: 40 deg input -> 35.7 deg turn, orientation error 4.3 deg
task 旧顺序:     40 deg input -> 14.1 deg turn, orientation error 26.3 deg
```

因此 `camera_first_pass_orientation()` 现在只对 G1 hand-base 使用
quickcheck 顺序，并在该路径跳过第二次 `refine_orientation()`。H1-2、
GR1-T2 仍保持原来的 position-first + refine 顺序。

G1 的「约 90 度掌框偏置」其实是**同一次约定修正被补了两遍**，不是安装差。现在：

- G1 可见掌框不能用 `compute_hand_frame()` 的原始三轴：那个三轴是
  「指向前 / 拇指 / fingers×thumb」，只有在拇指躺在掌面内时才等于掌面轴。
  这个手的拇指朝**掌面外**长（右手 `thumb_2` 在 `y=+65 mm`、左手 `-65 mm`；
  两根手指沿 z 分开、绕 +Z 弯曲），于是 `fingers×thumb` 落在指间张开轴上，
  与掌面差 90 度。
- 哪一面是掌心：掌面网格 87 × 42 × 88 mm（Y 最薄，所以掌面/手背是 ±Y 两个面），
  两根手指弯向 +Y，拇指也从 +Y 一侧伸出来 —— **右手掌心 +Y、左手掌心 -Y**。
- 桥的操作者掌框语义（已由 h1_2 / gr1_t2 现场验证，见
  `docs/multi-robot-arm.md` §8.26.4 的 180 度 roll）：第三列 = `fingers×thumb`，
  它在右手给**手背**、在镜像的左手给**掌心**。所以 G1 的存储帧第三列也必须
  右手 = 手背、左手 = 掌心，两侧都落在 **-Y**；第二列是掌面内的指间轴 **+Z**。
- 实现：`G1_PALM_FRAME`（左手）/ `G1_PALM_FRAME_RIGHT`（再绕手指轴翻 180 度），
  由 `g1_palm_frame(side)` 选。两侧镜像 + 桥的左右不对称合起来，两只手存下来的
  存储帧是同一个 `[+X, +Z, -Y]`（`test_g1_palm_frame_uses_the_mesh_axis_with_the_right_side_rolled`）。
- 这个置换只做一次（`_measure_reference_hand_frame`），**下游不许再补一次**。
  曾经的做法是「把操作者中性掌框映射到 G1 当前可见中性掌框」
  （`hand_frame_from_operator()` / `set_hand_neutral()`），再只叠加相对旋转。
  那等于把绝对掌框目标降级成「相对启动姿势」，屏幕上就是手掌相对你的
  手掌固定偏了 90 度、而且整场不消失（2026-12-05 现场：手举到镜头前竖直、
  掌心对着相机，G1 手掌仍是横的）。
- 现在三台走同一条绝对口径：`hand_frame_target()` 出来的操作者掌框直接进
  `hand_target_orientation()`。`hand_frame_from_operator()` /
  `set_hand_neutral()` / 任务侧的 `camera_g1_hand_frame_from_relative()`
  与 `initial_visible_hand_frame_base` 全部删除。
- `PyBulletArmIK.hand_frame_at_ee()` 是 `hand_target_orientation()` 的纯运动学
  逆：`hand_frame_at_ee(side, hand_target_orientation(side, F)) == F` 就是这条
  链路的合同，`test_every_robot_keeps_the_operator_palm_axes_absolute` 对三台
  逐一断言（差一次轴向置换就会差 90 度）。现场取证工具：
  `devtools/probe_hand_absolute_map.py`（离屏，不用摄像头/MediaPipe）。

「操作者静止时 G1 手腕自己慢慢转」那次的反馈累积路径保持撤销状态：目标只由
本帧输入算，不读上一帧目标当乘法基准。

第一次 G1 版本中已验证的 PushCube 桌面布局也已恢复：方块/目标位于右臂
可达区，桌面同步左移并跳过圆形半径二次收拢。离屏结果：

```text
table top = 0.811 m
cube      = [0.274, -0.150, 0.831]  IK 6.9 mm
target    = [0.274, -0.050, 0.816]  IK 25.3 mm
criteria_at_reset = false
```

遥测新增 `wrist_joints_rad`，现场可直接核对 roll/pitch/yaw。

验证：

```text
python -m compileall -q devtools\task_entries
OK

入口 manifest + 固定 H1-2/G1 参数测试: 3 tests / OK
入口计数: task=30 h1_2=30 g1=30 total=90

E:\python3.11.7\python.exe -m unittest tests.test_task_audit -q
Ran 143 tests in 62.782s / OK

pytest tests/test_arm_ik_multi_robot.py tests/test_arm_realtime_bridge.py -q
257 passed, 199 subtests passed in 111.13s

E:\python3.11.7\python.exe devtools\check_gbk_safe.py --strict
GBK safety [OK]
```

2026-12-05 绝对掌框（§8.26 那条 G1 90 度的收尾）：

```text
E:\cache\envs\teleop-pin\python.exe devtools\probe_hand_absolute_map.py
[h1_2  ] left  control frame  10.90 deg | palm-to-camera  72.78 deg  at_limit
[h1_2  ] right control frame   8.07 deg | palm-to-camera  71.03 deg  at_limit
[gr1_t2] left  control frame  10.31 deg | palm-to-camera  65.23 deg  at_limit
[gr1_t2] right control frame   9.08 deg | palm-to-camera  52.31 deg  at_limit
[g1    ] left  control frame   9.86 deg | palm-to-camera  50.00 deg  at_limit
[g1    ] right control frame   9.44 deg | palm-to-camera  51.05 deg  at_limit
worst mapping error (control frame, mapping only): 10.90 deg; all sides follow
```

（`control frame` = 前臂方向可兑现的掌框：三台都在腕限位给的 8-11 度内，说明映射本身
不再有机器人特有的固定偏置。`palm-to-camera` 在「手臂垂着」的加载姿势下本来就不可达，
三台都顶在腕限位上 —— 现场手臂跟着抬起来之后才可达。）

```text
pytest tests/test_arm_ik_multi_robot.py tests/test_arm_realtime_bridge.py \
       tests/test_task_audit.py -q
400 passed, 213 subtests passed in 91.58s

python -m unittest discover -s tests -q
Ran 760 tests / FAILED (failures=5, skipped=5)
    5 个全是 tests/test_robot_command_recording.py 的同一条（子进程 -E -s 起不来，
    环境里 h5py 只能靠 PYTHONPATH 找到）；改前就是这个状态，与手臂无关。
```

### 8.27 G1 抓不起来物体：手部 link 命名（2026-12-05）

现场：手腕方向对了之后，手指还是**穿过方块**、拿不起来。

根因是同一类事：`devtools/task_eval.py` 里「哪些手部 link 允许碰被抓物体」这组判据
只认 h1_2 / gr1_t2 的**词根**命名（`R_index_intermediate` / `R_thumb_distal`），
而 g1 是数字后缀（`right_hand_index_1_link` / `right_hand_thumb_2_link`）：

- `cube_two_finger_tip_link()` / `ball_tip_collision_link()` 对 g1 的每个 link 都
  返回 False → 抓取前把 G1 **整只手**对物体的碰撞关掉（那一场 report 里
  `ball_tip_collision_links = 0`），于是手指直接穿过物体；
- `grasp_contact_link_priority()` 全是 0、`ball_grasp_anchor_priority()` ≤ 1 →
  就算有接触也够不到焊接触发的优先级下限（2 / 3），contact proxy weld 不会 attach。

修法：新增 `hand_link_segment()`（词根优先；认不出时读数字后缀：0 = 根部、
1 = 中间、2+ = 指尖），上面四个判据统一走它；`cube_two_finger_tip_link()` 增加
`robot_type` 参数 —— g1 没有 ring/pinky，它的两根夹爪是 index 与 middle，所以中指垫
也保持物理碰撞。h1_2 / gr1_t2 的判定逐字不变（`legacy == policy`）。

第二处同样的坑：`_place_pickplace_cube_camera_grasp()` /
`_place_uprearcup_camera_grasp()` 按名字取 `R_hand_base_link` / `*_thumb_distal` …，
g1 命中不了就静默返回 `{}`，物体留在通用摆位（g1 臂够不到的地方）。改成
`_hand_pinch_region()`：先走历史三指口径（h1_2 不变），认不出名字的手按
`hand_link_segment` 每根手指取一节指尖；GR1-T2 的掌根叫 `r_hand_base_link`（小写
前缀），历史口径下本来就不摆，保持原样。

离屏证据（`devtools/probe_g1_grasp_contacts.py`，不用摄像头、不依赖 IK 可达性）：

```text
[h1_2  ] legacy   kept  3/12 links, 240 contact frames
[h1_2  ] policy   kept  3/12 links, 240 contact frames
[gr1_t2] legacy   kept  2/11 links,  86 contact frames
[gr1_t2] policy   kept  2/11 links,  86 contact frames
[g1    ] legacy   kept  0/7  links,  14 contact frames, cube drop 234.4 mm  <- 手指穿过
[g1    ] policy   kept  4/7  links, 240 contact frames, cube drop  14.3 mm  <- 抓住了
```

`--camera-input-npz` 回放整条摄像头链路（g1 / pickcube）：

```text
[scene] camera pickcube: cube pre-grasp center [0.24, -0.127, 0.831]
[contact] cube two-finger collisions: 4 hand links kept, 4 disabled
ball_tip_collision_links = 4      (改前 0)
hand_frame_source = hand_base, hand_frame_error_deg = 2.46   (掌框绝对口径生效)
```

注意 `scene.ik_reach.ok` 仍是 false：那条判据问的是「**腕**能不能到这个点」，
而抓取目标在指尖（g1 的指节比腕半径长 12 cm），所以它对 g1 的 pinch 目标天然偏悲观；
它只写进 report，不参与放行。真正决定能不能拿起来的是接触 + weld。

验证：

```text
pytest tests/test_task_audit.py tests/test_arm_ik_multi_robot.py -q
209 passed, 197 subtests passed in 188.29s
```

### 8.28 G1 用手控臂「时不时卡住」：整段丢手时掌框跟着前臂走（2026-12-06）

现场：手控 G1 时「时不时卡住」，而且「相机、手掌、手臂一条直线的时候检测很差」，
想把手摆到物体外面再收手包络，做不出来。

那一场（`vision_01_pushcube.json`，11:30）的遥测把两件事分开了：

| 读数 | 值 | 含义 |
| --- | --- | --- |
| `hand_invalid_frames` / `frames` | 614 / 1443（43%） | 手部关键点大量缺失 |
| 丢手连续长度 | 最长 **167 / 147** 帧（≈7-8 s），且**没有一段少于 3 帧** | 不是抖动，是整段丢手 |
| `target_world` 每帧位移（丢手时） | 4.16 mm/帧（手在时 6.27） | **手臂还在跟**（姿态点没丢） |
| 丢手时 `hand_frame_target()` | None → 退回 `orientation_target()` → 也是 None | 姿态目标没有 → 腕关节保持上一帧角度 |

所以「卡住」= 手臂照走、**腕关节冻住**，等手回来再跳一下。根因不在 IK，在
「手没了就没有掌框」这一条。

两处改动：

1. **`PALM_CARRY_S`（`arm_realtime.py`，默认 5 s）**：手整个丢掉时，掌框不再冻在原地，
   而是**跟着前臂一起转**：

       F_now = W_now @ W_last^T @ F_last      （W = 前臂三点基，只用肩/肘/腕）

   前臂三点基不需要手部关键点，所以手臂还在动的时候腕关节继续跟着你摆，只有绕前臂的
   自转（旋前/旋后）保持最后一次看到的量。超过窗口就如实停（不无限抬一个看不见的手）。
   `bridge.counts["palm_carried"]` 记这个状态的帧数，`run_arm_quickcheck.py` 的读数屏
   也会打出来。肘平面退化（大臂前臂完全共线）或没有上一帧掌框时仍然退回原来的冻结行为。
2. **手部模型门槛单独调低**（`inputs/mediapipe.py`，`MIN_HAND_DET_CONF = 0.35`）：
   手掌朝镜头 / 手指指着镜头时 MediaPipe 的手部置信度常掉到 0.5 以下，整段判成没有手。
   姿态模型（身体）仍是 0.5 —— 那一场 `arm` 一直有效，只有手丢了。

回放验证（`--camera-input-npz outputs/tmp_probe/frames_hold3.npz`，右手只有 12% 的帧
有手，正好是同一类现场）：

```text
改前：hand_frame_source = wrist_relative（掌框整段没有）
改后：hand_frame_source = hand_base, hand_frame_error_deg = 0.98
      bridge.counts.palm_carried = 55 / 500 帧
```

验证：

```text
pytest tests/test_arm_realtime_bridge.py tests/test_arm_ik_multi_robot.py \
       tests/test_task_audit.py -q
402 passed, 215 subtests passed in 101.56s
pytest tests/test_mediapipe_input.py -q
36 passed, 48 subtests passed
```

### 8.29 G1 抓取时「手收得太快、拇指收死」：把求解行程折算回接触姿势（2026-12-06）

现场：`02_pickcube` 已经能拿起来了（`success=true`，36.5 s），但手感不对 ——
「抓的时候手掌收缩特别快，容易把物体推开；大拇指总是收得太快，我摊开了它还在收」。

把那一场的遥测（`telemetry_02_pickcube_right.jsonl`，730 帧，手部走的是 **dex 求解器**，
不经过 `map_dofs`）按「闭合度 = (关节角 - 张开)/(fist - 张开)」拆开：

| 关节 | 闭合度 中位 / p95 / 最大 | 单帧最大跳 | 相对 pinch 的滞后 |
| --- | --- | --- | --- |
| `thumb_1` | **1.09 / 4.09 / 4.21** | **3.39（≈48°）** | **11 帧（≈0.55 s）** |
| `thumb_2` | 0.49 / 1.20 / 1.47 | 1.30 | 2 帧 |
| `thumb_0` | 0.15 / 1.00 / 1.00 | 0.94 | 3 帧 |
| 食指 / 中指各轴 | ≤ 1.43 | ≤ 0.49 | 1 帧 |

也就是说：操作者拇指还开着一半时，`thumb_1` 已经走到 fist 的 **4 倍**（顶在 -1.047 的
机械限位上），一帧之内还能弹 48°，而且比操作者晚半秒 —— 正是「收得太快 + 摊开了还在收」。
食指/中指没这个问题（现场那两台也没报），所以只治拇指、不动手指。

改法（`robots/native_hand.py` 的 `DEX_TRAVEL_GAIN` / `scale_native_travel()`）：
把求解器解出来的行程按「一个满行程 = 接触姿势（`independent_pinch_pose`）的行程」折算，
参考点是张开姿势；只有表里列出的关节参与（目前只有 g1 的 `thumb_1` 0.25、`thumb_2` 0.68）。
真正要接触时 `CameraPolicy` 本来就会把位置混到那张**接触验证过的** pinch 姿势上，
所以抓取位置不受影响，被压平的只是中间那一段。

顺带修了同一条链路上的另一处 1:1 假设（`NATIVE_CLOSURE_SCALE`）：`map_dofs` 走的是
L21→原装手的弧度映射，G1 的拇指三轴行程比 L21 的拇指语义行程小得多（fist 只有
-0.529 / -0.249 / -1.018，而 L21 是 0..1.60 / 0..1.00 / 0..1.57），1:1 时操作者拇指刚
弯一点就顶死；`thumb_0` 还因为限位对称被 `sign_of` 推成**反方向**。现在按 fist 折算并
取 fist 的方向。h1_2 / gr1_t2 不折算（现场手感正确）。

同输入回放（`--camera-input-npz frames_hold3.npz`，400 帧）改前 → 改后：

```text
thumb_1 闭合度:  开 0.70 → 0.30 | 半握 3.64 → 0.60 | 握紧 3.70 → 0.49
thumb_2 闭合度:  开 0.26 → 0.17 | 半握 1.08 → 0.70 | 握紧 1.20 → 0.63
食指/中指: 不变
```

验证：

```text
pytest tests/test_task_audit.py tests/test_arm_ik_multi_robot.py \
       tests/test_arm_realtime_bridge.py -q
404 passed, 218 subtests passed in 97.96s
```

### 8.30 过程图缺「拿起来了」那一张：新增 `process/lift/`（2026-12-06）

现场要求核对已完成任务（01 pushcube / 02 pickcube / 03 pickplacecube）的过程图。
审计结果（`paper_figures/g1/`，都取自最新一次成功的 run）：

| 任务 | start | grasp | **lift** | release | final | 报告事件 |
| --- | --- | --- | --- | --- | --- | --- |
| 01 pushcube | ✓ | ✓ f0812 | **✗** | ✓ f0912 | ✓ | grasp@812, release@912 都已落盘 |
| 02 pickcube | ✓ | ✓ f0704 | **✗** | ✗（这一场没有松手） | ✓ | grasp@704 |
| 03 pickplacecube | ✓ | ✓ f1329 | **✗** | ✓ f1470 | ✓ | grasp@1329, release@1470 |

发现的问题：**`process/grasp/` 那张是「接触/焊接建立」的那一帧**，物体那时还躺在台面上；
论文要的是「拿起来了」那张，三场都没有。另外 02 是 pick 任务、这一场没有松手，所以
release 为空是正常的（它的 final 就是举起来的状态）。

改法：

- `task_eval` 新增 `LIFT_SNAPSHOT_M = 0.05` 与 `_maybe_capture_lift_snapshot()`：抓取建立
  时记下物体高度，之后每帧比一次，**离台 ≥ 5 cm 拍一张 `lift`**，每个 trial 一张
  （每个物体只在第一次离台时拍）。
- `paper_figures.STAGE_DIRS` / `_stage_counts` / README 模板 / `update_index` 增加
  `process/lift` 一格（图库表格多一列 `lift`）；`run_camera_task._archive_previous_trial`
  也把这一格一起归档（老 fixture 缺这一格时跳过）。
- 已用 `update_index` 重新生成 `paper_figures/g1/` 的 README 与 `figure_index.csv`
  （三个任务当前 `lift=0`，重跑后才会补上）。

要拿到这三张「拿起来」的图，重跑 01/02/03 即可（旧图会自动进 `legacy/`）：

```text
g1_task_01_pushcube.py / g1_task_02_pickcube.py / g1_task_03_pickplacecube.py
```

验证：

```text
pytest tests/test_task_audit.py -q  -> 146 passed（含 lift 事件与新图库目录的断言）
python -m unittest discover -s tests -q -> 765 tests，只剩既有的 h5py 子进程失败
```

### 8.31 目标盘够不到 + 单指接触把物体「吸」起来（2026-12-06）

现场两条反馈：

**(1) `pickplacecube` 的目标盘离桌边太远，G1 的手很难够到。**
那一场 report 里 `ik_reach.plate.residual_mm = 131`（容差 15），盘心 x=0.414 —— 而 G1
的腕部可达半径实测只有 **0.266 m**（h1_2 0.408、gr1_t2 0.429）。`_separate_pickplace_camera`
把盘固定在「肩 + 0.38 m」，这个常数是照 H1-2 的臂长量的。
改法：新增 `SHORT_ARM_REACH_M = 0.30`，腕部可达半径低于它的机器人（只有 g1）按比例
往里收（cube `0.80 × reach`、plate `0.88 × reach`），长臂两台完全保留原常数。
实测 g1 的盘从 x=0.414 收到 **0.321**，`plate` IK 残差 **131 → 23.9 mm**；h1_2 的盘
位置与残差（1.6 mm）逐字不变。

**(2) 三个手指没夹住，物体却被「吸」起来了。**
`_update_grasp_assist` 里焊接触发的判据是「接触 link 名里同时出现 thumb 与 index」，
但 `link_names` 对同名接触**不看优先级/深度**一律记账 —— 于是一根食指指尖搭在方块顶上
（只有 1 个够格的接触）也能让判据成立，方块被焊在那一根指尖上，屏幕上就是「吸」。
那一场 telemetry 的焊接帧：parent = `right_hand_index_1_link`，anchor 在方块顶面。

第一版改法（要求 ≥2 个「≤1 mm 压入」的锚点接触）**收得太紧**：现场反馈「很难夹住、
很容易把物体弹开，两个手指夹住也不焊」。原因就是那个 1 mm 闸门 —— 600 N 指力下真实
夹住时接触常压进好几毫米，两条接触同时都 ≤1 mm 的情况很罕见。

最终改法（三条一起）：

- `GRASP_SUPPORT_DEPTH_M = 8 mm`：判「这根手指确实压在物体上」用这个宽松深度；
- `GRASP_ANCHOR_DEPTH_M = {cube: 6 mm, cup: 4 mm}`（球仍 1 mm，球会压扁）：
  焊接锚点允许的压入深度，按物体分；
- cube 的 thumb+index 判据改用**够格当锚点（优先级 ≥2）的接触**（`support_names`），
  不再用「所有同名接触」；ball / cup 的名字口径保持原样不动；
- `CUBE_GRASP_WELD_CONFIRM_STEPS = 3`（球仍是 6）：方块夹住后容易被两个平垫挤出去，
  3 帧（≈0.15 s）就焊，别等 0.3 s。

净效果：单指搭在方块上不焊（要拇指也真的压上）；真夹住时（哪怕压进 3–6 mm）照旧
可靠焊接，而且焊得更早。

验证：

```text
pytest tests/test_task_audit.py -q  -> 148 passed
    test_a_single_fingertip_resting_on_the_cube_does_not_attach_it:
      单指接触 4×6 帧不焊接；补上拇指接触后 2×6 帧焊接
python -m unittest discover -s tests -q -> 766 tests，只剩既有的 h5py 子进程失败
```

一个副作用要知道：更严的判据意味着**必须真的把拇指也合上**才会吸附，操作上需要多合一点；
如果某场怎么都吸不住，先看 `grasp_candidate_steps` / `grasp_rejected_distance`。

### 8.32 `pickplacecube`：以后「放下去」才算成功（2026-12-06）

现场：13:15 那一场报 success（`success_rate 1.0`），但看遥测 —— 方块最后是**被举在盘子上方**
（final 时还在手上、比盘高 11 cm），而且中途掉到地上后被人用鼠标拖回桌面。
`PickPlaceCube.check_success` 原来是 `_is_above('cube', 'plate', 0.05)`，展开就是
「方块 xy 距盘心 < 5 cm 且 z 比盘高」——举着不动当然也算。

改法（以后一律按这个判）：

- `PickPlaceCube.resting_on_plate()`：方块必须**静置在盘面上** ——
  xy 距盘心 ≤ 0.06 m、z 在「盘顶 + 方块半宽」±0.02 m 之内、线速度 ≤ 0.05 m/s；
  `check_success()` 直接返回它。
- 相机入口再加一道闸：`CameraPolicy.success_allowed` 对 `pickplacecube` 要求
  `grasp_constraint is None`（已经松手）。这样「焊着举在盘上方」不算成功。
- `audit_tasks.ORACLE['pickplacecube']` 跟着改：`("above", "cube", "plate", 0.025)`
  （摆到静置高度），`--verify` 仍然 `trig OK`。
- 已经跑过的场次不改记录（13:15 那一场仍按当时的判据记 success）；以后重跑按新判据。

验证：

```text
pytest tests/test_task_audit.py -q      -> 150 passed
  test_pickplace_success_needs_the_cube_resting_on_the_plate   （举着/还在动/放旁边都 False）
  test_pickplace_camera_gate_requires_the_cube_released        （焊着不许判成功）
python -m unittest discover -s tests    -> 768 tests，只剩既有的 h5py 子进程失败
python devtools/task_eval.py --verify --robot g1 --task pickplacecube -> trig OK / verdict OK
```

### 8.33 台面参数统一：测试 4/5 和 1/2/3 用同一张桌子（2026-12-06）

现场两条反馈：

- **测试 4（uprearcup）的桌子比 123 高很多。** 原因是 `CAMERA_WORKSPACE_PROFILES` 里给
  uprearcup 单独写了 `table_top_m = 1.114`（相机布局按 `layout_drop = 肩 − table_top` 算，
  于是台面停在**肩高** 0.991 m），而 01/02/03 走的是「台面 = 肩 − 0.18 m」（0.8107 m）。
  删掉这份特例后，uprearcup 也是 0.8107 m，近沿 0.29 m、前伸 0.38 m，与方块任务一致。
- **测试 5（balltrashcan）的桌面离机器人太远。** 实测球在 x=0.396 m、IK 残差 93 mm
  （g1 腕可达 0.266 m），根本抓不到。根因是 `_place_balltrashcan_camera` 写死了 H1-2 的
  link 名（`R_hand_base_link` / `R_thumb_distal` …），在 g1 上 `len(positions) != len(wanted)`
  直接 `return {}` —— 球**从来没被摆到预抓位置**。改成共用 `_hand_pinch_region`
  （`allow_lowercase_palm=True`，GR1-T2 的小写掌心名仍然认），并让桶跟着球一起挪。

顺带两处配套改动：

- 杯子同理：uprearcup 以前没有「放到预抓位置」这一步，杯子停在肩前 0.38 m（残差 102 mm）。
  现在 `_place_uprearcup_camera_grasp` 在**腕够不着时**才把它挪到掌心→指尖的预抓位置，
  桌子跟着往回让（h1_2 / gr1_t2 本来就够得着，不动）。
- 新增 `_refresh_ik_reach()`：预抓位置落定后重新量一次 IK 残差，report 里不留布局阶段的
  旧数据（写在 `ik_reach_after_placement`）。

实测（g1，同一套相机参数，`--max-sim-s 3` 只跑布局）：

| 任务 | 台面顶 | 表近沿 | 物体位置 | IK 残差 |
| --- | --- | --- | --- | --- |
| 01 pushcube | 0.8107 | 0.29 | cube 0.274 | 6.9 mm（无变化） |
| 02 pickcube | 0.8107 | 0.29 | cube 0.240 | 无变化 |
| 03 pickplacecube | 0.8107 | 0.29 | cube 0.208 / plate 0.321 | 4.6 / 23.9 mm（无变化） |
| 04 uprearcup | **0.8107**（原 0.9907） | 0.29 | cup **0.218**（原 0.414） | **22.2**（原 102） |
| 05 balltrashcan | 0.8107 | 0.29 | ball **0.208** / can 0.305（原 0.396 / 0.432） | **23.9 / 4.0**（原 92.6 / 105.8） |

验证：

```text
pytest tests/test_task_audit.py -q -> 150 passed, 8 subtests
python -m unittest discover -s tests -q -> 766 tests，只剩既有的 h5py 子进程失败
```

### 8.34 g1 手：拇指「限速率不限行程」+ 小球焊接阈值（2026-12-06）

任务 6（ballmug）现场两条反馈，其实是同一个根因的两头：

1. **完全握拳时 G1 的手也合不拢，拇指和食指/中指之间留着缝**；
2. **三个手指捏住小球时，有时能焊上、有时焊不上。**

根因：8.29 为了修「拇指收得太快」，用了 `DEX_TRAVEL_GAIN = {thumb_1: 0.25, thumb_2: 0.68}`
——那是**按比例压缩行程**（`values = ref + gain * (values - ref)`），操作者满行程只剩
25%，拇指永远差着那段距离 → 合不拢 → 三指同时接触小球的机会变得时有时无 → 焊接时灵时不灵。

改法：

- `DEX_TRAVEL_GAIN = {}`（不再压行程），新增 `DEX_TRAVEL_SLEW`：g1 的 `thumb_1` 每帧
  最多 0.18 rad、`thumb_2` 0.25 rad；`limit_native_slew()` 只限**每帧速率**，
  操作者保持握拳时 6 帧左右收敛到满行程。
- `CameraPolicy` 手里保存上一帧真正下发的 `_native_slew_positions`，喂给限速器。
- 小球焊接锚点的允许压入深度 `GRASP_ANCHOR_DEPTH_M["ball"] = 2.5 mm`（原来沿用球的
  1 mm 闸门）：三指真捏住时接触常压进 2-3 mm，1 mm 的闸门正是「有时焊上有时焊不上」。

验证：

```text
pytest tests/test_task_audit.py tests/test_native_hand_pinch.py -q -> 162 passed, 14 subtests
  test_g1_dex_thumb_travel_is_rate_limited_but_reaches_the_fist:
    单帧不超过 0.18 rad；保持目标 6 帧内收敛到 -1.047（fist）；手指不限速
python -m unittest discover -s tests -q -> 768 tests，只剩既有的 h5py 子进程失败
```

### 8.35 任务 6 的球根本没在手里 + 目标物体不再挪（2026-12-06）

任务 6（ballmug）现场：「三个手指捏住小球很难焊上」「完全握拳时手指把所有空间压实了、
没有包络」。查 15:14 那一场的 report：

```text
success False，attach 0，contact_grip_count 2，ball [0.4519, -0.1668] —— 腕可达 0.266 m
```

球在 x=0.452 m，**根本不在手能到的地方**：手指合拢时眼前没有东西，所以「全压实、没包络」，
自然也就焊不上。根因和 8.33 的任务 5 一模一样 —— `_place_ballmug_camera` 写死了 H1-2 的
link 名（`R_hand_base_link` / `R_thumb_distal` …），g1 上 `len(positions) != len(wanted)`
直接 `return {}`，球留在布局给的 0.45 m。

改法：

- `_place_ballmug_camera` 改用共享的 `_hand_pinch_region(side, allow_lowercase_palm=True)`，
  球被放到「掌心→指尖」的预抓位置；桌子跟着球走（球不再被桌沿推回远处）。
- **目标物体位置不动**（现场：「固定目标垃圾桶位置不动，不止场景 6，其他场景一样」）：
  `_place_balltrashcan_camera` / `_place_ballmug_camera` 不再做「往左 10 cm、往前 6 cm /
  3 cm」的美化位移，也不再让桶跟着球一起挪；目标只负责摆到桌面上。
- `_refresh_ik_reach()` 挪到所有相机摆放之后统一跑，并按物体已知的 `side` 复算
  （否则球类物体在 report 里会留下 140 mm 的假残差）。

实测（g1，`--max-sim-s 3` 只看布局）：

| 任务 | 球位置 | 球 IK 残差 | 目标位置（固定） |
| --- | --- | --- | --- |
| 05 balltrashcan | 0.396 → **0.208** | 93 → **12.6 mm** | trashcan 0.432（不再挪） |
| 06 ballmug | 0.452 → **0.218** | — → **12.9 mm** | mug 0.376（不再挪） |

**已知取舍**：目标固定之后，g1 的腕到目标还有 70–105 mm（垃圾桶 104.7 / 杯子 70.5），
也就是「手够不到桶口正上方」。如果实际投放还是困难，可以把**桌子+目标整组**在摆场时
一起往机器人这边挪一次（目标相对桌面的位置不变，运行中不动），说一声我改。

验证：`pytest tests/test_task_audit.py -q` -> 150 passed, 8 subtests。

### 8.36 g1 拇指：手张开时不许先收（pinch 强度把关）（2026-12-06）

现场第三轮：「我的大拇指没收的时候，G1 的拇指已经收了，没法先把手移到物体旁边再收。」

实测（``telemetry_06_ballmug_right.jsonl``，589 帧，操作者请求「张开」的 233 帧）：

```text
right_hand_thumb_1_joint   中位 -0.344   最小 -1.047   （fist 姿势是 -0.249）
right_hand_thumb_2_joint   中位 -0.341   最小 -1.524
```

也就是**手还张开时拇指就已经收到 fist 位置、偶尔顶到 4 倍限位**。dex 求解器是按指尖位姿
反解的，g1 的拇指短、朝前，张开姿势附近就已经带着闭合量 —— 所以「限速」「压行程」都治不了，
必须按操作者的意图把关。

改法：`gate_thumb_by_pinch()`（g1 专用）—— 用这一帧的 pinch 强度给拇指三个关节的行程做缩放：

```text
强度 0（摊开）      → 拇指停在张开姿势 q_reference
强度 = 阈值(0.35)   → 完整采用 dex 的解（能捏到底）
中间                → 线性过渡
```

顺序：`scale_native_travel` → `gate_thumb_by_pinch` → `limit_native_slew`，所以张开时拇指
立刻回到张开姿势，收的时候仍然受每帧速率限制。h1_2 / gr1_t2 一个关节都不动。

验证：

```text
pytest tests/test_task_audit.py -q -> 151 passed, 8 subtests
  test_g1_thumb_stays_open_while_the_operator_hand_is_open:
    强度 0 -> 等于 q_reference；0.35 -> 等于 dex；0.175 -> 一半行程；手指不动；h1_2 不动
```

### 8.37 小球两指捏合允许焊接 + 目标拉进可达带（2026-12-06）

现场：「两个手指捏住小球了，但拿不起来（焊不住）」「垃圾桶离桌边太远，放不进去」。
15:41 那场 report 印证：`success False`、**attach 0**、`contact_grip_count 5`
（手指确实接触了 5 次，但一次都没焊）。

**(1) 球原来要求三指同时接触。** `ball_grasp_assist_contact_ready` 是
`groups == {thumb, index, middle}` —— 操作者用拇指+食指两指捏（g1 的手就是三指），
永远不满足。改成：**拇指+食指的指腹（distal / intermediate）接触就算捏住**，
三指时仍按三点判；`two_finger_ok=False` 可回到严格三点（测试里两套都覆盖）。
近端（proximal）搭一下仍然不算（沿用 `hand_link_segment`）。

**(2) 目标物离手太远。** 8.35 把目标「固定」之后，g1 的腕到垃圾桶差 105 mm、到杯子
70 mm，球放不进去。新增 `_pull_target_into_reach()`：**摆场时**把「目标 + 桌子」整组
往机器人这边挪一次（目标相对桌面的位置不变，运行中不动），桌沿再夹到 0.12 m 以外，
免得台面切进机器人身体。

实测（g1，`--max-sim-s 3`）：

| 任务 | 球 | 目标 | 目标 IK 残差 | 桌心 |
| --- | --- | --- | --- | --- |
| 05 balltrashcan | 0.208（12.6 mm） | trashcan **0.432 → 0.25** | 104.7 → **6.6 mm** | 0.62 |
| 06 ballmug | 0.218（12.9 mm） | mug **0.376 → 0.238** | 70.5 → **8.2 mm** | 0.62 |

验证：`pytest tests/test_task_audit.py -q` -> 151 passed, 8 subtests。

### 8.38 桌面参数真正统一：桌子跟着支撑一起重建（2026-12-06）

现场第三次：「任务 7 的桌子离机器人很远，不是说过 30 个任务的桌距/桌高都要一样吗」。

实测任务 7（rotatefaucet）：顶面 0.8107 ✓（和 01–06 一样），但**近沿 0.292、水龙头底座
在 x=0.229** —— 底座比桌沿还靠前 6 cm。根因不是桌子本身，而是**落地支撑 `_bench()` 是在
布局之前建的**：`_layout_for_arm` 之后桌子会挪（任务 7 挪了 0.38 m），支撑留在原地，
中间露出一道缝 —— 视觉上就是「桌子离机器人很远」，物体也落在缝上。

改法：

- `_normalize_camera_table()`：相机场景最后统一夹一次桌面 —— 顶面 = 肩 − 0.18 m；
  近沿 = min(0.29, 最靠前的物体 − 5 cm)，保证**每个物体都在桌面上**；
  需要改高度时把物体一起带上。
- `_bench()` 支持重建：先删掉上一次的支撑（`_bench_bodies`）再按新桌位建，
  并在归一化之后立刻重建一次。这样「桌子 + 落地支撑」始终是一体的，
  视觉近沿固定在 `BENCH_MIN_X = 0.18 m`。
- `prepare(..., normalize_table=True)`，只有相机策略传这个开关（脚本/回放不动）。

实测（g1，`--max-sim-s 3`）：01 pushcube / 07 rotatefaucet / 05 / 06 的顶面全部
**0.8107 m**；近沿按「物体 − 5 cm」取值（0.224 / 0.179 / 0.158 / 0.168），
支撑重建后视觉近沿统一在 0.18 m。

验证：`pytest tests/test_task_audit.py -q` -> 151 passed；全量 768 tests（只剩既有 h5py 失败）。



