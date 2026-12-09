# Linker FFG 与 Linker TA 实时遥操作

双 FFG 手套通过串口采集手指动作，Linker TA（LTA）通过 CAN 采集双臂关节角。统一控制入口和编号任务可将两路读数映射为 H1-2、GR1-T2 或 G1 的双臂双手指令。运行编号任务需要两份手套标定和所选机器人的双侧 LTA 映射。G1 已完成编号 01–10 的首轮试验。[编号任务参数](../README_TASKS.md#单个编号任务) · [G1 试次记录](g1-ffg-lta-results.md)

下列 CAN 步骤用于当前控制入口。后半部分同时记录 SDK 来源、接入设计和后续同步及力反馈验证方案。

## H1-2、GR1-T2 和 G1 的 FFG + LTA CAN 实时控制

在包含 PyBullet 和 FFG 采集包的环境里，从仓库根目录安装可选的 CAN 依赖。

```powershell
python -m pip install -e ".[lta-can]"
$env:PYTHONPATH = "$PWD/src;$PWD/gloves/src"
$canInterface = Read-Host 'python-can 后端名称'
$canChannel = Read-Host '适配器通道'
```

把后端和通道换成实际适配器所用的配置。设备用经典 CAN 1 Mbps。SocketCAN 的接口速率须由系统配置。每个控制会话只由一个客户端查询位置。 [python-can 适配器列表](https://python-can.readthedocs.io/en/stable/interfaces.html)

### 一次录完左右臂的 14 个动作

```powershell
python -m teleoperation robot calibrate-ta --ta-can $canInterface $canChannel `
  --output-dir outputs/lta-calibration-session
```

按提示摆好姿势后输入 `q` 并回车。每次只录当前动作，包括两次去程和回程。第一次还会多采两秒双臂自然下垂姿势，作为所有轴共同的映射参考。每项录制保存为独立 CAN JSONL。动作幅度、两次动作方向、其他轴的变化和回位偏差都会检查。未通过时，终端会给出原因，再按 `q` 重录同一项。

新会话可加 `--remaining`，复用已验收的左右肘方向，从左肩前抬开始。按 Ctrl+C 退出后，用以下命令继续首个待录动作。

```powershell
python -m teleoperation robot calibrate-ta --ta-can $canInterface $canChannel `
  --resume outputs/lta-calibration-session
```

录制结果和轴向信息在会话目录的 `session.json`。下面以 H1-2 左肩前抬为例，先生成单轴回放配置并运行终端输出的回放命令。比较 LTA 和 PyBullet 的抬臂方向。如果方向相反，用 `-1` 重新生成后再回放。通过后用同样的倍率确认，更新会话目录中的 `h1_2-calibrated.json`。启动实时仿真时把该文件传给对应的 `--ta-map`。GR1-T2 和 G1 用各自的型号和映射检查。

```powershell
python -m teleoperation robot calibrate-ta --resume outputs/lta-calibration-session `
  --review h1_2 left shoulder-pitch 1
python -m teleoperation robot calibrate-ta --resume outputs/lta-calibration-session `
  --confirm h1_2 left shoulder-pitch 1
```

单轴回放与最终映射均使用本次会话采集的双臂下垂零位及该型号的下垂参考姿势。上臂旋转、前臂翻掌、腕屈伸和腕侧偏仍按屈肘姿势录制。旧会话可以用原录制重新运行 `--review`，按新的回放配置验收后再执行 `--confirm`。

在 PowerShell 执行终端输出的回放命令时，`$python` 应指向当前使用的 Python。动作名称依次为 `elbow`、`shoulder-pitch`、`shoulder-roll`、`shoulder-yaw`、`forearm-twist`、`wrist-pitch`、`wrist-deviation`。

### 单项录制

先做一段左肘录制。终端收到左臂数据后会提示保持起始姿势两秒，再提示缓慢弯肘、伸回各两次，最后请你静止一秒并自动结束。全程约十一秒。录制包含原始报文、主机时间和解码后的角度。

```powershell
python -m teleoperation robot control --source ffg --robot h1_2 --parts arms --side left --headless `
  --ta-can $canInterface $canChannel --ta-record outputs/lta-calibration.jsonl
```

录肩前抬时加 `--ta-calibration-action shoulder-pitch`，先用 `--side left`，再用 `--side right` 录另一侧。双臂自然下垂，从肩膀将要录制的手臂慢慢向前抬约 20–30 度，整个过程中保持肘弯曲程度和手腕姿势。终端提示放下时，回到下垂姿势。每侧录两次重复动作。加 `--report` 可将动作名、侧别和各阶段开始时间另存为 JSON。

复制 `configs/lta` 对应的映射示例。在静止帧的 `positions_rad` 里读出源中位，填入 `source_zero_rad`，先只把左肘一行的 `enabled` 改为 `true`。核对实录里主要变化的轴，再填写 `gain`。同向为正，反向为负，绝对值可从 1 开始。`target_zero_rad` 为 `null` 时取这台仿真机器人加载后的关节读回角。单轴验收通过后再启用其余轴。H1-2 的前臂旋转候选是 `elbow_roll`，GR1-T2 是 `wrist_yaw`，G1 是 `wrist_roll`。示例的源通道和腕部对应关系需用左右两侧的隔离动作确认。

```powershell
python -m teleoperation robot control --source ffg --robot h1_2 --parts arms --side left `
  --ta-replay outputs/lta-calibration.jsonl --ta-map h1_2 outputs/h1_2-map.json
```

补齐三份映射和两只手套的现有标定后，从同一个入口启动实时双臂双手控制。

```powershell
python -m teleoperation robot control --source ffg --robots h1_2 gr1_t2 g1 --parts both --side both `
  --left-port $leftPort --left-calibration $leftCalibration `
  --right-port $rightPort --right-calibration $rightCalibration `
  --ta-can $canInterface $canChannel `
  --ta-map h1_2 outputs/h1_2-map.json --ta-map gr1_t2 outputs/gr1_t2-map.json `
  --ta-map g1 outputs/g1-map.json --report outputs/lta-live.json `
  --record-results outputs/lta-commands.h5
```

运行中的态势按左右臂分别判断。缺包、已知故障和数据过期会让该侧保持。数据恢复后按速度限制接续，FFG 手指在同一控制帧中继续更新。CAN 初始查询设为 60 Hz、超时 15 ms、样本最大年龄 100 ms，可用 `--ta-rate-hz`、`--ta-timeout-ms`、`--ta-age-ms` 调整。查询协议没有设备周期号，接收窗口作为组包依据。报告记录每台每侧的控制状态、样本年龄、超限次数和仿真读回误差。

## 双手回放和 SDK 仿真入口

在仓库根目录运行。Windows PowerShell 示例使用本机已有的 `teleoperation` Conda 环境。

```powershell
& D:/Anaconda/envs/teleoperation/python.exe -B devtools/ffg_l21_static_benchmark.py "gloves/outputs/sessions/ffg_left_20261126_165229.h5" --dual --preview
```

`--dual` 加载左右 L21，并按 H5 流的侧别选择标定和映射。文件有内嵌标定时，只传文件路径即可。可用 `--left-calibration`、`--right-calibration` 和对应侧的 `--left-map`、`--right-map` 覆盖配置。去掉 `--preview` 可无窗口逐帧验收。窗口按原始录制时间播放，按 Q 或关闭窗口退出。加上 `--urdf assets/Tron2a/urdf/robot.urdf --arm-calibration` 及实际的 `ArmCalibration` JSON 路径，可在双臂组合场景中运动学回放，手臂使用配置的 `safe_q`。

实时应用的参数可通过以下命令查看。FFG 需要安装 `gloves` 包的串口依赖。接收 TA 的 Python 进程需要能够导入 ROS 2 的 `rclpy`、`sensor_msgs`、`diagnostic_msgs`，并与厂商节点共享可用的 DDS 域和 ROS 时钟。ROS 2 主机从仓库根目录运行时将 `src` 和 `gloves/src` 加入 `PYTHONPATH`。

```powershell
$env:PYTHONPATH = "$PWD/src;$PWD/gloves/src"
& D:/Anaconda/envs/teleoperation/python.exe -B -m teleoperation.applications.ffg_ta_teleop --help
```

- 每只 FFG 提供对应的 `--left-port`/ `--right-port` 和侧别标定文件。选择 `--record` 后，两侧 FFG 样本和各自标定保存进同一个 H5，时基为采集主机的 monotonic clock。
- TA 用 `--ta-topic` 指定专用的主端弧度话题，用 `--ta-diagnostics` 指定其诊断话题。状态名称默认为厂商节点发布的 `linkerta/arm`，可用 `--ta-diagnostic-name` 覆盖。应用要求最近的健康诊断和新鲜的完整关节快照。模拟端使用 `--urdf`、`--arm-calibration` 和 `--ta-map`。
- TA 映射 JSON 使用 `schema: linker_ta_tron2a_v1` 和 `source: linker_ta_v2_ros_joint_states_rad`。顶层 `left`、`right` 各有七条绑定。每条绑定提供 `source`、`target`、`source_zero_rad`、`target_zero_rad` 和非零 `gain`。左侧源名为 `joint61` 至 `joint67`，右侧为 `joint51` 至 `joint57`。从实际 TA 的 ROS 输出测源零位和方向，然后用 TRON2A 的命名关节逐轴核验目标轴与增益。项目按目标 URDF 限位截断。
- 实时组合场景使用已有的简化 TRON2A 几何和电机步进。候选姿态在独立 PyBullet 场景里检查手指及双手近距。运动学回放的精确角度回读标准单独适用于离线模式。

## 设计依据

调研基线为 `glove` 分支的 `cecaf1ca1438b1c2a42d53e3a46aad79cba0fa96`。首个验证场景采用**左 FFG + 左 Linker TA → PyBullet 中的 TRON2A 左臂 + 左 L21**。这是依据现有左手标定、L21 映射和组合场景作出的设计选择。目标机器人采用其他型号时，替换手臂重定向配置和输出适配器。

首选链路是 FFG 沿用本仓库的串口采集，TA 复用厂商维护的 `linkerbot-teleop-arm` v2.0.1，在同一 Linux 主机以同一个单调时钟域采样。控制循环按手套时间在已到达的 TA 快照里找同侧最近样本，通过帧年龄、时间差和状态检查后，再把臂与手的目标交给现有命令输出。首轮接入以动作跟随为验收目标，力反馈单独完成触觉、手套回包和失联释放验证。

## 两份 SDK 能做什么

**`linkerta (2).zip` 是读手臂的。** 穿上 Linker TA，抬肩、弯肘、转腕，SDK 就把各个转轴转了多少告诉电脑。每侧七个角度，左右共十四个。电脑据此计算目标机械臂该怎么动。手册给出 LTA1-02、CAN 1 Mbps、200 Hz 标称采样、12 bit 绝对值编码器和单臂 658 mm 臂展。第 3–5 页给出关节、范围与 ID，第 6 页给出零位刻度并说明出厂已调零。编码器位数和采样频率不能换算成这个项目的末端定位精度或控制频率。来源为用户提供的 ZIP 中《Linker TA (LTA1-02) 产品手册》和源码。 [Linker TA 产品页](https://www.linkerbot.cn/details/LinkerTA/)

**`linkerhand-telop-ros2` 是读手指并提供映射参考的。** 戴上 FFG，张手、捏成 O 型或握拳，串口给电脑 21 路角度读数。SDK 用几个动作当刻度，把连续读数变成目标灵巧手的角度或电机命令。若从端有兼容触觉数据，SDK 还提供把每指触觉值转成手套阻力的代码。厂商标称 FFG LFFG1-02/03 有线 100 Hz、无线 30 Hz。优先用有线采集建立基线。 [FFG 产品页](https://www.linkerhand.com/details/LinkerFFG/) · [固定版本的 FFG 指南](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/motion/linkerforce/README_zh.md)

### ZIP 版 Linker TA

- ZIP SHA-256 为 `35409970dc3f800f253282d976a9d61cdd1a5b7d81ce1d254d8db60c73fc297d`。归档含两层 `linkerta`，源码、构建文件、YAML 和手册逐文件一致，README 有差异。构建时只把外层包复制到 ROS 2 工作区的 `src/linkerta`，去掉重复的内层包，保留 ZIP 源件。
- 包版本 `0.0.1`，使用 Linux SocketCAN 和 `ament_cmake`。预先启动明确选定的 CAN 接口后，以 `colcon build --packages-select linkerta`、`source install/setup.bash`、`ros2 launch linkerta run.launch.py` 启动。节点默认 50 Hz，包内已配置的 YAML 为 200 Hz，实际到包频率要测量。采集检查时保留 `calibration: 0`。
- `/left_arm_joint_control`、`/right_arm_joint_control` 类型为 `sensor_msgs/JointState`，`position` 实际为**度**。左侧名称是 `joint61..joint67`，右侧是 `joint51..joint57`。手册里的实物关节 ID 为左侧 0–6、右侧 7–13，两侧均按肩 1–3、肘 1–2、腕 1–2 排列。`/joint_error_code` 为 `std_msgs/String`。ZIP 的方向配置默认为全 `+1`。
- `LinkerArm.cpp::getJointPosition()` 发送 `0x04` 请求后立即返回缓存。接收线程用 `0x65/0x66` 更新左臂 4+3 个关节，用 `0x67/0x68` 更新右臂 4+3 个关节。缓存初值是全零，分包可在不同时间更新。旧节点的零位检查只做一次，可能读到初始零。它给每侧分别盖发布时的 ROS 时间戳，丢包后仍可能重复发缓存。缺失故障字节还会被置成无故障。(来源为 ZIP 的 `src/main_ros2.cpp`、`src/LinkerArm.cpp`、`src/LinkerArm.h` 和 `config/lta.yaml`。)
- ZIP 版适合核对接口、单关节方向及只读显示。用于组合控制前，采集边界要能提供完整快照、真实接收时间、序号和故障有效位。

### 采用厂商维护的 Linker TA 驱动

手册附录的 `linkerhand-tele-arm` 已重定向到 `linkerbot-teleop-arm`。固定到 v2.0.1 `109766554f56728da458aac6d74780d30378d1b1`。ROS 2 Humble 是上游验证过的组合。只读联调可用上游 `./build.sh ros2` 和 `./startup.sh`，显式设置 `can_interface`，保持启动调零关闭。运行时先用 `ros2 topic echo /joint_states`、`ros2 topic hz /joint_states` 和 `/diagnostics` 核对角度、顺序、实测速率及状态。若旁边还在运行从端驱动，把绝对话题 `/joint_states` 显式重映射到主端主题。 [ROS 2 接口](https://github.com/linker-bot/linkerbot-teleop-arm/blob/109766554f56728da458aac6d74780d30378d1b1/docs/ROS2.md)

| 接口 | 数据与用法 |
| --- | --- |
| C++ `readJointState(timeout)` | 新的 14 关节 `ArmSnapshot`，角度为度。包含四个接收时间 `received_at`、最后一包的 `captured_at`、主机生成的 `sequence/generation`、各关节 `faults/fault_valid` 和完整性位掩码。超时报错。推荐以薄桥接器把此结构原子地交给 Python。 |
| ROS 2 `/joint_states` | 14 个名称和弧度，仅对新的完整且未过期快照发布一次。时间戳来自以 ROS 时间映射后的最后一包主机接收时间。适于只读联调。 |
| ROS 2 `/diagnostics` | 提供序号、transport generation、超时或故障状态。它独立发布，时间戳是诊断发布时间。同步数据接口应把位置和故障有效位装进同一条消息。 |
| 兼容话题 | 左右七个角度仍为度。故障字节缺失时显示 `unknown`。如正式接入仅使用新接口，可关闭旧话题。 |

ROS 默认的 `negation` 与 ZIP 的全 `+1` 不同。C++ 核心返回设备角，ROS 节点对输出应用 `negation`。配置里记录所选方向约定，并用逐轴动作验证，避免桥接器和重定向各取反一次。快照要求四个不同分包，但协议没有设备周期 ID。迟到的上一请求响应仍可能进入新快照。控制侧要额外限制四包接收跨度和最老分包年龄，上游的 100 ms 分包窗口与 250 ms 默认新鲜度适合诊断，实时控制须独立设限。 [协议和快照](https://github.com/linker-bot/linkerbot-teleop-arm/blob/109766554f56728da458aac6d74780d30378d1b1/docs/PROTOCOL.md) · [会话与重连](https://github.com/linker-bot/linkerbot-teleop-arm/blob/109766554f56728da458aac6d74780d30378d1b1/docs/SESSION.md)

### FFG 上游覆盖与本地用法

- 线上基准固定为 `6937aba022699af574ae7b13a3275e704989b572`。上游通过 `colcon build --symlink-install` 构建，`base_config.yml` 中选择 `motion_type: linkerforce`、实际手型号和左右串口，通常有线 2,000,000 baud、无线 460,800 baud。入口是 `ros2 run linkerhand_retarget handretarget`，支持 `-p calibration:=auto_calibrate`。保留实际握拳、O 型、张手锚点，便于发现通道的非单调和零跨度。 [上游配置](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/config/base_config.yml) · [FFG 标定与串口指南](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/motion/linkerforce/README_zh.md)
- README 把 L21/L25 合并成一个支持栏，通用 `hand_config.yml` 有 L21 的 25 槽电机表和保留位。但该版本的 `linkerforce` 左右手分派及产品配置表均缺少 `RobotName.l21`，只有 L25/G20 等具体分支。L25/G20 可以作为标定及多通道融合的参考。实机 L21 应独立验证驱动型号、固件、25 槽填充、方向、量程和回读。本地 L21 仿真 `HandSpec` 有 17 个独立关节。 [README 兼容表](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/README.md#supported-devices) · [FFG 型号分派](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/motion/linkerforce/retarget.py#L70-L218) · [上游命令槽](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/config/hand_config.yml#L53-L56) · [L21 从端 SDK](https://github.com/linker-bot/linkerbot-hand-legacy-cpp-sdk)
- 上游 `/cb_<side>_hand_control_cmd` 是映射后的电机命令，尽管类型也是 `JointState`。它用 ROS 发布时刻盖章。采集端复用本仓库 `FFGSource` 和 vendored 串口解析器（SDK 2.12.10，提交 `7c2f1b097dedf3c12a80270bf3b910f9c31396e8`）。标定/检查用现有 `gloves/scripts`，持续读取用 `FFGSource.read()`。同一个串口由一个进程持有，并由它转发原始样本。 [上游发布代码](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/motion/linkerforce/retarget.py#L986-L1090) · [本地采集说明](../gloves/README.md) · [vendored 来源](../gloves/third_party/linkerhand_telop_ros2/VENDORED.md)

## 重定向与代码接入

```mermaid
flowchart LR
    F[FFG 串口] --> G[FFGSource]
    T[Linker TA CAN] --> A[Linker TA 完整快照]
    G --> J[同侧样本配对]
    A --> J
    G --> H[原始 H5]
    A --> H
    J --> M[FFGJointMapper 与手关节限速]
    J --> K[TA 手臂重定向与限位]
    M --> C[RobotCommandAssembler]
    K --> C
    C --> R[RobotOutput 与 PyBullet]
    R --> L[命令记录与执行回执]
```

### 手部

沿用 `FFGJointMapper.map(FFGSample)`。左手示例由四指根部与指尖屈曲、三路拇指屈曲，共 11 个绑定驱动 17 维独立关节向量。四指的侧摆以及拇指 `thumb_cmc_roll`、`thumb_cmc_yaw` 保持 `HandSpec` 参考位。把 `HandJointResult` 交给 `JointCommandPipeline`，由它执行滤波、关节速度限制和输出顺序展开。首版只启用已标定的侧，右手需要自己的设备标定和方向配置。取消或重连后从最后接受的姿态或从端回读姿态重新建立控制状态。 [映射实现](../src/teleoperation/retargeting/hand/ffg_mapping.py) · [现有映射调研](ffg-l21-mapping.md) · [关节命令管线](../src/teleoperation/retargeting/hand/joint_commands.py)

优先补隔离动作录制，分别转动拇指根部、做拇指对掌和四指外展，并重复张手→O 型→握拳。只有锚点在同一关节读数上单调且跨度充分时才直接使用分段插值。11 月 26 日的 `index_middle_flex` 在三个锚点约为 5.148、5.603、5.348 rad，单路输入会出现一值多解。要引入 O 型锚点，可先对根部与末端屈曲组合检查单调性，或用经过验证的多通道手势和滞回决定分段。若真实捏合仍失败，先用现有 `pinch_contact.py` 和校准后的拇指–食指、中指接触目标做回放对照，必要时再建 FFG→人手几何模型和带约束的优化器。用指尖间隙、指垫方向、误接触、物体夹持与举升成功率判断收益。 [本地接触姿态求解](../src/teleoperation/retargeting/hand/pinch_contact.py) · [DexPilot](https://arxiv.org/html/1910.03135) · [Yu 等的捏合与指尖朝向消融](https://arxiv.org/html/2506.09384v1#S3)

### 手臂

先在仿真做逐轴验证。以 TA 的关节名为输入键，并对照 `TRON2A_ARM_JOINTS` 与目标 URDF 轴和限位。例如左肘是 TA ID 3、`joint64`，目标候选是 `elbow_L_Joint`。这个候选需要通过单轴动作和多姿态末端方向核验。TA 肘 2 与 TRON2A 的三个腕轴分配可能不同。七对七不能仅凭下标或名字确定。

1. **已验证轴对应的首版。** 每侧标定主臂中位、机器人当前安全中位、源/目标关节名、符号、增益及允许范围。可信轴使用 `q_target = q_ref + gain * sign * delta(q_ta, q_ta_ref)`。对近 ±π 的读数用角差处理并结合物理行程及最大角速度检查，不能把大跳变当新目标。未验证轴保持参考位。主要在多姿态下比较 TCP 位姿、肘部路径、关节饱和与自碰。ALOHA 的关节空间映射建立在主从运动学一致的前提上，可借用逐轴映射与验收思路。 [TRON2A 关节规范](../src/teleoperation/robots/specification.py) · [ALOHA 论文，§III](https://tonyzhaozh.github.io/aloha/aloha.pdf)
2. **主从运动学不匹配的路线。** 取得或实测 LTA1-02 两侧各关节的轴向、相邻变换和 TA 末端到手套掌面的安装偏置，再建立 TA FK。用主端胸前坐标系中的腕位姿，形成相对中位的位移与旋转。令 `A` 把 TA 基座向量变换到机器人基座，使用 `p*=p_ref + s*A*(p_ta-p_ta_ref)`，`R*=A*(R_ta*R_ta_refᵀ)*Aᵀ*R_ref`，在标定里处理安装变换并用腕轴隔离动作核验。把目标作为 `ArmTargetPose`（米、`xyzw`、`base_Link`），复用 `RoboticsToolboxArmIK`，以最后接受的角度为种子，检查误差、限位、连续性、肘姿态和工作空间。手册给出外形、轴分布及运动范围，查阅的 SDK 未提供可验证的 LTA1-02 完整 FK 模型。主端胸前基座随人体移动，若任务需要世界系腕位姿，还要有胸前基座的外部跟踪。 [ArmTargetPose](../src/teleoperation/contracts/arm.py) · [TRON2A IK](../src/teleoperation/retargeting/arm/ik.py) · [ByteDexter 采用独立腕位姿与手指输入的示例](https://arxiv.org/html/2507.03227v1#S3)

### 应用入口与执行

- 采集层实现现有 `SampleSource` 生命周期，FFG 和 TA 各自拥有工作线程或进程。TA 桥接优先链接厂商 `linkerta::core`，输出完整样本。控制线程读取有界缓冲区，H5 写入异步执行。采集、控制和记录各自记录丢弃数。
- 当前统一会话通过 FFG 手部适配器和 LTA 原生关节映射处理穿戴设备输入，复用 `RobotPartCommand`、`RobotCommandFrame` 和回执。独立 TRON2A + L21 场景和三机器人编号任务各有执行入口。[统一控制会话](../src/teleoperation/applications/robot_session.py) · [TRON2A 组合场景](../src/teleoperation/applications/tron2a_l21_demo.py) · [编号任务适配](../devtools/task_ffg.py)
- 手臂控制可复用 `ArmSafetyController` 的速度、加速度和减速思路。它当前在超时后向 `safe_q` 返回，需要在仿真验证返回路径。真机策略应由从端驱动定义，短暂丢帧时停止接受新目标，超时受控停车，故障锁存并要求显式恢复。急停、从端 watchdog 和执行状态回读独立于 Python 控制循环。实机后端根据目标设备使用独立的从端驱动。两个主端 SDK 的 CAN/串口接口不足以向 TRON2A 发实机命令。 [现有臂安全控制](../src/teleoperation/retargeting/arm/safety.py) · [LinkerBot SDK 分工](https://github.com/linker-bot/SDK)

## 实时时间帧

### 统一采集时钟

用同一 Linux 主机的 `CLOCK_MONOTONIC` 纳秒作为 FFG 和 TA 的共同坐标。Python 可用 `time.monotonic_ns()`，C++ 桥接明确选择相同的时钟。若从 SDK 的 `steady_clock` 取时间，启动时核验实现及偏移，或者通过同时读取两种时钟、取多次最窄夹逼区间建立映射。用 `clock_id` 标识主机启动实例和时钟源，设备重连用 `generation` 区分。ROS 时间用于 ROS 消息和回放，用 `use_sim_time` 时按独立回放时钟解释。多机接入需先验证同步误差，再用 PTP 或 chrony 统一外部时钟并保存偏移与不确定度，每台机器仍用本机单调时钟执行 watchdog。 [Python 时钟](https://docs.python.org/3.10/library/time.html#time.monotonic_ns) · [ROS 2 时钟设计](https://design.ros2.org/articles/clock_and_time.html) · [Linux PTP](https://linuxptp.nwtime.org/documentation/phc2sys/)

| 时刻 | 语义 |
| --- | --- |
| `sample_time_ns` | FFG 在解析出有效位置帧的原子交付点盖章。TA 取四包的最后接收时间并保留四包各自时间。首版两者均标注为主机接收或解码近似。 |
| `arrival_time_ns` | 控制进程收到该样本的时刻，可据此测量解析、传递和调度引入的滞后。 |
| `device_time_ns` | 设备采样时钟。当前接口留空，H5 延续 `-1` 空值约定。以后如固件提供设备时钟，另记设备序号及其到主机时钟的映射。 |
| `control_time_ns` | 固定控制节拍时刻，派生 session-relative seconds 给 `RobotCommandFrame.timestamp`。实机命令发送、确认、反馈各记自己的时间。 |

FFG 串口接收线程把解析时间、位置和解析计数封成快照，`read_new()` 读取这份快照。相同角度可对应两次真实采样。新实时录制标记 `host_packet_received`，旧 H5 的时间来自应用读取缓存。ROS `JointState` 旋转关节采用弧度且同一消息的数据应来自同一记录时刻。 [本地串口读取](../gloves/src/ffg_capture/device.py) · [消息定义](https://github.com/ros2/common_interfaces/blob/humble/sensor_msgs/msg/JointState.msg)

### 控制节拍、匹配与退化

单侧首轮仿真用 60 Hz 控制节拍，每次推进四步 240 Hz 物理。FFG 初始按有线 100 Hz，TA 驱动从 100 Hz 轮询起测。两设备均按原速入缓冲。控制线程按绝对单调时钟调度，逾期记录 deadline miss 并跳过已错过的节拍，减少积压。

1. 每个 tick 对每侧取最新已到达的 FFG 样本。核对同一 `clock_id`、预期侧、当前 generation、严格递增的源序号与源时间、`valid/status` 和年龄上限。掉线、已知故障或 generation 改变清空相关队列。较早的有效样本不得掩盖刚发生的故障。
2. 在 FFG 时间的 ±配对窗口内，先排除未到达、快照不完整、状态禁止、四包跨度或最老分包年龄超限、以及序号早于上次接受帧的 TA 样本，再选绝对时间差最小的一份，同样近时选较早一份。已知故障禁止运动，未知故障状态保留三态语义并限制为只读或仿真验证，直至从端验收确认替代的状态检查。两流都可以在自己的 TTL 内复用原始帧，保留原序号、时间和过期点。同一个原始帧被重复使用时，`source_is_new=false`，控制每拍推进与按源帧更新映射应分别计时。
3. 配对失败时，组合模式抑制该侧的臂和手新目标，进入保持或减速。TTL 从原始样本时间计算。恢复时要求新的完整帧和当前控制授权，限速接回。更高等级故障进入锁存状态。单源调试采用独立配置并显式指定启用部件。
4. ROS 2 只在边界传输，采集发布队列保持有界，并核验发布与订阅 QoS 相容。源时间、有效性、代次和超时由应用层检查。离线数据集可按目标帧时间对前后 TA 样本做最短角差插值，保存两个源序号、插值权重，拒绝跨缺帧、重连或超阈值区间。实时可先用上述已到达样本匹配，避免为了等插值后帧额外缓冲。 [message_filters 源码](https://github.com/ros2/message_filters/blob/humble/src/message_filters/__init__.py) · [ROS 2 QoS](https://github.com/ros2/ros2_documentation/blob/humble/source/Concepts/Intermediate/About-Quality-of-Service-Settings.rst) · [消息同步等待的延迟分析](https://ruoxianglee.github.io/assets/files/papers/rtss2023.pdf)

有线离线试算起点为 FFG 年龄 35 ms、TA 年龄 30 ms、手臂和手套时间差 15 ms。TA 年龄从该快照最老分包算起，四包跨度也单独记录与设限。无线 30 Hz 的标称帧周期约为 33 ms，接近有线试算的 FFG 年龄上限。重新测量后，结合任务对时延和协调的要求调整节拍、TTL 或输出策略。先用上游 benchmark 测 TA 的请求耗时、完整率、分包跨度及超时，再以两设备实录量化配对率、超时和误触发。测物理动作到从端响应时，用独立的共同事件标记或高速相机量测，输入时间差表征主机观测配对。 [TA benchmark](https://github.com/linker-bot/linkerbot-teleop-arm/blob/109766554f56728da458aac6d74780d30378d1b1/docs/BENCHMARK.md)

### 单个控制节拍的调用顺序

```text
读取截止 control_time_ns 已到达的样本和最新设备状态
按有效性、年龄、代次和配对窗口得到每侧 accepted_pair 或拒绝原因
仅用新的源序号计算新的映射目标，复用时保留该目标的原始时间和过期点
用 control_time 推进滤波、限速或制动，并构造各部件 RobotPartCommand
assembler.prepare(robot_id, control_frame_id, control_seconds, updates)
output.submit({robot_id: frame}, steps=4)
assembler.commit(frame)
异步记录原始样本、配对身份、命令与回执
```

配对分量的过期点分别为 FFG 样本时刻加 FFG TTL、TA 最老分包时刻加 TA TTL。每拍重新检查当前配对的两个过期点。映射目标的接受序号按部件维护，过期点从同一原始帧导出，复用时保持固定。输出失败时不提交候选，并使用 `OutputReceipt` 记录已经尝试或完成的执行。重建会话时用当前从端回读初始化手臂和手的目标及滤波状态。 [装配器与重复源帧检查](../src/teleoperation/applications/robot_commands.py) · [输出回执](../src/teleoperation/simulation/robot_output.py)

## 数据接口与落盘

采集层内部继续使用设备专用的不可变样本。结构可用 Python dataclass 或对应 ROS 2 强类型消息承载。位置、源时间、原始身份和质量状态同包传输。

| 数据 | 字段与约束 |
| --- | --- |
| 共用帧身份 | `session_id`, `stream_id`, `side`, `generation`, `sequence`。FFG 用 `FFGSample.sequence` 以及驱动解析计数，TA 用 `ArmSnapshot.sequence` 及 transport generation。区分设备帧序号与主机生成的序号。 |
| 共用时间 | `clock_id`, `sample_time_ns`, `arrival_time_ns`, `timestamp_kind`, `device_time_ns?`。纳秒用整数，进程内配对保留整数精度。仅在现有命令边界换为相对会话秒。 |
| `FFGSample` | `positions_rad[21]`, `valid`, `status`，记录 `layout_id`、设备型号/固件、数据侧和标定 ID。保留固定通道索引，通道别名按设备标定确认。若收到力响应，另记 5 路原始回包、该包时间与序号、是否有效。 |
| `ArmSample` | `joint_names[7]`, `positions_rad[7]`, `valid`, `status`, `faults[7]`, `fault_valid[7]`。两侧来自同一 TA 完整快照并保留共享身份。保留四包 `rx_time_ns[4]`、`received_mask`，以便重放和审核完整度。 |
| 配对记录 | `control_frame_id`, `control_time_ns`, 手套与 TA 的原始身份、`age_ns`、带符号的 `arm_sample_time_ns - ffg_sample_time_ns`、TA 分包跨度、`source_is_new`、拒绝原因。缺样本用空值表达。 |
| 命令与执行 | 复用 `RobotCommandFrame` 的 `robot_id/spec_hash/parts`。各部件含目标关节名及弧度、观测来源时间、`target_sequence`、`target_expires_time`、`source_is_new` 和执行状态。重连时将接受序号按会话代次单调化，保存原序号。映射导致的滤波状态、配对状态与执行回执按提交结果处理，写入中途失败记录可能已发出的部件。 |

`CaptureRecorder` 目前具体实现只写 FFG，且 `realforce_valid` 表示数组存在。保留旧 `linker_motion_capture_v1` 读取路径和 `/streams/ffg_<side>` 的旧字段。多流写入时用扩展 schema，将 `/streams/linker_ta_left` 和 `/streams/linker_ta_right` 以各自原始速率记录。配对表通过源身份引用原始流。命令与回执使用现有机器人命令 H5 记录器，通过共同 `session_id`、`control_frame_id` 关联。会话元数据固定时钟域、设备/固件、标定与配置哈希、关节布局、安装变换、目标资产及阈值。录制队列满时记录丢弃范围，回放沿用原录制时轴并报告空窗。 [现有 FFG 数据接口](../gloves/docs/DATA_INTERFACE.md) · [FFG 记录器](../gloves/src/ffg_capture/recorder.py) · [命令契约](../src/teleoperation/contracts/robot_control.py) · [机器人命令记录器](../src/teleoperation/data/robot_command_recording.py)

## 力反馈的实现边界

上游文档示例描述使用每指矩阵峰值。固定提交的实际 `process_touch_data()` 读 `thumb_mass` 等五个 `*_mass` 字段，超过阈值后按增益映射并限幅。30 Hz 工作线程可以反复发送最近缓存值。板端阻力值的单位和控制权需与从端实际传感器字段、FFG 固件及串口回包核对。项目里的 `realforce` 来自手套回包缓存，当前 H5 不能从这个字段反推出远端的牛顿力。 [上游说明](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/motion/linkerforce/README_zh.md#力反馈说明) · [固定提交的触觉和发送代码](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/motion/linkerforce/retarget.py#L381-L485)

验证实机 L21 是否装有可用的五指触觉，从端持续输出对应侧的、带时效的触觉数据后，再做 `TactileSample → 五指阻力目标 → FFG 回包`。该路径采用自己的 TTL、限幅和斜率限制。数据丢失、解除使能、进程退出和重连均验证回到零阻力，并测试串口切断时设备自身的释放行为。先测接触提示与持续阻力，再评估闭环延迟与稳定性。DOGlove 的 LEAP 手与外加指尖力传感器实验可参考其接触和力反馈验证方法，其结果对应不同机械手和手套。 [DOGlove，RSS 论文](https://www.roboticsproceedings.org/rss21/p104.pdf)

## 本地验证与实施顺序

- 对 `gloves/outputs/sessions/ffg_left_20261126_165229.h5` 重读 4,292 帧。跨度 44.860 s，约 95.65 Hz。间隔 p50/p95/p99 分别为 10.38/11.57/12.01 ms，最大 39.89 ms。6 个间隔超过 20 ms，3 个超过 30 ms。所有设备时间为 `-1`，所有 `realforce_valid` 为真，五路 `realforce` 全零。H5 的 `sequence` 逐次加一，因此只证明写入序号连续。
- 复跑现有 `ffg_l21_static_benchmark.py`，4,292 帧映射通过记录中的静态异指间隙检查，11 路有 4,573/47,212 次截断，其中四指 3,604/34,336 次。PyBullet 直接设角后回读与目标一致。该检查覆盖映射与静态姿态，不含电机动态跟踪、接触力或夹持。TRON2A + L21 原入口另用本地 `assets/Tron2a/urdf/robot.urdf` 完成 4 秒无窗口预设轨迹。
- 基线项目中，FFG 控制、命令装配、命令契约、输出、记录、腕观测、腕目标和多机器人臂 IK 的现有 unittest 共 107 项通过，`gloves/tests` 现有 12 项通过。
- 同步对照使用以上实录 FFG 的主机时刻和合成 TA 快照。TA 起点比 FFG 晚 1.7 ms，分别按 200、100、50 Hz 生成，控制 tick 在 FFG 起点后 100 ms 开始，按 60 Hz 到最后一帧之前结束。设 35/30/15 ms 年龄与时间差边界。模拟假设样本到达即进入缓冲区，无传输或分包延迟。摘要如下，每格为 2,686 拍中通过数及通过帧的绝对时间差 p95。

| 合成 TA 频率 | 各取最新 | 取 FFG 时刻之前的最近 TA | 从已到达 TA 中取最近 |
| --- | ---: | ---: | ---: |
| 200 Hz | 2,683 / 7.42 ms | 2,684 / 4.78 ms | 2,684 / 3.36 ms |
| 100 Hz | 2,683 / 7.70 ms | 2,684 / 9.52 ms | 2,684 / 6.58 ms |
| 50 Hz | 2,543 / 13.54 ms | 1,999 / 14.26 ms | 2,544 / 13.54 ms |

200 与 100 Hz 下，在已到达的快照中选最近可减小时间差，而 50 Hz 时 15 ms 门槛开始影响通过率。100 Hz 条件下删除 20.000–20.100 s 的 TA 样本，最近匹配通过数下降到 2,678，缺帧超过 30 ms 后零配对通过。100 Hz 下最近匹配的通过帧较老输入年龄 p95 为 11.63 ms，各取最新为 10.10 ms。实录 FFG 涵盖主机读帧抖动，TA 结果来自合成时间线，真实时钟偏移、分包耗时、控制调度和操作者响应仍待测。

1. **采集可重放。** 在 Linux 同主机运行 FFG 原始采集与 TA 只读 benchmark，保存完整性、两个时钟的对照、源频率与四包跨度。补采开合手、逐轴动作、双手协调、设备断开和重连。
2. **仿真可执行。** 用同一段新录制跑配对、重定向与 `RobotOutput`。覆盖乱序、积压、超时、重复、两侧错路由、关节异常和重连，验证状态过期及回执关联。以仿真逐轴验收核对手臂目标，再做捏合、夹持、搬运、放置及有物体时的减速测试。
3. **真机有测量。** 从端先确认真实型号、固件、关节反馈、位置限位、通信和 watchdog。以退出、急停、丢包和不可信反馈作为独立验收用例。根据成对实录的 p50/p95/p99 配对差、各源有效年龄、丢配率、实际 TCP 误差和整链路动作延迟调整参数。上游维护驱动的 CI 与 FakeTransport 覆盖协议，涉及本机 CAN 适配器、实际 LTA1-02、L21 和 FFG 舵机的部分需要现场数据。 [厂商验证边界](https://github.com/linker-bot/linkerbot-teleop-arm/blob/109766554f56728da458aac6d74780d30378d1b1/docs/VALIDATION.md)
