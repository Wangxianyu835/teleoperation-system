# 双臂灵巧手遥操作项目总览

本项目建立了从人体动作采集、机器人动作重定向到仿真操作评估的工程链路。主实验平台为 PyBullet，支持 Unitree H1-2、Fourier GR1-T2 和 Unitree G1 三台机器人，参考 TeleOpBench 组织了四级共 30 项桌面操作任务。[报告正文与章节安排](../present/项目阶段成果.md)

## 技术路线

| 输入 | 人体观测 | 控制方式 |
| --- | --- | --- |
| MediaPipe 单目摄像头 | 同帧上肢与手部关键点 | 肩、肘、腕观测经坐标对齐和标定得到臂目标，由机器人 IK 求解，手部可用原生手型 NN 或 Dex 后端 |
| Apple Vision Pro | 左右手骨架与腕部位姿 | 重定向手指姿态，以腕目标驱动双臂 IK。编号任务使用其 VR 输入桥接，独立几何控制入口提供另一条运行路径 |
| Linker FFG + Linker TA | 左右手套通道读数、CAN 双臂关节快照 | 按侧标定手套后映射到原生手关节，Linker TA（LTA）按机器人配置做双侧零位、轴向、增益与限位映射 |

机器人适配层将手臂与手指目标转换为目标型号的原生关节命令，控制会话负责命令装配与执行。任务工具负责场景初始化、物理步进、成功判定、仿真计时和实验产物。TRON2A + L21 另有独立场景，用于标定、模型回放和控制开发。[架构与模块边界](architecture.md) · [观测和命令契约](contracts.md)

项目也支持离线链路。可采集并对齐手部关键点，训练共享、侧别或目标手型模型，导出关节目标并在仿真中回放。VR 录制和 FFG 采集也有专用回放或检查入口。[离线手部重定向](RETARGETING_PIPELINE.md) · [VR 录制与回放](../README_VR.md) · [FFG 数据采集](../gloves/README.md)

## 验证范围

- **编号任务**覆盖三种输入入口及三台机器人。每个任务与机器人组合都需单独验证，记录输入方式、辅助设置、试次数和运行版本。[运行指南](../README_TASKS.md) · [30 项成功判据](experiment-task-criteria.md)
- **MediaPipe**已有逐任务成功和失败记录，以及论文 Vision 列对照。现有样本采用本项目场景与配置，部分相机试次启用接触辅助，试次数和论文实验不同。[相机结果与论文对照](results-vs-teleopbench.md) · [H1-2 自选十项记录](h1_2_mediapipe_10task_results.md)
- **Vision Pro**已有回放及现场控制检查，可按编号运行任务。编号任务的逐项结果应按对应报告登记。[VR 任务指南](../vr/README.md) · [12 月 7 日现场记录](session-2026-12-07-vr-column.md)
- **FFG + LTA**已接入编号任务。2026 年 12 月 8 日，G1 在编号 01–10 的单次试验中成功 4 项，成功试次平均耗时 31.094 仿真秒。真机从端与触觉力反馈闭环仍需专项验证。[设备接入](ffg-linker-ta-integration.md) · [G1 试次明细](g1-ffg-lta-results.md)

## 文档导航

| 要做的事 | 入口 |
| --- | --- |
| 安装、查资源路径、采集或训练 | [主 README](../README.md) · [米制数据采集](world-landmark-capture.md) |
| 驱动原生手、双臂或 TRON2A | [统一控制](native-hand-control.md) · [多机器人双臂](multi-robot-arm.md) · [TRON2A + L21](tron2a-l21-demo.md) |
| 连接头显或采集手套数据 | [Vision Pro 现场检查](../VR_PREFLIGHT.md) · [FFG 采集](../gloves/README.md) · [FFG 数据接口](../gloves/docs/DATA_INTERFACE.md) |
| 跑任务、核对判据和汇报结果 | [任务运行](../README_TASKS.md) · [实验方法](task-evaluation.md) · [素材索引](../present/README.md) |
| 修改代码或核对历史 | [工程约定](CONVENTIONS.md) · [仓库检查点规则](../AGENTS.md) · [历史文档索引](DOCUMENT_HISTORY.md) |
