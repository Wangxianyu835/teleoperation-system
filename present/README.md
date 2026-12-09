# 项目报告与展示素材

**双臂灵巧手遥操作仿真与手部动作重定向** · 中山大学大学生创新创业训练计划项目  
报告包含 MediaPipe、Vision Pro 和 FFG + LTA 三种遥操作方案、三机器人仿真平台及 30 项任务。下列图片、视频和静态展示页来自 2026 年 10 月 7 日的离线手部展示，代码基准为 `c57c165`。

![三种机器人仿真全景](images/01_three_robots.png)

## 阅读与播放

- 项目正文包含第 1.4 节技术路线、报告结构及各输入方案的成果。[项目总结](项目阶段成果.md)
- 旧版展示页支持图片浏览、MP4 播放和 GIF 预览。[图片与视频](index.html)
- [素材说明](素材说明.md)：数据来源、帧区间、生成方式、展示口径和复现方法。
- [素材元数据](素材元数据.json)：输入与输出 SHA-256、软件版本、视频参数和解码检查。
- [验收结果](验收结果.json)：素材数量、全部视频解码、链接完整性和输入保护检查。

将整个 `present` 文件夹复制到另一台电脑即可查看文档、图片、MP4 与 GIF，无需 Python、模型权重或仿真环境。素材重新生成需要原仓库代码及本机外部输入文件，详见素材说明。

MP4 为无声的 1280×720 H.264 视频，每段 10 秒、15 fps；另有 GIF 预览和封面可供使用。15 fps 是导出帧率，不是系统实时性能测量。

## 图片导航

| 图片 | 内容 | 建议用于 |
|---|---|---|
| [01 三机器人全景](images/01_three_robots.png) | H1-2 / GR1-T2 / G1，动作空间 38 / 36 / 28 维 | 项目平台介绍 |
| [02 原生手特写](images/02_native_hands.png) | 三机器人左右手结构 | 跨机器人适配 |
| [03 早期系统链路](images/03_system_flow.png) | 2026 年 10 月的链路状态 | 项目演进 |
| [04 手部流程](images/04_hand_pipeline.png) | 输入、对齐、模型与映射 | 技术路线 |
| [05 分层任务体系](images/05_task_levels.png) | 四级 30 个任务定义 | 任务框架成果 |
| [06 代表任务场景](images/06_task_scenes.png) | 四个真实代码构建的初始场景 | 仿真场景展示 |
| [07 左手对比](images/07_left_comparison.png) | 人手、预测 FK、H1 目标姿态 | 重定向展示 |
| [08 右手对比](images/08_right_comparison.png) | 同帧对应的三种表示 | 重定向展示 |
| [09 自由度覆盖率](images/09_dof_coverage.png) | 12 / 11 / 7 个自由度与有损映射 | 能力边界 |
| [10 工程验证](images/10_validation.png) | 测试、有效帧数、CPU / GPU 差异 | 验证证据 |

## 短视频导航

| 视频 | 时长 | MP4 | GIF 预览 | 展示内容 |
|---|---|---|---|---|
| 左手对比 | 10 s | [播放 / 下载](videos/left_comparison.mp4) | [动图](videos/left_comparison.gif) | 输入 → 预测 FK → H1 原生手目标姿态 |
| 右手对比 | 10 s | [播放 / 下载](videos/right_comparison.mp4) | [动图](videos/right_comparison.gif) | 右手对应的三面板对比 |
| 三机器人左手 | 10 s | [播放 / 下载](videos/three_robots_left.mp4) | [动图](videos/three_robots_left.gif) | 同一左手角度在三种原装手上的映射 |
| 三机器人右手 | 10 s | [播放 / 下载](videos/three_robots_right.mp4) | [动图](videos/three_robots_right.gif) | 同一右手角度在三种原装手上的映射 |

![左手重定向动态预览](videos/left_comparison.gif)

![三机器人左手映射动态预览](videos/three_robots_left.gif)

## 建议展示顺序（约 3 分钟）

1. 展示三台机器人，并按项目总结介绍三种遥操作输入与任务平台。[项目总结](项目阶段成果.md)
2. 播放左右手对比和三机器人回放视频，说明离线输入、预测结果与原装手目标姿态。
3. 展示代表任务与评估流程，按输入来源呈现实测结果及辅助设置。[相机结果](../docs/results-vs-teleopbench.md) · [FFG + LTA 结果](../docs/g1-ffg-lta-results.md) · [VR 现场记录](../docs/session-2026-12-07-vr-column.md)

视频呈现的是直接设置关节后的**映射目标姿态**，没有测量物理跟踪误差；真实记录属于已有离线采集，不是这次重新录制的相机画面。任务图片是初始场景，不表示任务成功。
