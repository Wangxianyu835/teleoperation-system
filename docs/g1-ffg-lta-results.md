# G1 的 FFG + LTA 仿真试验结果

2026 年 12 月 8 日在 PyBullet 中对 G1 运行编号 01–10 的任务，每项记录 1 次。报告试次的 `source` 为 `ffg_lta`，`control_side` 为 `both`，抓取辅助和鼠标抓取均关闭。

| 编号 | 任务 | 结果 | 成功完成时间（仿真秒） | 失败终止条件 |
| --- | --- | --- | ---: | --- |
| 01 | `pushcube` | 成功 | 10.446 | — |
| 02 | `pickcube` | 成功 | 8.675 | — |
| 03 | `pickplacecube` | 失败 | — | 仿真时间到限 |
| 04 | `uprearcup` | 失败 | — | 墙钟时间到限 |
| 05 | `balltrashcan` | 失败 | — | 墙钟时间到限 |
| 06 | `ballmug` | 成功 | 83.188 | — |
| 07 | `ballbimanual` | 失败 | — | 物体掉地 |
| 08 | `potbimanual` | 成功 | 22.067 | — |
| 09 | `pottomato` | 失败 | — | 仿真时间到限 |
| 10 | `pottray` | 失败 | — | 物体掉地 |

本轮汇总为 **4/10 次成功**，4 个成功试次的平均完成时间为 **31.094 仿真秒**。样本覆盖 G1 与这 10 项任务，每项 1 个试次。跨输入比较需要核对任务、辅助设置、试次数和操作者条件。[评估方法](task-evaluation.md)

来源为本机 `outputs/paper_eval/ffg30_g1/vision_<编号>_<任务>.json` 及同目录的 `telemetry_*.jsonl`。`vision_` 文件名前缀和 `policy=camera` 沿用通用编号入口的命名，所用设备以试次的 `source=ffg_lta` 为准。表中结果读取 `success`、`completion_time_s`、`wall_limit_hit` 和 `failure_reason`，仿真到限的试次运行 120 仿真秒。原始报告保存在本地 `outputs/`。
