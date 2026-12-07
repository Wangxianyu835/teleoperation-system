# H1-2 MediaPipe 自选 10 项实验结果

记录日期：2026-12-02  
分支：`restore/arm-1aaabb2`  
基线提交：`11b73ec`  
任务清单 SHA256：`8301AA557DAC4670A2C922A8B3928338106C4595F53A1FE5065A719355DB7E3B`

实验条件：

- 机器人：Unitree H1-2
- 输入：单目摄像头 MediaPipe pose + MediaPipe hand + Dex 重定向
- 摄像头：DirectShow，640x480
- 每个任务当前记录：1 trial
- 成功保持：120 physics steps
- 正式报告目录：`outputs/paper_eval/camera30_20261128`
- 截图目录：`paper_figures/task_NN_<task>`

## 结果表

该表采用论文 Table 2 的核心指标“成功率 + 完成时间”，但任务组合是本项目自选的 10 项，不能直接作为论文 Table 2 的复现值。

| ID | Task | Side | Trials | Successes | Succ. (%) | Time (s) | Formal result |
|---:|---|---|---:|---:|---:|---:|---|
| 01 | pushcube | right | 1 | 1 | 100 | 13.92 | success |
| 02 | pickcube | right | 1 | 1 | 100 | 17.97 | success |
| 03 | pickplacecube | right | 1 | 1 | 100 | 28.85 | success |
| 04 | uprearcup | right | 1 | 0 | 0 | - | failed |
| 05 | balltrashcan | right | 1 | 0 | 0 | - | failed |
| 06 | ballmug | right | 1 | 1 | 100 | 26.54 | success |
| 07 | ballbimanual | both | 1 | 1 | 100 | 26.15 | success |
| 08 | potbimanual | both | 1 | - | - | - | incomplete report |
| 09 | pottomato | right | 1 | 0 | 0 | - | failed |
| 10 | pottray | both | 1 | 1 | 100 | 67.60 | success |

当前正式成功：`6/10 = 60%`。平均成功完成时间：`30.17 s`
（仅对 6 个正式成功 trial 求平均）。

## 证据清单

PNG 数量包含各任务目录下的正式图和 `legacy` 归档图。

| ID | Report | Telemetry files | Telemetry size (MiB) | PNG files | Legacy PNG |
|---:|---|---:|---:|---:|---:|
| 01 | yes | 1 | 0.97 | 1 | 0 |
| 02 | yes | 1 | 1.48 | 1 | 0 |
| 03 | yes | 1 | 2.24 | 1 | 0 |
| 04 | yes | 1 | 3.06 | 1 | 0 |
| 05 | yes | 1 | 3.05 | 2 | 0 |
| 06 | yes | 1 | 2.48 | 7 | 3 |
| 07 | yes | 2 | 4.20 | 6 | 1 |
| 08 | no complete report | 3 | 7.18 | 37 | 37 |
| 09 | yes | 4 | 6.33 | 19 | 8 |
| 10 | yes | 2 | 10.28 | 8 | 0 |

## Task 8 补充记录

`potbimanual` 的当前规范报告 `vision_08_potbimanual.json` 不存在。
可用的 `partial_proxy` 报告为：

```text
outputs/paper_eval/camera30_20261128/
  vision_08_potbimanual.partial_proxy_20261129.json
```

该报告记录 `1/1`、`35.05 s`，但成功依赖接触门控后的 proxy 吸附约束。
按项目规则，这只属于 `partial_proxy` 辅助验证，不计入上表的正式成功率。

## 失败试次

- Task 04：`success=false`，最长成功保持 `38/120` steps。
- Task 05：当前规范报告 `success=false`，没有抓取挂接。
- Task 09：当前规范报告 `success=false`，最长成功保持 `35/120` steps。

失败试次保留原始正式报告和遥测，不用旧成功记录覆盖。

## 证据文件

每项任务均按以下形式保存证据：

```text
outputs/paper_eval/camera30_20261128/
  vision_NN_<task>.json
  telemetry_NN_<task>_right.jsonl
  telemetry_NN_<task>_left.jsonl        # side=both 时

paper_figures/task_NN_<task>/
  process/start/
  process/grasp/
  process/release/
  final/
  legacy/
```

逐帧遥测包含操作者腕目标、仿真腕点、IK 残差、手部跟踪、接触候选、
抓取约束和任务判据。原始 MediaPipe 21 点手部关键点和人体 pose 原始坐标
未完整写入遥测；当前保存的是重定向和映射后的控制数据。

## 可比性边界

- 每项目前只有 1 trial，成功率只能是 `0%` 或 `100%`，不能与论文多次试验
  得到的百分比做统计比较。
- 本表使用的是自选 10 项，不是论文 Table 2 选出的那 10 项。
- 相机丢失、操作者姿态和现场光照会影响 trial，但报告保留原始结果，不筛选
  成功样本。
- 截图只作过程证据，任务是否成功以正式 JSON 为准。
