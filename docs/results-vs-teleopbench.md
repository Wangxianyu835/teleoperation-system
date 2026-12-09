# 实验结果汇总与 TeleOpBench 原论文对比

本文汇总 2026 年 12 月 6 日的 MediaPipe 相机实验。其他输入参见 [G1 FFG + LTA 试次结果](g1-ffg-lta-results.md)及 [Vision Pro 现场记录](session-2026-12-07-vr-column.md)。

记录日期：2026-12-06
数据集：`outputs/paper_eval/formal_results_all_robots.csv`（由 `vision_NN_*.json` 的正式报告抽取，
同一任务取最新一份；`*.invalid_*` / `*.previous_*` / `*.partial_*` 一律不计）
对照论文：TeleOpBench, arXiv 2505.12748v2（本地 PDF `2025TeleOpBench.pdf`），**Table 2 的
Vision-Based 列**

## 1. 实验条件（本项目）

| 项 | 取值 |
|---|---|
| 机器人 | Unitree H1-2 / Unitree G1 / Fourier GR1-T2 |
| 接口 | 单目摄像头 MediaPipe（pose + hand 21 点）+ Dex-Retargeting + 求解 IK |
| 场景 | PyBullet，本项目 `TaskScene` 布局层（把物体摆进可达带、台面统一） |
| 抓取 | 接触后触发 **proxy 焊接**（`grasp_assist`），与论文的"纯遥操作"不同 |
| 被试 | **1 人**（论文 4 人） |
| 每任务 trial | **1 次**（论文多次取百分比） |
| 指标 | 成功率 + 完成时间（与论文一致） |
| 成功保持 | 120 physics steps 连续成立 |

## 2. 逐任务对比

论文 Vision 列（成功率 / 时间）；"ours" 是本项目对应任务的最新正式结果（OK/FAIL + 完成时间）。
注意：**任务 9/10 不是同一个任务** —— 论文的 9 = *pot tomato plate*、10 = *pen brushpot*，
本项目跑到的是 9 = *pottomato*、10 = *pottray*。

| # | 任务（论文 / 本项目） | 论文 Vision | H1-2 | G1 | GR1-T2 |
|--:|---|---|---|---|---|
| 1 | pushcube / pushcube | 100% / 14.41 s | OK 13.9 s | OK 28.9 s | — |
| 2 | pickcube / pickcube | 70% / 30.79 s | OK 18.0 s | OK 7.1 s | OK 15.8 s |
| 3 | pickplacecube / pickplacecube | 80% / 14.95 s | OK 28.9 s | OK 75.2 s | OK 97.1 s |
| 4 | uprearcup / uprearcup | 40% / 24.79 s | FAIL（34.5 s 超时） | OK 21.2 s | OK 43.0 s |
| 5 | balltrashcan / balltrashcan | 60% / 23.11 s | FAIL（33.5 s） | OK 44.5 s | OK 30.2 s |
| 6 | ballmug / ballmug | 20% / 26.21 s | OK 26.5 s | OK 46.6 s | FAIL（77.8 s） |
| 7 | ballbimanual / ballbimanual | 0% / — | OK 26.1 s | OK 53.7 s | OK 62.4 s |
| 8 | potbimanual / potbimanual | 40% / 26.34 s | —（无正式报告） | ⚠ OK 6.3 s | ⚠ OK 8.3 s |
| 9 | pottomato**plate** / pottomato | 10% / 53.34 s | FAIL（40.8 s） | OK 18.3 s | — |
| 10 | **penbrushpot** / pottray | 0% / — | OK 67.6 s | **FAIL**（运行未产出完整报告，`exit=1`） | OK 42.2 s |

⚠ = 判据满足但**没有抓取**（`grasp_attach_count = 0`），是本项目布局把锅摆进判据区域造成的
"场景性成功"，不能算操作成功；正式统计里应剔除或重跑。

## 3. 汇总

**可比任务（1–8，任务名一致）**

| | 论文 Vision | H1-2 | G1 | GR1-T2 |
|---|---|---|---|---|
| 成功 / 已跑 | 8 项平均 42%（逐项百分比均值） | 5 / 7 = 71% | 8 / 8 = 100% | 6 / 7 = 86% |
| 成功任务平均时间 | ≈ 26.7 s（8 项有时间的均值） | 22.7 s | 35.4 s | 42.8 s |

**全部已跑任务（按本项目的 10 项任务集）**

| 机器人 | 已跑 | 成功 | 净成功率（剔除存疑的任务 8） | 成功任务平均时间 |
|---|---|---|---|---|
| H1-2 | 9 项（1–7、9、10） | 6 | 6 / 9 = 66.7% | 30.0 s |
| G1 | 9 项（1–9） | 9（任务 8 存疑） | 8 / 8 = 100%；按 10 项任务集算 8 / 10 = 80%（任务 10 失败） | 33.5 s |
| GR1-T2 | 8 项（2–8、10） | 7（任务 8 存疑） | 6 / 7 = 86%；按 10 项任务集算 6 / 10 = 60%（任务 1、6 失败，9 未跑） | 42.7 s |

论文 Vision 的同口径数字：30 个任务里选 10 个，逐项成功率 **100/70/80/40/60/20/0/40/10/0**，
平均 **42%**；成功项平均时间 **≈ 26.7 s**。

## 4. 和论文的差异从哪来（必须写进报告的部分）

1. **被试与 trial 数不同**：论文 4 名被试、每格多次试验；本项目 1 名被试、每格 1 次。
   单次 trial 的成功率只能是 0% 或 100%，**不做统计检验**（Wilson 区间在 n=1 时无意义）。
2. **场景被本项目重新布局**：`TaskScene` 会把物体摆进可达带、把台面统一到「肩 − 0.18 m」，
   论文用的是任务作者给的原始摆放。这使我们的可达性显著优于论文（尤其 G1 这种短臂机器人）。
3. **有抓取辅助**：接触后触发 proxy 焊接（`grasp_assist`）。论文的 Vision 管线是纯重定向，
   没有这层辅助；这是本项目为弥补单目视觉抖动加的措施，**不能当作纯遥操作成绩**。
4. **任务 9/10 不是同一任务**（见上表），只有 1–8 可直接比。
5. 论文的 Vision 短板（任务 4、6、7 差）在本项目没有复现：我们的 7（ballbimanual）是三台里
   最稳定的一项，说明瓶颈已经被布局层 + 焊接辅助绕开了。

## 5. 如果要在论文口径上"可比较"，还差什么

- 关掉 `grasp_assist`，用原始场景摆放跑一遍（`--scene-layout raw`），得到"纯遥操作"列；
- 每任务 ≥ 5 trial × ≥ 3 名被试，报 Wilson 95% 区间；
- 补齐任务 9/10 的论文同名任务（`pottomatoplate`、`penbrushpot`）；
- 任务 8 的两台"零抓取成功"剔除或重跑。

以上四条不满足时，本表只能写「本项目实现的 Vision 接口在 30 任务平台上的可行性验证」，
不能写「优于论文」。
