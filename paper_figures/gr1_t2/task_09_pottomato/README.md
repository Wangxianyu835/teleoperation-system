# Task 09 - pottomato

- 机械臂/手别：`right`
- 抓取策略：`generic_contact`
- 正式结果：`success`
- 最好试次摘要：`F:\simulation_platform\paper_figures\gr1_t2\task_09_pottomato\best_trial_recovery.json`
- 遥测：`F:\simulation_platform\outputs\paper_eval\camera30_20261128_gr1_t2\telemetry_09_pottomato.jsonl`
- 数据备注：`原始完整 JSON 未生成；遥测恢复摘要已满足连续 success 判据`
- 操作备注：`番茄位于锅面边缘但未掉落，按用户确认计入成功`

## 图片分类

- `process/start/`：任务初始布置，1 张；
- `process/grasp/`：真实接触建立抓取约束，2 张；
- `process/release/`：明确张手并释放物体，2 张；
- `final/`：trial 结束状态，0 张；
- `legacy/`：不能作为本次正式证据的旧测试图，11 张。

## 论文图注模板

**任务开始。** gr1_t2 在 Task 09
（`pottomato`）中的初始场景与操作姿态。

**抓取过程。** 操作员通过 MediaPipe 和 Dex 重定向控制 gr1_t2；手指与物体
形成真实接触后建立局部抓取约束。该图只证明抓取过程，不单独证明任务成功。

**释放过程。** 操作员明确张手，持续确认后删除抓取约束，物体恢复独立物理
状态。

**最终结果。** trial 结束时的场景状态。任务是否成功以正式 JSON 报告中的
任务判据为准，不以截图单独判定。

> 这些图片由仿真离屏渲染自动生成；不得把旧测试截图或非正式试跑截图冒充
> 当前成功证据。
