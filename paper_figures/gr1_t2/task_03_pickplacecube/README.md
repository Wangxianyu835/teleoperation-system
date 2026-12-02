# Task 03 - pickplacecube

- 机械臂/手别：`right`
- 抓取策略：`cube_two_finger`
- 正式结果：`failed`
- 报告：`F:\simulation_platform\outputs\paper_eval\camera30_20261128_gr1_t2\legacy\vision_03_pickplacecube.invalid_initial_overlap_20261202_214755.json`
- 遥测：`F:\simulation_platform\outputs\paper_eval\camera30_20261128_gr1_t2\legacy\telemetry_03_pickplacecube_right.invalid_initial_overlap_20261202_214755.jsonl`
- 作废原因：`方块初始中心距盘心仅 53.7 mm，已在盘内；试次移入 legacy`


## 图片分类

- `process/start/`：任务初始布置，0 张；
- `process/grasp/`：真实接触建立抓取约束，0 张；
- `process/release/`：明确张手并释放物体，0 张；
- `final/`：trial 结束状态，0 张；
- `legacy/`：不能作为本次正式证据的旧测试图，2 张。

## 论文图注模板

**任务开始。** gr1_t2 在 Task 03
（`pickplacecube`）中的初始场景与操作姿态。

**抓取过程。** 操作员通过 MediaPipe 和 Dex 重定向控制 gr1_t2；手指与物体
形成真实接触后建立局部抓取约束。该图只证明抓取过程，不单独证明任务成功。

**释放过程。** 操作员明确张手，持续确认后删除抓取约束，物体恢复独立物理
状态。

**最终结果。** trial 结束时的场景状态。任务是否成功以正式 JSON 报告中的
任务判据为准，不以截图单独判定。

> 这些图片由仿真离屏渲染自动生成；不得把旧测试截图或非正式试跑截图冒充
> 当前成功证据。
