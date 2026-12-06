# Task 07 - ballbimanual

- 机械臂/手别：`both`
- 抓取策略：`ball_three_finger`
- 正式结果：`failed`
- 报告：`F:\simulation_platform\outputs\paper_eval\camera30_20261128_g1\vision_07_ballbimanual.json`
- 遥测：`F:\simulation_platform\outputs\paper_eval\camera30_20261128_g1\telemetry_07_ballbimanual.jsonl`
- 错误：`RuntimeError: Task did not produce a complete report (exit=1)`

## 图片分类

- `process/start/`：任务初始布置，1 张；
- `process/grasp/`：真实接触建立抓取约束，0 张；
- `process/lift/`：抓取建立后物体离台（「拿起来了」），0 张；
- `process/release/`：明确张手并释放物体，0 张；
- `final/`：trial 结束状态，0 张；
- `legacy/`：不能作为本次正式证据的旧测试图，0 张。

## 论文图注模板

**任务开始。** g1 在 Task 07
（`ballbimanual`）中的初始场景与操作姿态。

**抓取过程。** 操作员通过 MediaPipe 和 Dex 重定向控制 g1；手指与物体
形成真实接触后建立局部抓取约束。该图只证明抓取过程，不单独证明任务成功。

**拿起过程。** 抓取约束建立后物体离开台面（高度超过 5 cm）时的状态：这一张才
是「拿起来了」，`process/grasp/` 那张是接触/焊接的那一帧，物体还在台面上。

**释放过程。** 操作员明确张手，持续确认后删除抓取约束，物体恢复独立物理
状态。

**最终结果。** trial 结束时的场景状态。任务是否成功以正式 JSON 报告中的
任务判据为准，不以截图单独判定。

> 这些图片由仿真离屏渲染自动生成；不得把旧测试截图或非正式试跑截图冒充
> 当前成功证据。
