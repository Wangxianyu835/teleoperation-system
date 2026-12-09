# FFG 到 L21 映射调研

本文记录 L21 的离线映射研究。三款实验机器人通过原生手适配器运行 FFG 输入，并与 LTA 双臂采集组合。[当前接入与任务入口](ffg-linker-ta-integration.md)

## LinkerBot 上游实现

LinkerFFG 的 ROS 2 SDK 分别保存手套读数和目标机械手角度的姿态锚点。
通常采集张手、O 型和握拳。关闭握拳采集时，可以从张手到 O 型的差值外推握拳读数。
不同目标手分别配置输入索引、权重和目标姿态。L25 走 G20 适配器。
[FFG 标定说明](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/motion/linkerforce/README.md#calibration-details) ·
[ROS 2 分派](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/motion/linkerforce/retarget.py#L145-L218)

L25/G20 的常用配置从弯曲通道提取归一化读数，按权重融合，并用开手到 O 型的直线
计算目标。配置可以在 O 型之后外推，直到目标握拳角。配置中的四指根部屈曲使用
零起始的 6、10、14、18，末端屈曲使用 8、12、16、20。拇指的根部和末端
屈曲使用 2 和 4。L25 URDF 通过 mimic 关系联动拇指 IP。
[通道与姿态配置](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/motion/linkerforce/config/lffg1/g20_config.py#L2-L431) ·
[融合与外推实现](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/linkerhand/handcoreex.py#L748-L887) ·
[L25 手模型](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/assets/robots/hands/linker_hand/l25_right/linkerhand_l25_right.urdf)

官方的第三方接入指南和 O20 适配器还给出另一种分段实现。先找包含当前读数的
张手到 O 型区间，再找 O 型到握拳区间。各段可接受递增或递减的读数，两段重叠时
第一段优先。遇到重叠区，同一标量可能代表两段动作，增加锚点也无法消除这个歧义。
[第三方映射指南](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/motion/linkerforce/THIRD_PARTY_HAND_MAPPING_zh.md#L109-L192) ·
[O20 分段实现](https://github.com/linker-bot/linkerhand-telop-ros2/blob/6937aba022699af574ae7b13a3275e704989b572/src/linkerhand_retarget/linkerhand_retarget/motion/linkerforce/hand/linkerforce_o20.py#L267-L289)

## 本仓库的离线预览

11 月 26 日同次标定中，`index_middle_flex` 从张手的 5.1482 rad 增加到
O 型的 5.6027 rad，握拳时又回到 5.3484 rad。同一个读数可以出现在 O 型之前
和之后。可先换用能区分这三个锚点的通道。若要保留该信号，可与其他屈曲通道
融合后在录制上检查单调性，或用多通道判断手势阶段并加滞回，再选择插值区间。

本地 L21 将四指的远端屈伸合并为一个可控 PIP，示例用每指的 `*_tip_flex`
驱动 PIP。拇指把通道 2、3、4 分别映射到独立的 `thumb_cmc_pitch`、
`thumb_mcp`、`thumb_ip`。这是依据本地关节拓扑及回放做出的仿真配置，
具体解剖对应仍需用隔离动作确认。四指握拳目标设为 1.25 rad，左右拇指的屈伸握拳目标均为
0.65、0.70、0.70 rad。11 月 21 日标定的拇指指尖跨度接近零，样例配置允许该
通道在跨度低于 0.05 rad 时回到参考位并记录警告。

左右手均将通道 1 `thumb_rotation_side_1` 映射到 `thumb_cmc_yaw`。食指和中指伸直时，
满行程目标为 1.60 rad。随着这两指屈曲，基础映射会向 `flexed_fingers_target_rad`
设定的 0.40 rad 过渡。当手套同时给出拇指屈曲和对掌信号时，映射逐步采用
`thumb_grasp_targets_rad` 的半闭合与全闭合目标，协调拇指根部和指节以缩小抓握间距。
两侧模型的 yaw 轴方向相反，均以正角度
表示向掌心旋转。输入分别使用对应手套的张手和握拳标定。通道 1 的标定跨度低于
0.05 rad 时，yaw 保持参考位。通道 0 的侧摆需要采集独立动作，以确认输入幅度和方向。

右手通过 `extended_fingers_use_opose` 采用自己的 O 型读数作为伸指时的 yaw 满行程输入。
食指和中指逐渐弯曲时，输出过渡到张手到握拳的基础映射，抓握权重也来自原始张手到握拳比例。
旧标定缺少稳定、可用的 O 型数据时会记录警告，并使用张手到握拳跨度。
[映射配置](../gloves/configs/ffg_l21_left_mapping.example.json) ·
[L21 左手模型](../assets/l21/left/linkerhand_l21_left.urdf)

11 月 26 日同一份 4,292 帧录制中，四指 8 路输入的截断比例从
9,445 / 34,336 降到 3,604 / 34,336。旧版拇指握拳目标为 0.4、0.6、0.6 rad，
实测行程分别约为 0.400、0.600、0.578 rad，静态异指间隙检查未拦截姿态。两份 11 月 21 日
录制用各自 H5 中的标定也可回放，拇指 IP 保持参考位。静态结果验证了角度
映射与模型回读。物体接触、持续夹持和举升是另外的仿真验收项目。
