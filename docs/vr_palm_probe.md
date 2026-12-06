# Vision Pro 掌心标定探针

该探针用于校准原始视觉数据与 H1-2 掌面坐标系之间的固定关系：

```text
Vision Pro 腕部位姿 × 腕局部手部矩阵
                    -> Vision Pro 世界掌心坐标系
H1-2 hand_base/index/middle 连杆位置
                    -> H1-2 实际掌心坐标系
```

PyBullet 中红线表示目标掌心法线，青色线表示机器人实际掌心法线。
探针还会记录原始 H5、掌心法线、前臂方向和误差 CSV。

## 运行方式

在 PyCharm 选择 `VR Palm Probe`，点击运行并输入 Tracking Streamer 的 IP。
控制台每次显示动作要求后，准备好再按回车。

1. 双臂向前平伸，掌心向下，五指自然张开并保持不动。
   控制台显示左右手均为 `20/20` 后会自动进入下一阶段。
2. 缓慢将双侧掌心转向地板，然后转回中间。
3. 缓慢将双侧掌心转向天花板，然后转回中间。
4. 双手缓慢向左偏腕，完成后回到中间。
5. 双手缓慢向右偏腕，完成后回到中间。
6. 缓慢屈肘和伸肘，肩部尽量保持不动。
7. 缓慢张开双手，然后完全握拳，再张开。

## 输出文件

```text
outputs/vr_calibration/<时间>_wifi/
|-- h1_2_calibration.json
|-- probe_input.h5
|-- probe_report.csv
`-- summary.json
```

`probe_report.csv` 记录 Vision Pro 目标掌心法线、H1-2 实际掌心法线、
掌心角度误差和前臂方向误差。`probe_input.h5` 保存原始 VR 数据，后续修改
重定向算法时可以直接回放，不需要重复佩戴头显采集。
