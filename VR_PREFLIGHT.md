# Vision Pro 现场运行与排查清单

本页用于头显、网络和现场跟踪检查。按机器人和编号运行共用实验时，使用 [VR 任务指南](vr/README.md)。

## 头显与网络

- Vision Pro 和电脑连接同一个可用局域网。
- 在头显中打开 Tracking Streamer，保持应用在前台。
- 记录 Tracking Streamer 显示的 IP 地址或房间码。
- 不要在电脑上同时启动另一个占用相同串流会话的程序。
- 如果使用公司/校园 WiFi，确认客户端之间允许互访；隔离网络会导致一直收不到数据。
- 建议先关闭 VPN 测试，确认链路后再逐项恢复。

## PyCharm 运行顺序

先运行 `python devtools/make_fake_vr_h5.py` 生成离线样例。

1. `Vision Pro Check`
2. `Vision Pro H5 Replay`
3. `Vision Pro Realtime`

`Vision Pro Check` 的正常输出：

```text
missing_modules=[]
sample_h5=... exists=True
robot_assets=... exists=True
```

`Vision Pro H5 Replay` 会加载三台机器人并运行 60 帧。

`Vision Pro Realtime` 会在控制台询问：

```text
Vision Pro Tracking Streamer IP / room code:
```

输入 IP 或房间码后回车。

首次启动会先显示 `preloading hand geometry...`，约需数秒构建手部参考坐标；
这一步在开始接收实时帧之前完成，因此不会把启动耗时计入腕部控制时钟。

## 时机与姿势

- PyBullet 窗口出现后，双手进入头显追踪视野。
- 双手向前平举、自然张开，保持约 1 秒，完成手指和腕部中性校准。
- 校准完成后机器人双臂应先对齐到肩高水平，再开始跟随手腕移动。
- 校准完成后先缓慢移动手腕，确认手臂方向。
- 再握拳、张开并单独弯曲手指，确认手部映射。
- 默认实时目标是 G1；三台机器人对比会增加 CPU 负载。

## 正常控制台信息

```text
VR-only source=live WiFi ...
recording -> outputs/vr_live/vr_live_....
wrist left: calibrating ...
wrist right: calibrating ...
wrist left: tracking
wrist right: tracking
```

周期性状态应同时出现：

```text
frames=...
hand_frames=...
wrist_frames=...
arm_updates=...
arm_valid_updates=...
```

## 常见现象

### 一直停在 calibrating

- 双手是否都在追踪范围内。
- 手掌和手腕是否清晰可见。
- 头显 Tracking Streamer 是否仍在前台。
- 是否只显示一只手；单手无法完成另一侧校准。
- 先运行 `Vision Pro H5 Replay`，排除仿真问题。

### 只有手在动，手臂不动

- 查看 `wrist_frames` 和 `arm_valid_updates`。
- `wrist_frames` 增长但 `arm_valid_updates` 不增长，通常是腕部姿态无效或标定帧不足。
- 将手掌朝向头显并保持稳定约 1 秒。

### 手和手臂都不动

- 检查 IP/房间码。
- 检查电脑与头显是否互访。
- 检查是否有另一个程序占用了串流。
- 检查 Windows 防火墙与 VPN。
- 关闭 PyBullet 后重新运行，确认串流线程能重新建立。

### 动作方向不对

- 重新保持中性姿势并完成校准。
- 先只运行 G1，减少画面判断难度。
- 不要用旧录制文件推断当前头显安装方向；现场以当前标定为准。

### 画面慢动作

程序会根据实际帧间隔换算物理步数，默认最多追赶 100 ms。
如果电脑负载过高：

```text
--robots g1
--arm-update-hz 10
--max-steps-per-frame 24
```

三机器人同时显示主要用于对比验收，不建议作为实时操作的第一档。

## 数据文件

实时运行自动保存到：

```text
outputs/vr_live/vr_live_YYYYMMDD_HHMMSS.h5
```

文件包括：

- 左右手原始 25×4×4 矩阵。
- 左右腕 4×4 位姿。
- 头显位姿。
- 左右前臂矩阵。
- pinch 距离。
- 重定向后的 L21 18 维角度。
- 有效标志和时间戳。
