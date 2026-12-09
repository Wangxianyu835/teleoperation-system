# Vision Pro 独立几何遥操作

本页说明 `main.py` 的独立几何链路。参加与相机、FFG 共用判定流程的编号任务时，使用 [VR 编号任务指南](vr/README.md)。

```text
Vision Pro Tracking Streamer
        │ WiFi
        ▼
VisionProInput / VisionProReplayInput
        ├── 左右手 25×4×4 矩阵
        │       → 25 点手掌局部坐标
        │       → 三帧掌长归一化
        │       → GeometricHandRetargeter
        │       → H1-2 / GR1-T2 / G1 原装手
        └── 左右腕 4×4 位姿
                → WristSceneController
                → 三机器人手臂 IK
                         │
                         ▼
                  PyBullet GUI
```

该入口不连接数据手套，不需要 NN checkpoint，也不依赖 dex_retargeting。

## PyCharm 实时运行

项目已附带三个运行配置：

- `Vision Pro Check`：不连接设备，检查依赖、样例数据和机器人资源。
- `Vision Pro H5 Replay`：用已有 H5 验证重定向和仿真。
- `Vision Pro Realtime`：启动后输入头显 IP。

每次启动仿真：

1. 在 Vision Pro 中打开 Tracking Streamer，等它进入 Ready 并显示 IP。
2. 在 PyCharm 右上角运行配置下拉框选择 `Vision Pro Realtime`。
3. 点击绿色三角运行。
4. 控制台询问 `Vision Pro Tracking Streamer IP / room code` 时输入头显 IP 并回车。
5. 双手放到视野内，**向前平举、掌心自然朝向头显并保持约 1 秒**，完成手部与腕部中性校准。机器人手臂会先对齐到这个水平姿势。
6. PyBullet 窗口出现后，移动手腕和手指控制 H1-2。
7. 按 `Ctrl+C` 或关闭窗口结束。

如果 `outputs/vr_calibration` 中存在有效的 v2 掌心校准，`Vision Pro Realtime`
会自动加载最新文件，并输出：

```text
palm calibration -> outputs\vr_calibration\<时间>_wifi\h1_2_calibration_v2.json
```

掌心控制使用校准后的掌面朝向和 H1-2 完整手臂 IK；旧版 v1 校准会被拒绝。

实时配置默认使用单机器人近景：相机距离约 `1.5 m`，对准机器人上半身和双手。
窗口中仍可用鼠标滚轮继续缩放。使用多机器人对比时选择 `--view full`。

默认实时模型是 H1-2，每只手有 5 根手指和 12 个手部关节。原 G1 只有
拇指、食指和中指；如果需要切回 G1，在运行参数中使用 `--robots g1`。

实时运行默认保存原始数据到：

```text
outputs/vr_live/vr_live_YYYYMMDD_HHMMSS.h5
```

文件包含：

- 左右手原始 `25×4×4` 变换矩阵。
- 左右腕 `4×4` 位姿。
- 输入有效标志。
- 几何重定向后的左右手 L21 18 维角度。
- 时间戳。

## 用已有 Vision Pro 数据验证

运行 `python devtools/make_fake_vr_h5.py` 生成离线样例。也可以将路径换成已有的 Vision Pro 录制文件。
在 PyCharm 的 Program arguments 中填：

```text
--input-h5 outputs/tmp_probe/fake_vr.h5 --headless --frames 60
```

该模式不连接头显，也不会保存新 H5，适合先验证重定向和仿真。
该运行配置会显式加载 H1-2、GR1-T2、G1 三台机器人用于视觉验收。

## 命令行等价

实时：

```powershell
.\.venv\Scripts\python.exe main.py --ip <IP>
```

默认只加载 G1，以保证实时帧率。需要三台机器人对比时显式加：

```text
--robots h1_2 gr1_t2 g1
```

手部输入默认按 30 Hz 处理；较重的双臂 IK 默认每 100 ms 更新一次
(`--arm-update-hz 10`)，中间帧保持上一条已求解手臂目标。需要更高手臂更新率时可
提高该值，但会增加 CPU 延迟。

物理步数会按实际帧间隔自动换算，帧较慢时会适当追赶，避免仿真变慢动作；
默认每帧最多追赶 100 ms。

回放：

```powershell
.\.venv\Scripts\python.exe main.py `
  --input-h5 outputs\tmp_probe\fake_vr.h5 `
  --headless --frames 60
```

## 环境安装

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-vr-cpu.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps --no-build-isolation
```

已配好的 `teleoperation-vr` 环境可直接用于运行。新建环境时，依赖清单需要本地提供
`vendor/avp_stream-2.51+opencvcontrib1-py3-none-any.whl`，该文件由环境维护者提供。

## 能力边界

- 手部：Vision Pro 的 25 个手部矩阵，通过零权重几何算法重定向。
- 手臂：Vision Pro 只提供腕/前臂，使用腕目标驱动 IK；不声称提供肩肘完整骨骼。
- 机器人：默认 H1-2 五指手实时控制；G1、GR1-T2、H1-2 可显式加载。
- 右手和左手分别校准、分别丢失和恢复。
- 独立入口使用几何后端。原生手 NN/Dex 的选用见[统一控制指南](docs/native-hand-control.md)。
- 真实头显网络链路的最终验收必须在连接 Vision Pro 后完成。
