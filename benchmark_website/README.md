# DexBench 双臂灵巧手遥操作基准平台

DexBench 是本项目自己的交互式仿真基准网站。它把已有遥操作代码、三款机器人、30 项任务和实验数据组织成一个统一界面，并允许用户选择输入方式、机器人和任务，在本机启动一次 PyBullet 评测。

## 第一版功能

- 项目成果首页与统一化技术链路；
- 30 项四级任务库与任务详情；
- H1-2、GR1-T2、G1 机器人参数；
- 历史三输入结果排行榜和逐任务结果；
- MediaPipe、Vision Pro、FFG + LTA 输入选择；
- 实时设备、本地录制和上传录制三种来源；
- 单 trial 实验启动、状态轮询、日志查看和中止；
- 成功状态、完成时间与 JSON 结果；
- 最近运行历史。

第一版不使用实验视频和截图，页面以文本、流程图、表格和实时日志组织成果。

## 启动

```powershell
cd teleoperation-system\benchmark_website
python server.py --port 8000
```

浏览器打开：

```text
http://127.0.0.1:8000
```

网站服务本身只使用 Python 标准库。仿真子进程需要安装 PyBullet 和项目依赖。

如果还没有可用的运行环境，可从仓库根目录安装：

```powershell
python -m pip install -r requirements-web.txt
```

## 运行环境自动发现

按以下顺序查找：

1. 命令参数 `--teleop-python`、`--assets-root`；
2. 环境变量 `TELEOP_ASSETS_ROOT`；
3. 当前仓库 `.venv` 和 `assets/`；
4. 本机 `PycharmProjects/PythonProject2` 中已有的虚拟环境与机器人资产。

也可以显式指定：

```powershell
python server.py `
  --teleop-python "C:\path\to\python.exe" `
  --assets-root "C:\path\to\assets"
```

## API

| Method | Path | 用途 |
|---|---|---|
| GET | `/api/tasks` | 30 项任务 |
| GET | `/api/robots` | 三款机器人 |
| GET | `/api/results` | 历史汇总结果 |
| GET | `/api/capabilities` | 运行环境与输入可用性 |
| GET | `/api/inputs` | 实时输入能力、录制文件和标定文件 |
| GET | `/api/runs` | 最近运行 |
| POST | `/api/runs` | 启动一次 trial |
| GET | `/api/runs/<id>` | 运行状态、日志和结果 |
| POST | `/api/runs/<id>/cancel` | 中止运行 |
| POST | `/api/uploads` | 上传 `.h5`、`.npz`、`.jsonl` 或 `.json` |

## 单次运行请求

```json
{
  "input_mode": "visionpro",
  "source": "recording",
  "recording_id": "</api/inputs 返回的录制 id>",
  "robot": "h1_2",
  "task": "pushcube",
  "max_sim_s": 60,
  "success_hold_ms": 500
}
```

`input_mode` 可为 `mediapipe`、`visionpro` 或 `ffg`；`source` 可为 `live` 或 `recording`。

## 运行产物

每次运行写入：

```text
benchmark_website/runs/<run_id>/
  request.json
  command.json
  run.log
  result.json
  public_result.json
```

运行目录不进入 Git。历史结果用于展示，新运行结果独立保存，不会静默覆盖已评审数据。

## 输入说明

- **MediaPipe**：支持摄像头或原始 `.npz` 回放；完整双臂控制需要 `hand_landmarker.task` 和 `pose_landmarker_lite.task`。
- **Vision Pro**：支持设备 IP 实时输入或录制的 `.h5`。
- **FFG + LTA**：支持 FFG 实时串口或录制 H5；LTA 支持实时 CAN 或录制 JSONL。FFG 标定文件和目标机器人映射参与运行。

当依赖、模型或文件缺失时，界面会显示原因并禁用对应入口。

## 仓库边界

机器人 URDF、mesh、模型权重和正式实验输出体积较大，可以不进入 Git。网页通过本地路径自动发现或通过启动参数连接这些资源。
