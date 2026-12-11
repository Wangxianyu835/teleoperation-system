# DexBench · 双臂灵巧手遥操作基准网站

一个可直接部署的、以仿真评测为中心的双臂灵巧手遥操作（dual-arm dexterous teleoperation）基准网站。风格与信息结构参考 TeleOpBench：任务库、机器人、输入模态、排行榜、任务详情和本地运行入口。

![DexBench site preview](assets/figures/site-preview.jpg)

## 包含什么

- **Hero + 演示视频**：三款机器人仿真画面，统一场景与判据。
- **Pipeline**：输入 → 重定向 → PyBullet 评测的链路图。
- **30 项任务库**：Level 1–4 筛选，本轮 10 项主评测集高亮。
- **任务详情**：每项任务的目标、成功判据、三种输入的结果。
- **排行榜**：总体成功率 / 平均完成时间 + 逐任务结果表。
- **机器人卡片**：H1-2、GR1-T2、G1 的动作空间和手部自由度。
- **零依赖服务**：`server.py` 同时托管静态站点和只读 JSON API。
- **仿真适配器**：`simulator_adapter.py` 把网页 trial 计划接到现有实验入口，默认 dry-run。

## 目录

```text
benchmark_website/
├── index.html
├── styles.css
├── app.js
├── server.py
├── simulator_adapter.py
├── data/
│   ├── tasks.json
│   ├── robots.json
│   └── results.json
└── assets/
    ├── robots/
    ├── tasks/
    ├── demo/
    └── figures/
```

## 本地运行

只依赖 Python 3.10+，不需要 Node、不需要安装包。

```bash
cd benchmark_website
python server.py --port 8000
# open http://localhost:8000
```

也可以纯静态：

```bash
python -m http.server 8000 -d benchmark_website
```

> 不要直接双击 `index.html`：浏览器会阻止 `fetch(data/*.json)`。用上面的本地服务。

## API

| Method | Path | 内容 |
|---|---|---|
| GET | `/api/health` | 服务状态 |
| GET | `/api/summary` | 机器人 / 任务 / 主评测集数量 |
| GET | `/api/tasks` | 30 项任务 |
| GET | `/api/robots` | 三款机器人参数 |
| GET | `/api/results` | 总体 + 逐任务结果 |

示例：

```bash
curl http://localhost:8000/api/summary
curl http://localhost:8000/api/tasks
```

## 数据格式

### `data/tasks.json`

```json
{
  "id": 1,
  "slug": "pickcube",
  "name": "pickcube",
  "cn": "拾取方块",
  "level": 1,
  "suite": 2,
  "image": "assets/tasks/02.png",
  "criteria": "Lift the cube clear of the table."
}
```

- `suite` 为 `null` 表示只在任务库中，不在本轮 10 项主评测集。
- `image` 为 `null` 时前端显示序号占位图。

### `data/results.json`

```json
{
  "overall": [
    {"input": "Vision Pro", "success": 29, "total": 30, "rate": 96.7, "time": 27.0}
  ],
  "per_task": [
    {"suite_id": 2, "slug": "pickcube", "MediaPipe": {"success": 100, "time": 14}, "...": "..."}
  ]
}
```

替换成新实验结果即可，前端无需改代码。

## 接仿真

`simulator_adapter.py` 不硬编码实验入口，避免和现有 CLI 漂移：

```bash
# 只打印计划
python simulator_adapter.py --task pickcube --robot h1_2 --input "Vision Pro"

# 接到真实入口
export TELEOP_RUNNER="python -m teleoperation.applications.robot_session"
python simulator_adapter.py --task pickcube --robot h1_2 --input "Vision Pro" --execute
```

如果你的参数名不同，只改 `build_argv()` 这一处。

## 部署到 GitHub Pages

仓库根目录已带 `.github/workflows/pages-benchmark.yml`：

1. 推送 `benchmark_website/`；
2. GitHub → Settings → Pages → Source 选 **GitHub Actions**；
3. 手动运行 workflow，或推到 `feat/benchmark-website` 分支；
4. 页面地址：`https://<user>.github.io/teleoperation-system/`。

因为站点在子目录，所有资源使用相对路径，无需改 base。

## 替换成你的数据

1. 把新的任务截图放进 `assets/tasks/`；
2. 更新 `data/tasks.json` 的 `image`、`suite`、`criteria`；
3. 更新 `data/results.json`；
4. 刷新页面。

## 数据口径

- 总体：每任务 × 3 个机器人 = 3 个 trial；10 项主评测集共 30 个格子。
- 成功率 = 成功 trial / 有效 trial。
- 完成时间只统计成功 trial；无成功 trial 记为 `null`，图中显示 `—`。
- 论文对照使用 TeleOpBench Table 2（仿真），不做跨协议绝对值比较。

## 来源与引用

任务体系与评测思想参考：

> TeleOpBench: A Simulation Benchmark for Dual-Arm Dexterous Teleoperation.

本仓库的仿真、任务和结果来自本项目 2026 年结项材料。图片仅用于项目展示；如公开发布，请确认素材授权。
