"""Stable directory layout for camera-task figures used in reports and papers."""

from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "devtools" / "camera30_manifest.json"
DEFAULT_SOURCE_DIR = (
    ROOT / "outputs" / "paper_eval" / "camera30_20261128" / "snapshots")
DEFAULT_STATE_DIR = (
    ROOT / "outputs" / "paper_eval" / "camera30_20261128" / "_state")
DEFAULT_FIGURE_ROOT = ROOT / "paper_figures"

STAGE_DIRS = (
    Path("process") / "start",
    Path("process") / "grasp",
    Path("process") / "lift",
    Path("process") / "release",
    Path("final"),
    Path("legacy"),
)


def load_manifest(path: Path = MANIFEST_PATH) -> list[dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(payload["tasks"])


def task_dir(entry: dict, figure_root: Path = DEFAULT_FIGURE_ROOT) -> Path:
    return Path(figure_root) / (
        f"task_{int(entry['id']):02d}_{entry['task']}")


def task_paths(
        entry: dict, figure_root: Path = DEFAULT_FIGURE_ROOT) -> dict[str, Path]:
    base = task_dir(entry, figure_root)
    paths = {"root": base, "process": base / "process"}
    paths.update({str(stage).replace("\\", "/"): base / stage
                  for stage in STAGE_DIRS})
    return paths


def prepare_task(
        entry: dict, figure_root: Path = DEFAULT_FIGURE_ROOT) -> dict[str, Path]:
    paths = task_paths(entry, figure_root)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _stage_counts(base: Path) -> dict[str, int]:
    return {
        "start": len(list((base / "process" / "start").glob("*.png"))),
        "grasp": len(list((base / "process" / "grasp").glob("*.png"))),
        "lift": len(list((base / "process" / "lift").glob("*.png"))),
        "release": len(list((base / "process" / "release").glob("*.png"))),
        "final": len(list((base / "final").glob("*.png"))),
        "legacy": len(list((base / "legacy").glob("*.png"))),
    }


def write_task_note(
        entry: dict, status: str, report: Path | None = None,
        telemetry: Path | None = None, error: str | None = None,
        figure_root: Path = DEFAULT_FIGURE_ROOT,
        robot: str = "h1_2") -> Path:
    paths = prepare_task(entry, figure_root)
    counts = _stage_counts(paths["root"])
    status = str(status or "pending")
    note = paths["root"] / "README.md"
    note.write_text(
        f"""# Task {int(entry['id']):02d} - {entry['task']}

- 机械臂/手别：`{entry['side']}`
- 抓取策略：`{entry['strategy']}`
- 正式结果：`{status}`
- 报告：`{report if report else "尚未生成"}`
- 遥测：`{telemetry if telemetry else "尚未生成"}`
{f"- 错误：`{error}`" if error else ""}

## 图片分类

- `process/start/`：任务初始布置，{counts['start']} 张；
- `process/grasp/`：真实接触建立抓取约束，{counts['grasp']} 张；
- `process/lift/`：抓取建立后物体离台（「拿起来了」），{counts['lift']} 张；
- `process/release/`：明确张手并释放物体，{counts['release']} 张；
- `final/`：trial 结束状态，{counts['final']} 张；
- `legacy/`：不能作为本次正式证据的旧测试图，{counts['legacy']} 张。

## 论文图注模板

**任务开始。** {robot} 在 Task {int(entry['id']):02d}
（`{entry['task']}`）中的初始场景与操作姿态。

**抓取过程。** 操作员通过 MediaPipe 和 Dex 重定向控制 {robot}；手指与物体
形成真实接触后建立局部抓取约束。该图只证明抓取过程，不单独证明任务成功。

**拿起过程。** 抓取约束建立后物体离开台面（高度超过 5 cm）时的状态：这一张才
是「拿起来了」，`process/grasp/` 那张是接触/焊接的那一帧，物体还在台面上。

**释放过程。** 操作员明确张手，持续确认后删除抓取约束，物体恢复独立物理
状态。

**最终结果。** trial 结束时的场景状态。任务是否成功以正式 JSON 报告中的
任务判据为准，不以截图单独判定。

> 这些图片由仿真离屏渲染自动生成；不得把旧测试截图或非正式试跑截图冒充
> 当前成功证据。
""",
        encoding="utf-8",
    )
    (paths["root"] / "status.json").write_text(
        json.dumps({
            "task_id": int(entry["id"]),
            "task": entry["task"],
            "robot": robot,
            "status": status,
            "report": None if report is None else str(report),
            "telemetry": None if telemetry is None else str(telemetry),
            "error": error,
            "image_counts": counts,
            "updated": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return note


def update_index(
        entries: list[dict],
        figure_root: Path = DEFAULT_FIGURE_ROOT,
        robot: str = "h1_2") -> tuple[Path, Path]:
    figure_root = Path(figure_root)
    figure_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in entries:
        base = prepare_task(entry, figure_root)["root"]
        state_path = base / "status.json"
        state = (
            json.loads(state_path.read_text(encoding="utf-8"))
            if state_path.exists() else {})
        counts = _stage_counts(base)
        rows.append({
            "id": int(entry["id"]),
            "task": entry["task"],
            "side": entry["side"],
            "strategy": entry["strategy"],
            "status": state.get("status", "pending"),
            "start": counts["start"],
            "grasp": counts["grasp"],
            "lift": counts["lift"],
            "release": counts["release"],
            "final": counts["final"],
            "legacy": counts["legacy"],
            "directory": base.name,
        })

    table = [
        "| # | 任务 | 手别 | 策略 | 状态 | start | grasp | lift | release | final | legacy |",
        "|--:|---|---|---|---|--:|--:|--:|--:|--:|--:|",
    ]
    table.extend(
        f"| {row['id']:02d} | [{row['task']}]({row['directory']}/README.md) | "
        f"{row['side']} | `{row['strategy']}` | {row['status']} | "
        f"{row['start']} | {row['grasp']} | {row['lift']} | {row['release']} | "
        f"{row['final']} | {row['legacy']} |"
        for row in rows)

    readme = figure_root / "README.md"
    output_dir = (
        "outputs/paper_eval/camera30_20261128"
        if robot == "h1_2"
        else f"outputs/paper_eval/camera30_20261128_{robot}")
    readme.write_text(
        f"""# 30 任务实验图库

本目录专门保存写入实验报告和论文的仿真截图。运行产物继续保存在
`{output_dir}/`，这里是与代码分离、目录稳定的
论文图库。

目录规则：

```text
paper_figures/
  task_NN_<task>/
    process/start/    任务开始
    process/grasp/    真实接触建立抓取约束
    process/lift/     物体离台（「拿起来了」）
    process/release/  明确张手释放
    final/            trial 结束状态
    legacy/           不可作为当前正式证据的旧截图
    README.md         状态、证据路径与图注模板
    status.json       机器可读状态
```

图片是过程证据，不替代正式判据。成功与否只以对应 JSON 报告为准。

更新时间：{datetime.now():%Y-%m-%d %H:%M:%S}

{chr(10).join(table)}
""",
        encoding="utf-8",
    )

    index_csv = figure_root / "figure_index.csv"
    with index_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return readme, index_csv


def _marker_state(entry: dict, state_dir: Path) -> tuple[str, Path | None]:
    marker = Path(state_dir) / (
        f"task_{int(entry['id']):02d}_{entry['task']}.done")
    if not marker.exists():
        return "pending", None
    text = marker.read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("status="):
            return line.split("=", 1)[1].strip(), marker
    return "unknown", marker


def sync_existing(
        source_dir: Path = DEFAULT_SOURCE_DIR,
        state_dir: Path = DEFAULT_STATE_DIR,
        figure_root: Path = DEFAULT_FIGURE_ROOT) -> tuple[Path, Path]:
    entries = load_manifest()
    copied = []
    for entry in entries:
        base = prepare_task(entry, figure_root)["root"]
        source = Path(source_dir) / (
            f"{entry['task']}_h1_2_t0.png")
        if not source.exists():
            continue
        status, marker = _marker_state(entry, state_dir)
        stage = "final" if marker is not None else "legacy"
        destination = base / stage / source.name
        if not destination.exists():
            shutil.copy2(source, destination)
            copied.append(destination)
        report = (
            Path(state_dir).parent
            / f"vision_{int(entry['id']):02d}_{entry['task']}.json")
        telemetry = (
            Path(state_dir).parent
            / f"telemetry_{int(entry['id']):02d}_{entry['task']}.jsonl")
        note = (
            "历史截图；缺少当前正式完成标记，只作迭代记录。"
            if marker is None else None)
        write_task_note(
            entry, status, report=report, telemetry=telemetry, error=note,
            figure_root=figure_root)
    for entry in entries:
        base = task_dir(entry, figure_root)
        if not (base / "README.md").exists():
            write_task_note(entry, "pending", figure_root=figure_root)
    return update_index(entries, figure_root)


if __name__ == "__main__":
    readme, csv_path = sync_existing()
    print(readme)
    print(csv_path)
