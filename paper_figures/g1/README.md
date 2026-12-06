# 30 任务实验图库

本目录专门保存写入实验报告和论文的仿真截图。运行产物继续保存在
`outputs/paper_eval/camera30_20261128_g1/`，这里是与代码分离、目录稳定的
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

更新时间：2026-12-06 14:52:33

| # | 任务 | 手别 | 策略 | 状态 | start | grasp | lift | release | final | legacy |
|--:|---|---|---|---|--:|--:|--:|--:|--:|--:|
| 01 | [pushcube](task_01_pushcube/README.md) | right | `cube_two_finger` | success | 1 | 1 | 1 | 1 | 1 | 39 |
| 02 | [pickcube](task_02_pickcube/README.md) | right | `cube_two_finger` | success | 1 | 1 | 1 | 0 | 1 | 16 |
| 03 | [pickplacecube](task_03_pickplacecube/README.md) | right | `cube_two_finger` | success | 1 | 2 | 2 | 1 | 1 | 8 |
| 04 | [uprearcup](task_04_uprearcup/README.md) | right | `generic_contact` | success | 1 | 1 | 1 | 0 | 1 | 2 |
| 05 | [balltrashcan](task_05_balltrashcan/README.md) | right | `ball_three_finger` | success | 1 | 1 | 1 | 1 | 1 | 1 |
| 06 | [ballmug](task_06_ballmug/README.md) | right | `ball_three_finger` | failed | 1 | 1 | 1 | 1 | 0 | 2 |
| 07 | [ballbimanual](task_07_ballbimanual/README.md) | both | `ball_three_finger` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 08 | [potbimanual](task_08_potbimanual/README.md) | both | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 09 | [pottomato](task_09_pottomato/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 10 | [pottray](task_10_pottray/README.md) | both | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 11 | [stackboxes](task_11_stackboxes/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 12 | [panhearth](task_12_panhearth/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 13 | [tidyuptable](task_13_tidyuptable/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 14 | [pottomatoout](task_14_pottomatoout/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 15 | [plateoven](task_15_plateoven/README.md) | both | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 16 | [pottomatoplate](task_16_pottomatoplate/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 17 | [penbrushpot](task_17_penbrushpot/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 18 | [drawerbook](task_18_drawerbook/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 19 | [twistbottlecaps](task_19_twistbottlecaps/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 20 | [stacktoyblocks](task_20_stacktoyblocks/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 21 | [rotatefaucet](task_21_rotatefaucet/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 22 | [rotatehearth](task_22_rotatehearth/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 23 | [openmicrowave](task_23_openmicrowave/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 24 | [closemicrowave](task_24_closemicrowave/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 25 | [opendrawer](task_25_opendrawer/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 26 | [closedrawer](task_26_closedrawer/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 27 | [liftmug](task_27_liftmug/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 28 | [openlaptop](task_28_openlaptop/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 29 | [pourwater](task_29_pourwater/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
| 30 | [breadtoaster](task_30_breadtoaster/README.md) | right | `generic_contact` | pending | 0 | 0 | 0 | 0 | 0 | 0 |
