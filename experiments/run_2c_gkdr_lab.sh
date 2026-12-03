#!/bin/sh
# 2C：gKDR-GMM 估计研究（numpy 移植验证 + 四个 lab + 报告表格与图）。
#
# 依赖：data/gkdr_work/（shipped B/gm 与仿真结果，Octave 侧生成）。
# 输出：
#   gkdr-validate / lab_a/b/c/det → /tmp/*.json|npz（scratch，原脚本行为）
#   gkdr-report → stdout（markdown 表格）
#   gkdr-figs   → results/bakeoff/figs/*.png（canonical）
#
# 用法:  sh experiments/run_2c_gkdr_lab.sh
set -euo pipefail

motif-toolbox gkdr-validate
motif-toolbox gkdr-lab-a
motif-toolbox gkdr-lab-b
motif-toolbox gkdr-lab-c
motif-toolbox gkdr-lab-det
motif-toolbox gkdr-report
motif-toolbox gkdr-figs fam
motif-toolbox gkdr-figs rows
motif-toolbox gkdr-figs modes
