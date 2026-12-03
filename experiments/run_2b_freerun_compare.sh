#!/bin/sh
# 2B：RSLSD-lite 自由运行 + TDE-RICA 指标对比（REPORT.md §4）。
#
# 依赖：
#   * gKDR-GMM Octave 批产物 data/gkdr_work/simulation_results/...（Octave 侧
#     run_all.m 生成，README 有说明）；
#   * TDE-RICA python 库（ELEGANS_TDERICA，默认指向 Drive checkout）；
#   * Drive .mat 与 cleandata_smoothened2（ELEGANS_MAT / ELEGANS_CLEAN_DIR）。
# canonical 结果：results/bakeoff/{rslsd_freerun_sample*_K{4,6}.npz,
# compare_tderica_sample*.json, compare_tderica_aggregate.json, figs/}
#
# 单样本冒烟（canonical 外输出）：
#   motif-toolbox freerun --out /tmp/rslsd_smoke.npz
#
# 用法:  sh experiments/run_2b_freerun_compare.sh
set -euo pipefail

motif-toolbox evaluate                      # 24 样本 freerun + compare + 聚合
motif-toolbox plot-freerun                  # 原始轨迹与指标表 → results/bakeoff/
