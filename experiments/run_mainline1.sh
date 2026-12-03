#!/bin/sh
# 主线 1：motif 空间线性性研究（E0 + follow-ups + drift-robustness + plateau）
#
# 输入：TDE-RICA motif .mat（约 157 MB，Google Drive）
#   默认位置见 motif_toolbox/paths.py，可用环境变量覆盖：
#     ELEGANS_MAT=/path/to/test20220308_tderica_expansion_..._mat
#   其余 ELEGANS_* 变量见 paths.py 模块文档。
# 输出：results/mainline1/（canonical，重跑即覆盖复现）
#
# 用法:  sh experiments/run_mainline1.sh
set -euo pipefail

motif-toolbox e0
motif-toolbox followups
motif-toolbox driftrobust
motif-toolbox plateau
