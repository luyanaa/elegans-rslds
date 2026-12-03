#!/bin/sh
# 2A：occurrence 空间五模型 bake-off（REPORT.md §3）。
#
# 前置：data/bakeoff_data.npz（由 export-bundle 从 Drive .mat 一次性生成）：
#   motif-toolbox export-bundle          # --mat/--out 可覆盖
# canonical 结果：results/bakeoff/bakeoff_results.json
#
# 快速冒烟（不装 torch）：
#   motif-toolbox bakeoff --mode smoke --skip-torch --out /tmp/bakeoff_smoke.json
#
# 用法:  sh experiments/run_2a_bakeoff.sh [full|smoke]
set -euo pipefail
MODE="${1:-full}"

case "$MODE" in
  full) motif-toolbox bakeoff --mode full ;;
  smoke) motif-toolbox bakeoff --mode smoke --skip-torch --out /tmp/bakeoff_smoke.json ;;
  *) echo "usage: $0 [full|smoke]" >&2; exit 2 ;;
esac
