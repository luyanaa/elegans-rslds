> **迁移注记(2026-12-03)**:仓库已重构为 `motif_toolbox` 可安装包。
> 本报告为重构前所写,文中 `bakeoff/…` 路径现位于仓库根的 `data/` 与 `results/bakeoff/`,
> 复现命令请改用 `motif-toolbox` CLI(见仓库根 `README.md` / `REPORT.md` 附录 B)。

# rSLDS vs gKDR-GMM: free-running simulation of C. elegans data

Experiment: `/Users/yanlu/Documents/elegans/bakeoff`
Data: `cleandata_smoothened2/1_ratio.csv` (sample #1, 6000 frames × 146 cells).
Both models are fitted on the same 50 autocorrelation-selected target cells
(autocorr > 0.3 at lag 20, restricted to connectome-named cells) and
free-run on the same lattice (time_step = 5 → 1200 real lattice frames).

## Protocol

- **gKDR-GMM baseline** (MATLAB/Octave repo, default config): link=indirect,
  embed_width=30, embed_step=10, time_step=5, nahead=5, K∈{3,4,5}, kGMM=2,
  max_training_rows=200, salt input for sensory targets; recursive per-cell
  one-step-ahead prediction via conditional-GMM sampling. Free-run: 3000 raw
  frames = 601 lattice frames, 1 rollout, rng seed 1.
- **rSLDS** (`bakeoff.py` `make_rslsd_lite` generalized to the cell space;
  `rslsd_freerun.py`): K∈{4,6} switching linear dynamics — kmeans state
  init (standardized data), per-state least-squares dynamics with spectral
  radius ≤ 0.95, per-state Gaussian noise (residual covariance), sticky
  transitions (+20 diagonal), variance-calibrated on the real lattice.
  Free-run: 601 lattice frames from the last 30 real frames, 1 rollout,
  rng seed 0.
- **Comparison** (`compare_tderica.py`, TDE-RICA Python package): both
  simulations time-delay embedded at dimEmbed=60 and projected through the
  paper's motif matrix (`coeffEmbed2`, subsampled at timeScale=5) restricted
  to the 50 target cells, which all map by name into the shared 177-cell
  set → 14-D component trajectories (real 1141 frames, sim 542 frames).
  Scored with the `tderica` similarity suite (time alignment, distribution,
  dynamics D3) + the bakeoff's standalone metric mirrors.

## Results (real vs simulated, component space)

| metric (↓ better unless noted) | gKDR K=3 | gKDR K=4 | gKDR K=5 | rSLDS K=4 | rSLDS K=6 |
|---|---|---|---|---|---|
| sliced Wasserstein ↓           | 0.037 | 0.061 | 0.052 | **0.025** | 0.031 |
| mean per-comp KL ↓             | 4.77  | 8.76  | 6.99  | **2.36**  | 4.67 |
| kernel transition ↓            | 0.118 | 0.258 | 0.231 | 0.100 | **0.091** |
| DTW (radius-banded) ↓          | 0.21  | 0.26  | 0.25  | 0.25  | **0.21** |
| Frechet ↓                      | 0.72  | 0.69  | 0.76  | 0.70  | **0.64** |
| local Jacobian dist ↓          | **4.84** | 4.85 | 4.79 | 5.78 | 5.78 |
| corr-matrix MSE ↓              | 0.107 | 0.080 | 0.087 | 0.102 | **0.076** |
| std ratio (≈1)                 | 0.59  | 0.55  | 0.63  | **0.96** | 0.61 |
| tail decay (≈1)                | 0.64  | 0.97  | 1.17  | 1.56  | **0.95** |
| range overlap ↑                | 0.531 | 0.465 | 0.504 | **0.669** | 0.520 |

Figures: `fig_tderica_real_vs_gkdr_K3.png`, `fig_tderica_real_vs_rslsd_K6.png`,
`fig_tderica_real_vs_rslsd_K4.png` (scatter matrices, real blue / sim red).
Machine-readable: `compare_tderica_sample1_K*.json` (+ `_comps.npz`),
`rslsd_freerun_sample1_K*.npz`, gKDR outputs under
`gKDR-GMM/simulation_results/indirect_k30_tau10_K*_kGMM2/`.

## Findings

1. **rSLDS wins on almost every axis.** Best rSLDS (K=6) beats the best
   gKDR (K=3) on Wasserstein (0.031 vs 0.037), kernel transition operator
   (0.091 vs 0.118), Frechet (0.64 vs 0.72), corr-matrix MSE (0.076 vs
   0.107) and tail stability (0.95 vs 0.64); rSLDS K=4 beats every gKDR
   model on marginals (KL 2.36, W1 0.025, std 0.96, overlap 0.669).
2. **gKDR's free-run degrades with K** (KL 4.8 → 8.8, kernel 0.12 → 0.26
   from K=3 to K=4/5): the higher-rank conditional-GMM models overfit the
   per-cell prediction and drift off-manifold when closed-loop.
3. **gKDR retains two advantages:** local Jacobian distance (4.8 vs 5.8 —
   per-cell conditional structure preserves local linearization) and range
   overlap at K=3 (0.531 vs 0.520, marginal).
4. **Variance:** both models under-disperse in component space (std 0.55–
   0.63); rSLDS K=4 hits 0.96 in the cell→component projection while K=6
   tails slightly. rSLDS K=6 tail 0.95 = stable; gKDR K=3 tail 0.64 = the
   rollout shrinks over 3000 raw frames.
5. **Non-discriminative:** transfer entropy (KSG, 14-D, n≈540) saturates
   at ~2.0–2.2 nats both directions for all models — drop it or use
   per-component 1-D estimators for future runs. Cosine diagonal stats are
   undefined for unequal lengths (real 1141 vs sim 542).

## Multi-sample evaluation (all 24 samples)

Same protocol per sample (gKDR: link=indirect, K∈{3,4,5}, kGMM=2, 3000 raw
frames free-run = 601 lattice frames; rSLDS: K∈{4,6}, 601 lattice frames),
scored in the TDE-RICA component space. All 50–110 target cells of every
sample map by name into the 177-cell motif set (0 missing). Aggregate mean
over 24 samples (`compare_tderica_aggregate.json`):

| metric (↓ better unless noted) | gKDR K=3 | gKDR K=4 | gKDR K=5 | rSLDS K=4 | rSLDS K=6 |
|---|---|---|---|---|---|
| sliced Wasserstein ↓           | 0.075 | 0.060 | 0.078 | **0.040** | 0.051 |
| mean per-comp KL ↓             | 8.13  | 7.86  | 8.58  | 3.55  | **2.80** |
| kernel transition ↓            | 0.304 | 0.255 | 0.318 | **0.154** | 0.202 |
| DTW ↓                          | 0.28  | **0.26** | 0.29 | 0.24  | 0.29  |
| Frechet ↓                      | 0.87  | **0.72** | 0.81 | 0.73  | 0.82  |
| local Jacobian dist ↓          | 7.12  | **6.74** | 6.86 | 8.38  | 9.11  |
| corr-matrix MSE ↓              | 0.167 | 0.147 | 0.174 | **0.095** | 0.106 |
| std ratio (≈1)                 | 0.68  | 0.60  | 0.67  | **0.84** | 1.18  |
| tail decay (≈1)                | 1.16  | **1.01** | 0.92 | 1.04  | 1.05  |
| range overlap ↑                | 0.452 | 0.484 | 0.454 | **0.621** | 0.596 |

Per-sample win counts (rSLDS vs the best gKDR model on that sample, of 24):
rSLDS K=4 wins Wasserstein 19, KL 19, kernel transition 21, corr MSE 15,
range overlap 17; rSLDS K=6 wins KL 22, kernel transition 18, corr MSE 15,
range overlap 18. gKDR retains the local-Jacobian advantage on every sample.

Figure: `fig_aggregate_24samples.png` (mean ± SD across samples).
Per-sample: `compare_tderica_sample<N>.json`, `rslsd_freerun_sample<N>_K{4,6}.npz`.

**Multi-sample findings**
1. The sample-1 verdict generalizes: rSLDS beats gKDR-GMM on marginals
   (KL 2.8–3.6 vs 7.9–8.6; W1 0.040–0.051 vs 0.060–0.078), the transition
   operator (0.15–0.20 vs 0.26–0.32), correlation structure (0.095–0.106
   vs 0.147–0.174) and range coverage (0.60–0.62 vs 0.45–0.48).
2. gKDR's two edges persist: local Jacobian distance (6.7–7.1 vs 8.4–9.1,
   every sample) and alignment diagnostics (DTW/Frechet at K=4).
3. Variance: gKDR consistently under-disperses (std 0.60–0.68); rSLDS K=4
   is closest to 1 (0.84), K=6 slightly over (1.18). Tail stability is
   comparable across models (0.92–1.16).
4. Error bars (SD over 24 samples) overlap between families for
   Wasserstein and std ratio; KL, kernel transition and range overlap are
   the most decisive separations.

## Visualizations (`plot_freerun_results.py`)

Two aspects, regenerated from the stored artifacts (no refitting):

```bash
bakeoff/.venv/bin/python bakeoff/plot_freerun_results.py --samples 1-24 --detail 1
```

**Raw free-run (cell space, lattice frames)**
- `fig_raw_trajectories_sample1.png` — top-12-variance cells: real lattice vs
  gKDR K=3 vs rSLDS K=6 free-run traces (dashed line = free-run start,
  preceding 30 frames = context).
- `fig_raw_statespace_sample1.png` — PCA of the standardized raw space (fit
  on real) with all 5 free-runs (o = start, X = end) and per-cell z-score
  heatmaps (real / gKDR K=3 / rSLDS K=6).
- `fig_raw_aggregate_24samples.png` — 24-sample diagnostics: per-cell
  std ratio (log violin), mean per-cell ACF ± SD, corr-matrix MSE, range
  overlap.

**TDE-RICA (14-D component space)**
- `fig_tderica_trajectories_sample1.png` — the 14 component trajectories
  over time (real vs gKDR K=3 vs rSLDS K=6) + per-component std ratio bars.
- `fig_tderica_metrics_24samples.png` — all 10 metrics, mean ± SD over 24
  samples for the 5 model configs.
- `fig_tderica_persample_heatmap.png` — per-sample metric values (24 × 5
  configs), min-max normalized per metric (blue = best).
- `fig_tderica_real_vs_*.png` (from `plot_compare_tderica.py`) remain the
  per-component joint-distribution (scatter-matrix) view for sample 1.

## Raw cell-space findings (the same free-runs, scored in the 50-cell space)

| raw diagnostic | gKDR K=3 | gKDR K=4 | gKDR K=5 | rSLDS K=4 | rSLDS K=6 |
|---|---|---|---|---|---|
| per-cell std ratio, median (median over 24 samples) | 0.64 | 0.68 | 0.59 | 1.07 | 1.16 |
| samples with >25% cells at >3× real std | 0* | 0 | 0 | 1 (#22) | 5 (#3,7,14,22,23) |
| range overlap ↑ (mean) | 0.554 | 0.548 | 0.512 | **0.745** | 0.645 |
| corr-matrix MSE ↓ (mean) | 0.072 | 0.062 | 0.068 | **0.037** | 0.042 |
| per-cell ACF @1 / @5 (real: 0.62 / 0.55) | 0.49 / 0.42 | 0.54 / 0.47 | **0.55 / 0.48** | 0.46 / 0.26 | 0.45 / 0.28 |

\* gKDR K=3 diverges partially on sample #17 (25% of cells >3×, max 488×);
K=4/K=5 stay stable there. rSLDS K=6 blow-ups are not single-cell outliers:
on sample #3 98% of cells exceed 3× (mean 5.9×).

1. **The raw view confirms rSLDS's marginal/coverage advantage** (overlap
   0.65–0.75 vs 0.51–0.55; raw corr-matrix MSE 0.037–0.042 vs 0.062–0.072)
   but surfaces two failure modes invisible in the component space: rSLDS
   K=6 intermittently blows up on 5/24 samples, and gKDR K=3 on sample #17.
2. **Temporal persistence flips the verdict.** Real lattice cells have
   ACF@1 0.62 / @5 0.55; gKDR K=5 keeps 0.55 / 0.48, while both rSLDS
   variants decay to ≈0.26–0.28 at lag 5 — their free-runs are too
   noise-driven per cell even though kernel transition (component space)
   favours them. Raw ACF is the stricter diagnostic for single-cell slow
   dynamics.
3. **Sample-1 visuals:** gKDR's free-run stays inside the PCA cloud but
   under-amplifies (z-scored heatmap washes out); rSLDS K=4/K=6 make
   longer straight excursions (PC1 up to ≈+7, sparse-cloud tails) with
   state-switch jumps and faster flicker.

## Reproducing

```bash
# gKDR-GMM batch (Octave), outputs redirected to a local work dir
# (the Google Drive client evicts freshly written files, so nothing is
#  written under the Drive-synced gKDR-GMM repo folder)
cd bakeoff/gkdr_work   # run_all.m lives here
octave --quiet --eval "addpath('<gKDR-GMM>/codes'); addpath('<gKDR-GMM>/utilities'); \
  run_all(1:24, pwd);"
# run_all.m: prepare + fit (K=3:5, kGMM=2) + freerun (3000 raw frames) per
# sample; deletes the ~163 MB modeldata MATs after each freerun.

# rSLDS + TDE-RICA comparison + aggregate (Python venv in bakeoff/)
.venv/bin/python evaluate_samples.py --samples 1-24
```

Notes: two Octave portability bugs in `gKDR_GMM_makemodel.m` were fixed
(`find()` row/column shape in `select_source_cells`); the tderica lib's
recursive `frechet_distance` overflows at these lengths (iterative
equivalent used in `compare_tderica.py`), and its DTW radius must span the
real/sim length gap.
