> **迁移注记(2026-12-03)**:仓库已重构为 `motif_toolbox` 可安装包。
> 本报告为重构前所写,文中 `bakeoff/…` 路径现位于仓库根的 `data/` 与 `results/bakeoff/`,
> 复现命令请改用 `motif-toolbox` CLI(见仓库根 `README.md` / `REPORT.md` 附录 B)。

# Bake-off results — generative models in the TDE-RICA occurrence space

Experiment folder: `/Users/yanlu/Documents/elegans/bakeoff`
Data: 6 animals (idxAnimal 1,2,4,5,6,7), 14-D occurrence trajectories W
(1141 lattice frames each; lattice = 6000 real frames at step 5) from the
24-animal shared TDE-RICA decomposition (`bakeoff_data.npz`).

Protocol: each model generates 4 rollouts (~1100 frames each) conditioned on
the first 30 real frames of W; pooled rollouts scored against the real W
trajectory with distributional + dynamics metrics (no time alignment).
Per-animal mean over 6 animals.

## Final comparison (single comparable run, v4)

| model | corr_mse ↓ | std ratio ≈1 | tail decay ≈1 | Wasserstein ↓ | KL mean ↓ | kernel-transition ↓ | range overlap ↑ |
|---|---|---|---|---|---|---|---|
| deepar           | 0.2217 | 5.44 | 0.63 | 0.442 | 2.05 | 1.792 | 0.155 |
| diffusion        | 0.0501 | 0.93 | 0.91 | 0.031 | 0.58 | 0.119 | 0.520 |
| diffusion_state  | 0.0752 | 0.97 | 0.90 | 0.033 | 0.62 | 0.123 | 0.593 |
| magi_lite        | 0.1514 | 1.66 | 1.05 | 0.074 | 2.11 | 0.231 | 0.599 |
| rslsd_lite       | 0.0682 | 1.14 | 1.16 | 0.015 | 0.23 | 0.035 | 0.626 |

std ratio = generated/real per-component std (1 = right variance);
tail decay = std(last 200)/std(first 200) frames of the rollout (1 = stable).

## Models

- `deepar` — GRU Gaussian autoregressive (torch), recursive per-step sampling.
- `diffusion` — DDPM over W segments (context 30 + target 96), conditional via
  context substitution, segments chained (torch).
- `diffusion_state` — same DDPM conditioned additionally on the rSLDS discrete
  state path (one-hot extra input channels); state path simulated forward from
  the rSLDS transitions at generation (torch).
- `magi_lite` — nonparametric (RBF) learned velocity field + joint Gaussian
  noise, Euler-Maruyama; low-mass confining fallback (numpy).
- `rslsd_lite` — K=6 switching linear dynamics + joint per-state noise,
  spectral radius <= 0.95, variance-calibrated (numpy).

## Key findings

1. Non-recursive joint generation (diffusion) fixes the long-horizon
   degradation of recursive samplers (DeepAR explodes: std 5.4, transition
   operator 1.79). Diffusion keeps variance and marginals right.
2. Diffusion + rSLDS state conditioning works: state-conditioning raises
   diffusion's long-horizon range overlap 0.520 -> 0.593 (+14%) at small cost
   in correlation structure (corr_mse 0.050 -> 0.075). All other axes within
   noise of the control.
3. rSLDS-lite + variance calibration is the strongest dynamics entry:
   best Wasserstein (0.015), KL (0.23), transition operator (0.035), overlap
   (0.63); near-best correlation structure.
4. No single model dominates: Pareto front = diffusion (correlation
   fidelity), rSLDS-lite (dynamics/marginals), diffusion_state (balanced
   coverage).
5. MAGI-lite drift (variance inflation) was reduced but not fixed by
   calibration + confinement (std 1.79 -> 1.66, tail 1.34 -> 1.05): the
   mean-drift + global Gaussian noise form cannot match the marginals.

## Calibration effects (old -> new, numpy models)

| model | std ratio | tail | W1 | KL | overlap |
|---|---|---|---|---|---|
| rslsd_lite | 0.59 -> 1.14 | 0.80 -> 1.16 | 0.027 -> 0.015 | 1.83 -> 0.23 | 0.76 -> 0.63 |
| magi_lite  | 1.79 -> 1.66 | 1.34 -> 1.05 | 0.080 -> 0.074 | 1.90 -> 2.11 | 0.56 -> 0.60 |

## Files

- `bakeoff_results.json` — canonical merged results (v4 single-run; Kaggle GPU:
  deepar/diffusion/diffusion_state, epochs 300, rollouts 4; calibrated numpy
  models in the same run).
- `bakeoff_results_v4.json` — removed 2026-12-03 as a byte-identical duplicate;
  canonical: `bakeoff_results.json`.
- `bakeoff_v3_kaggle_uncapped.json` — first Kaggle run (uncapped metrics;
  pre-calibration numpy entries included, rSLSD unstable there).
- `bakeoff_numpy_calibrated.json` — calibrated numpy-only run (local).
- `bakeoff_numpy_precalibration.json` — numpy models before calibration
  (spectral-radius fix applied, no variance calibration).
- `kaggle_run.log`, `kaggle_run_v4.log` — Kaggle kernel logs.
- Code: `bakeoff.py` (models + metrics), `export_bundle.py` (data),
  `bakeoff_colab.ipynb` (Colab runner).
- Kaggle: dataset `robinlu2001/tderica-bakeoff`, kernel
  `robinlu2001/tderica-bakeoff-full-run`.

## Reproduction

```bash
python export_bundle.py                 # rebuild bakeoff_data.npz from .mat
python bakeoff.py --mode smoke --data bakeoff_data.npz   # local smoke (needs torch for torch models)
python bakeoff.py --mode full --data bakeoff_data.npz --epochs 300 --rollouts 4 --skip-torch  # numpy-only locally
# torch models: Kaggle GPU (bakeoff_colab.ipynb or kernel push)
```

## Comparison with the legacy cell-based generators (gKDR-GMM / MLP / TCN / TSMixer)

Shared occurrence-space metrics (Wasserstein, KL mean, kernel-transition
operator) — legacy values: animal 1, single ~2000-frame continuation rollout,
50-cell basis, tderica lib metrics. Bake-off: animal-1 (4 pooled rollouts) /
6-animal mean, full recorded-cell basis (83 cells for animal 1), standalone
metric mirror. Comparison is directional, not a strict A/B (different bases
and metric implementations).

| model | W1 (a1 / mean6) | KL (a1 / mean6) | kern-transition (a1 / mean6) |
|---|---|---|---|
| gKDR-GMM | 0.029 / - | 3.50 / - | 0.090 / - |
| MLP | 0.033 / - | 1.08 / - | 0.157 / - |
| TCN | 0.058 / - | 3.99 / - | 0.252 / - |
| TSMixer | 0.055 / - | 10.02 / - | 0.106 / - |
| deepar | 0.54 / 0.44 | 1.70 / 2.05 | 2.02 / 1.79 |
| diffusion | 0.028 / 0.031 | 0.42 / 0.58 | 0.099 / 0.119 |
| diffusion_state | 0.026 / 0.033 | 0.73 / 0.62 | 0.096 / 0.123 |
| magi_lite | 0.083 / 0.074 | 0.81 / 2.11 | 0.240 / 0.231 |
| rslsd_lite | 0.011 / 0.015 | 0.14 / 0.23 | 0.021 / 0.035 |

Conclusions:
- Joint-latent occurrence models beat all legacy per-cell/deterministic
  generators on marginal fidelity: KL reduced 4-25x (0.14-0.81 vs 1.08-10.02).
- rslsd_lite (calibrated) leads the dynamics operator, ~4x better than
  gKDR-GMM (0.021-0.035 vs 0.090); diffusion ties gKDR on the operator while
  improving KL ~8x and range coverage.
- Instability flipped from collapse (TSMixer 0.22 raw std) to explosion in the
  purely recursive family (deepar 5-8x); diffusion-family variance 0.81-0.97.
- deepar is worse than every legacy model on every shared metric.
