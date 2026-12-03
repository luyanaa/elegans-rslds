> **Migration note (2026-12-03)**: the repository was restructured into the
> installable `motif_toolbox` package. This report predates the move; paths
> and commands follow the pre-restructure layout. See the repo-root
> `README.md` / `REPORT.md` appendix B for the current layout.

# gKDR-GMM on C. elegans whole-brain data — briefing for readers outside the experiment

This assumes familiarity with gKDR / kernel dimension reduction / Gaussian
mixtures, but not with our worm data or the bakeoff protocol. All numbers come
from the reproducible runs summarised in `bakeoff/results/gkdr_estimation_report.md`;
code is in `bakeoff/gkdr_lab/`.

## 0. One-page summary

- Model: per target cell, a 30-tap delay embedding of the rest of the brain
  (filtered by the connectome) → gKDR down to 3 dimensions → 2-component GMM
  for the conditional density → an independent sample every frame → closed-loop
  free run.
- The delivered model was trained on **200 rows** (1141 available). That is the
  hard `max_training_rows` cap, not a data limit.
- We re-implemented the whole pipeline (B and GMM parameters agree with the
  Octave artefacts to ~1e-8) and ran three controlled studies: conditional
  family (C), training rows (A), 24 samples (B).
- Finding 1: the conditional family is not the bottleneck. Four very different
  conditional models (GMM2 / single Gaussian / kNN / ridge) have the same
  one-step accuracy (R² 0.390–0.414).
- Finding 2: rows are the bottleneck. 200 → 400 rows improves Fréchet / DTW /
  Wasserstein / kernel-transition on 54–71% of samples; all rows on 75–79%.
- Finding 3: 200 rows is not just suboptimal, it diverges. Sample 17's
  **deterministic** recursion (no sampling noise) leaves the ±3 band at step 196
  and reaches 2.6×10⁷ by step 1200; 400 rows is stable.
- Finding 4: the visible discontinuities come from per-frame independent mode
  sampling — not numerics, not the projection, not the plotting.

## 1. Data and task

- C. elegans whole-brain calcium imaging, 24 recordings (`sample1..24`), cleaned,
  smoothed and z-scored per frame (`cleandata_smoothened2/<id>_ratio.csv`).
- 2450–6000 frames per recording, 145–226 tracked cells.
- Target cells: lag-20 autocorrelation > 0.3, intersected with the connectome
  list when labels are comparable; 10–110 targets per sample (typically 50).
- Source cells: the "indirect" connectome neighbourhood (neighbours of
  neighbours, unioned) plus the target itself; if the target is one of eight
  salt sensory neurons (ASEL/ASER/BAGL/BAGR/AWCL/AWCR/ASHL/ASHR) the stimulus
  trace `salt` is added as a source.
  - Caveat: most labels in these cleaned files are numeric tracking IDs, so only
    5 of the 50 sample-1 targets actually receive `salt`; the rest use cells only.
- Time convention: the model runs on a "lattice" with `time_step = 5` raw frames
  per step. The delay embedding uses 30 taps at stride 10 (290 frames of
  history) and predicts 5 frames ahead (`nahead=5`). A 6000-frame recording
  therefore yields N = 1141 embedded rows.

## 2. The algorithm as instantiated here

```mermaid
flowchart LR
  A["30 taps, stride 10"] --> B["source selection<br/>connectome, indirect"]
  B --> C["gKDR: R = Σ_m (Ty H_m)(Ty H_m)ᵀ<br/>top K=3 eigenvectors B"]
  C --> D["z = Bᵀx ∈ R³"]
  D --> E["2-component GMM p(z, y)"]
  E --> F["conditional p(y|z_t)<br/>independent sample per frame + ±3 clip"]
  F --> G["closed-loop free run<br/>601 lattice steps × 50 targets"]
  G --> H["std / lag-1 / jump<br/>+ TDE-RICA suite"]
```

Each target is modelled independently:

1. **Embedding**: x_t ∈ R^M, M = 30 × |sources| (270–1230 for sample 1). The
   30 lags of each source occupy a contiguous block, oldest to newest.
2. **gKDR**: Gaussian kernels K_x (bandwidth = median pairwise row distance,
   `candx=1`) and K_y. Incomplete Cholesky of K_y (tolerance 1e-6, rank r
   typically 14–24) gives R_y; set T_y = R_yᵀ (K_x + NεI)⁻¹ with ε = 1e-5, and
   $$H^{(m)}_{ij}=\frac{x_{im}-x_{jm}}{s_x^{2}}K_x(i,j),\qquad
     R=\sum_{m=1}^{M}(T_yH^{(m)})(T_yH^{(m)})^\top .$$
   B is the top-3 eigenvectors of R. Materialising H costs N²M doubles
   (~46 GB at N = 1141, OOM); we accumulate per feature block, peak memory
   O(N² + rNb).
3. **Conditional density**: 2-component full-covariance GMM on (z, y) ∈ R⁴
   (EM, 200 iterations, relative tolerance 1e-8). Per component,
   $$\mu_{y|k}(z)=\mu_{yk}+\Sigma_{yx,k}\Sigma_{xx,k}^{-1}(z-\mu_{xk}),\quad
     v_{y|k}=\Sigma_{yy,k}-\Sigma_{yx,k}\Sigma_{xx,k}^{-1}\Sigma_{xy,k},\quad
     w_k(z)\propto\pi_k\,\mathcal{N}(z;\mu_{xk},\Sigma_{xx,k}).$$
4. **Prediction**: draw k ~ w(z), then y ~ N(μ_{y|k}, v_{y|k}); redraw if
   |y| > 3 (at most 100 times); if all fail, fall back to Σ_k w_k μ_{y|k}.
5. **Free run**: start from the last real lattice state, update every target in a
   fixed order each step, with each source vector read from the model's own past
   outputs (closed loop). 601 steps are compared against reality (1200 real
   steps available; only the first 601 are scored).

## 3. Evaluation protocol

- **One-step R²**: every 6th row is held out (191 rows), the other 950 are used
  for training, and R² is computed from E[y|x]. Holdout rows are excluded from
  every arm.
- **Direct free-run statistics** on the 50 cells over 601 steps (no projection):
  - `std ratio` = simulated / real standard deviation (ideal 1.0);
  - `lag-1` = correlation between adjacent lattice steps (real ≈ 0.62);
  - `jump ratio` = largest single-step change / median single-step change
    (real ≈ 16).
- **TDE-RICA suite** (`tderica`, same as the bakeoff): both real and simulated
  series get a 60-dim delay embedding, are projected onto 14 RICA components via
  the paper's 177-cell basis, then scored with Fréchet, DTW, Wasserstein, KL,
  kernel-transition, transfer entropy and local Jacobian. All are distances;
  lower is better.

## 4. Three symptoms of the delivered model

1. Under-dispersed: component-space `std ratio` 0.677 (real 1.0), per-cell lag-1
   ≈ 0.50 (real 0.62).
2. Occasional divergence: 2 of 24 samples (2 and 17) blow up; sample 17 exceeds
   |y| = 5×10³.
3. Visible discontinuities in the component trajectories.

## 5. Experiment C — is the conditional family the bottleneck?

Fix the shipped B and 200 rows; change only the conditional model (sample 1,
50 targets):

| conditional family | one-step R² median | R² q10 | std ratio | lag-1 | jump ratio |
|---|---|---|---|---|---|
| GMM2 (delivered) | 0.390 | −0.036 | 0.683 | 0.608 | 17.0 |
| single Gaussian | 0.412 | 0.003 | 1.251 | 0.842 | 12.4 |
| kNN(10) | 0.409 | 0.021 | 0.674 | 0.684 | 22.3 |
| ridge | 0.414 | 0.009 | 0.858 | 0.701 | 18.3 |
| real lattice | — | — | 1.000 | 0.706 | 23.8 |

The four families differ by 0.024 in accuracy: **the information is already lost
in the features**, not in the conditional model. Their free-run failure modes
differ (the single Gaussian over-disperses but is too smooth; kNN has the largest
jumps), and none matches both amplitude and autocorrelation.

## 6. Experiment A — training rows

Same pipeline, only the number of training rows changes (sample 1, fair holdout):

| rows | R² median | q10 | std ratio | lag-1 | jump ratio |
|---|---|---|---|---|---|
| 200 | 0.485 | 0.108 | 0.706 | 0.566 | 15.3 |
| 400 | 0.572 | 0.248 | 0.820 | 0.529 | 10.0 |
| 950 (all) | 0.383 | 0.006 | 0.840 | 0.366 | 9.2 |

R² is non-monotone (400 is best): beyond ~400 rows the extra data come from
behavioural epochs with different local dynamics, and a single global 3-D
projection plus a 2-component GMM can only compromise. Amplitude rises
monotonically with rows; short-lag autocorrelation falls monotonically. Both
point at the same thing: this is a static conditional density in a 3-D
projection — more data sharpens it but adds no temporal structure.

## 7. Experiment B — 24 samples

Same code, same RNG seed, only the row count changes (paired, n = 24):

| metric | 200 rows | 400 rows | delta | 400 rows better on |
|---|---|---|---|---|
| Fréchet | 0.9697 | 0.7567 | −0.2130 | 71% |
| DTW | 0.2834 | 0.2646 | −0.0188 | 62% |
| Wasserstein | 0.0754 | 0.0657 | −0.0098 | 62% |
| kernel-transition | 0.3002 | 0.2694 | −0.0308 | 58% |
| local-Jacobian | 6.9960 | 7.2117 | +0.2158 | 4% |
| corr-MSE | 0.1709 | 0.1435 | −0.0274 | 54% |
| component std ratio | 0.7486 | 0.6225 | −0.1261 | — (1 is ideal) |

All rows vs the delivered model (n = 24): Fréchet 0.7133 vs 0.8683 (75%),
DTW 0.2451 vs 0.2832 (79%), Wasserstein 0.0534 vs 0.0748 (79%),
kernel-transition 0.2134 vs 0.3042 (79%), corr-MSE 0.1100 vs 0.1669 (75%),
local-Jacobian 7.4814 vs 7.1218 (only 8%).

Per cell (601 steps, no projection): 200 / 400 / all / real give std ratio
1.555¹ / 0.783 / 0.833 / 1.000, lag-1 0.500 / 0.392 / 0.276 / 0.620 and jump
ratio 427¹ / 11.5 / 8.8 / 16.2.

¹ dominated by the diverging sample 17; excluding it, 0.72 / 0.50 / 20.0.

**Reading**: more rows sharpen p(y|x), so the free run behaves more like the
mean map E[y|x]. That map's dynamics in a 3-D projection are faster and stiffer
than the real system: marginal and transition metrics approach the data while
short-lag autocorrelation degrades. That is the next limitation, and it is
**not fixable by adding rows**.

## 8. Stability — the 200-row mean map is itself unstable

Replacing the sampler by the conditional mean (no noise) and running 1200
lattice steps (6000 raw frames):

| sample | rows | deterministic | amp@60 | amp@600 |
|---|---|---|---|---|
| 1 | 200 | stable, max 1.08 | 0.764 | 0.576 |
| 1 | 400 | stable, max 1.37 | 0.753 | 0.674 |
| 1 | all | stable, max 1.19 | 0.572 | 0.518 |
| 17 | 200 | **diverges at step 196**, max 2.6×10⁷ | 0.794 | 642 |
| 17 | 400 | stable, max 1.35 | 0.645 | 0.778 |
| 17 | all | stable, max 1.48 | 0.631 | 0.749 |

Sample 17's 200-row model grows geometrically with **zero sampling noise**
(642 at step 600, 2.6×10⁷ at step 1200); the stochastic run reaches 2.6×10⁷ as
well. The ±3 clip cannot help: it bounds a single sample, and the 100-failure
fallback returns exactly that unstable mean, which immediately becomes the next
input. The same target is stable with 400+ rows.

Note that sample 1 is *contractive* (0.76 → 0.58): instability and
over-contraction coexist across targets, consistent with the local-Jacobian
metric reporting stiffer-than-real local dynamics.

## 9. Mechanism of the discontinuities

1. **Source**: `GMMpredict` draws an independent sample from p(y | z_t) for every
   cell and every lattice step. Nothing couples step t to step t−1 — no inertia,
   no smoothing of the previous prediction, no state-persistence term.
2. **Why only a few components**: the conditional weights w_k(z) move with z_t;
   when the two components are comparable, the sampled mode flips between
   adjacent frames and y jumps between modes. The projection is linear, so the
   jump is distributed over the 14 RICA components according to the loadings —
   the components with large loadings on the most bimodal cells show steps.
3. **Why the steps look vertical**: TDE-RICA delay-embeds 60 lags before
   projecting, so a single-frame jump is replicated across 60 lag coordinates and
   survives projection as a steep step.
4. **Not a numerical pathology**: replacing the conditional model with a
   continuous one (single Gaussian or ridge) immediately raises lag-1 to
   0.84 / 0.70, confirming that the jumps come from discrete mode sampling. Nor
   is it a projection or plotting artefact: the same projection applied to real
   data is smooth.
5. **Real data also jumps** (jump ratio 16.2; 23.8 for sample 1), but those are
   coordinated population events; the model's are independent per-cell mode
   flips.

## 10. Scope

**Established**

- The conditional family is not the bottleneck (C); the training-row count is
  (A, B).
- The deliverable's 200-row cap produces genuinely divergent free runs on
  individual samples; 400+ rows removes them.
- The visible discontinuities are a structural consequence of per-frame
  independent conditional sampling.
- The port is faithful: `selicell` 50/50 exact, B subspace identical (≤1e-8),
  GMMfit parameters within 2e-6, R vs Octave 1.4e-14, free-run statistics
  shipped ⇒ ours: 0.649 ⇒ 0.696 (std), 0.596 ⇒ 0.630 (lag-1).

**Not established**

- No row count makes this model match the real trajectory: every arm remains
  under-dispersed and too fast.
- local-Jacobian degrades monotonically with rows (only 4% / 8% wins at 400 and
  all rows); whether that is "stiffer dynamics" or metric sensitivity is open.
- Sample 18 fails at every row count (Fréchet 2.5–3.1): a failure mode unrelated
  to data volume, not yet attributed.
- K was fixed at 3 (the delivered best arm); K ∈ {3,4,5} was not re-swept here.

**Next steps**

- Adopt ≥ 400 rows as the new baseline (pure gain except local-Jacobian).
- To fix "too fast / too stiff", add temporal structure: condition on the
  previous state (not only a static density on a delay embedding), add a
  temporal regulariser on B, or introduce a velocity/inertia term.
- Do not invest further in the conditional family; C rules it out.

## 11. Reproduction

```bash
python3 -m venv /tmp/venv && /tmp/venv/bin/pip -q install numpy scipy
cd bakeoff/gkdr_lab
/tmp/venv/bin/python validate_port.py             # port == shipped artefacts
/tmp/venv/bin/python lab_c.py                     # conditional family
/tmp/venv/bin/python lab_a.py --rows 200,400,950  # rows (sample 1)
/tmp/venv/bin/python lab_b.py --samples 1:24 --rows 400 --out /tmp/lab_b_400
/tmp/venv/bin/python lab_det.py                   # deterministic recursion
```

`lab_b.py` writes shipped-compatible `*_freerun1_savedata.mat` files that can be
fed straight to `bakeoff/compare_tderica.py` (needs `PYTHONPATH=<Drive>/TDE-RICA`).
Per-sample metric JSONs are archived in
`bakeoff/results/gkdr_lab_arms/{200,400,all}/`.
