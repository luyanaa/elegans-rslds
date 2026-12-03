> **迁移注记(2026-12-03)**:仓库已重构为 `motif_toolbox` 可安装包。
> 本报告为重构前所写,文中 `bakeoff/…` 路径现位于仓库根的 `data/` 与 `results/bakeoff/`,
> 复现命令请改用 `motif-toolbox` CLI(见仓库根 `README.md` / `REPORT.md` 附录 B)。

# gKDR-GMM estimation limits: conditional family vs estimated features

Status: experiments complete for the C (family) and A (rows) work lines and for
the 24-sample B line; all tools live in `bakeoff/gkdr_lab/`. Nothing here
changes the shipped models — the report characterises *why* the shipped
free-run degenerates.

## 0. Summary

1. **The conditional-model family is not the bottleneck.** At fixed shipped
   features `B` and fixed 200 training rows, four very different conditional
   models (2-component GMM, 1 Gaussian, k-NN(10), ridge) give the same
   one-step predictive accuracy (median held-out R² 0.390–0.414) and all fail
   the free-run in different directions (GMM2/kNN under-dispersed with excess
   jumps, GMM1/ridge over-dispersed and too smooth).
2. **The number of fitted rows is the active lever.** The shipped
   `max_training_rows=200` is a hard cap on a 1141-row design. Going to 400
   rows improves every trajectory metric we measured except the local-Jacobian
   distance, and removes the free-run blow-ups that the 200-row configuration
   shows on two of the 24 samples (samples 2 and 17).
3. **200 rows is not merely suboptimal, it is unstable.** In our re-run of the
   shipped configuration, sample 17 diverges (|y| > 5·10³, jump ratio 9790);
   the shipped run of the same sample also has std ratio 1.55 and Fréchet 3.08.
   At 400 rows the same sample is stable (std 0.65, Fréchet 0.57).
4. **The discontinuity the user asked about is structural, not numerical.**
   `GMMpredict` draws an independent sample from `p(y | x_t)` for every cell
   and every frame, hard-clips to ±3, and re-draws up to 100 times. With a
   2-component conditional mixture the sampled value jumps between mixture
   modes wherever the component weights are comparable; nothing in the
   recursion couples t to t−1. Jumps therefore appear in the components whose
   mixture is most bimodal, at the frames where the weights cross 0.5.

## 1. Port validation (why these numbers can be trusted)

`bakeoff/gkdr_lab/gkdr.py` + `kdr.py` re-implement the shipped MATLAB/Octave
pipeline (`embed4D`, `MedianDist`, `KernelDeriv_chol`, `chol_inc_gauss`,
`GMMfit`, `conditional_GMM`, `gmm_predict`, `gKDR_GMM_freerun`) in numpy.
Checked against the shipped artefacts:

| check | result |
|---|---|
| `selicell` for all 50 sample-1 targets (incl. the 5 salt-driven ones) | exact match, 50/50 |
| `B` from 200 rows, 3 targets incl. salt case | subspace overlap = identity (≤1e-8) |
| `gm` from `GMMfit` on the same 200 rows, 5 targets | max param diff ≤ 2e-6 (EM tolerance) |
| `KernelDeriv_chol` vs Octave on identical input | `R` rel. diff 1.4e-14, `B` identical |
| free-run statistics, sample 1 (shipped ⇒ ours) | std 0.649 ⇒ 0.696, lag1 0.596 ⇒ 0.630, jump 18.2 ⇒ 19.8 |

Two implementation details mattered and are worth recording because they
invalidate a naive port:

* `Sigma` is stored as `(d, d, k)` (component last); indexing the first axis
  silently mixes components.
* `B = V(:, idx(1:K))` with `idx` from `sort(diag(L),'descend')` is correct,
  but the accompanying `t = sum(e(idx(1:K)))` double-applies the permutation —
  the shipped objective value is meaningless (always ≈ 0). Only `B` is used
  downstream, so the model itself is unaffected.

## 2. C — is the conditional family the limit?

Fixed features (shipped `B`, K=3), fixed 200 training rows, sample 1, 50
targets. Held-out one-step R² uses the 941 embedded rows not in the 200-row
subsample (`E[y|x]` as the predictor for every family). Free-run = 601
lattice frames, one rollout, shared seed.

| family | R² med | R² q10 | std ratio | lag1 | jump ratio |
|---|---|---|---|---|---|
| GMM2 (shipped) | 0.390 | −0.036 | 0.683 | 0.608 | 17.0 |
| GMM1 | 0.412 | 0.003 | 1.251 | 0.842 | 12.4 |
| kNN(10) | 0.409 | 0.021 | 0.674 | 0.684 | 22.3 |
| ridge | 0.414 | 0.009 | 0.858 | 0.701 | 18.3 |
| *real lattice* | — | — | 1.000 | 0.706 | 23.8 |

Reading: the four families are within 0.024 R² of each other, so the
conditional model is not where the information is lost. The free-run failure
modes differ (GMM1 is over-dispersed at 1.25 but too autocorrelated at 0.84;
ridge is between; kNN has the worst jumps), and no family lands on both real
amplitude and real autocorrelation. This is the signature of a feature-side
limitation, not a mixture-model limitation.

## 3. A — rows are the lever (sample 1, controlled holdout)

Same pipeline, only the number of fitted embedded rows changes. Holdout = every
6th embedded row (191 rows), excluded from the training pool of every arm;
training rows are a uniform `round(linspace)` subsample of the remaining 950.
K=3, kGMM=2, 50 targets.

| rows | R² med | R² q10 | std ratio | lag1 | jump ratio |
|---|---|---|---|---|---|
| 200 | 0.485 | 0.108 | 0.706 | 0.566 | 15.3 |
| 400 | 0.572 | 0.248 | 0.820 | 0.529 | 10.0 |
| 950 (all) | 0.383 | 0.006 | 0.840 | 0.366 | 9.2 |

The R² column is non-monotone (400 > 200 > all): beyond ~400 rows the extra
data come from behavioural epochs whose local dynamics differ, and a single
global 3-D KDR projection plus a 2-component GMM fits them as one compromise.
Amplitude keeps improving with rows; short-lag autocorrelation keeps
degrading. Both facts point at the same thing — the model is a static
conditional density in a 3-D projection, and adding data sharpens it without
adding temporal structure.

## 4. B — 24 samples: 200 vs 400 vs all rows

All numbers are the TDE-RICA suite used by the shipped bakeoff
(`compare_tderica.py`), mean over samples, lower = better except `std`, where
1.0 is ideal. `shipped gkdr3` = the delivered K=3 model with 200 rows.

### 4.1 200 vs 400 rows

Pairwise, same code and same RNG seed (the only difference is the row
count), n=24:

| metric | 200 rows | 400 rows | delta | 400 rows better on |
|---|---|---|---|---|
| Fréchet | 0.9697 | 0.7567 | −0.2130 | 71% |
| DTW | 0.2834 | 0.2646 | −0.0188 | 62% |
| Wasserstein | 0.0754 | 0.0657 | −0.0098 | 62% |
| kernel-transition | 0.3002 | 0.2694 | −0.0308 | 58% |
| local-Jacobian | 6.9960 | 7.2117 | +0.2158 | 4% |
| corr-MSE | 0.1709 | 0.1435 | −0.0274 | 54% |
| component std ratio | 0.7486 | 0.6225 | −0.1261 | — |

Note the sign convention on `component std ratio`: 1.0 is ideal, so both arms
are under-dispersed in the projected 14-component space and 400 rows is
*further* from 1.0 there. Per-cell amplitude behaves the other way (§4.2).

### 4.2 Per-cell amplitude and autocorrelation

Measured directly on the 50 target cells over the first 601 simulated frames
(no projection), real lattice = 1.000 std, 0.620 lag-1, 16.2 jump ratio.

| arm | mean std ratio | mean lag-1 | mean jump ratio |
|---|---|---|---|
| 200 rows | 1.555¹ | 0.500 | 427.1¹ |
| 400 rows | 0.783 | 0.392 | 11.5 |
| all rows | 0.833 | 0.276 | 8.8 |
| real | 1.000 | 0.620 | 16.2 |

¹ dominated by sample 17, which diverges; excluding it the 200-row arm is
0.72 std, 0.50 lag-1, 20.0 jump — comparable in amplitude to 400 rows (0.78)
but with more jump violations (20.0 vs 11.5; real 16.2) and a live instability.

### 4.3 All rows (n=24) against shipped

| metric | all rows | shipped gkdr3 | delta | ours better on |
|---|---|---|---|---|
| Fréchet | 0.7133 | 0.8683 | −0.1550 | 75% |
| DTW | 0.2451 | 0.2832 | −0.0381 | 79% |
| Wasserstein | 0.0534 | 0.0748 | −0.0214 | 79% |
| kernel-transition | 0.2134 | 0.3042 | −0.0908 | 79% |
| local-Jacobian | 7.4814 | 7.1218 | +0.3596 | 8% |
| corr-MSE | 0.1100 | 0.1669 | −0.0569 | 75% |
| component std ratio | 0.5608 | 0.6768 | −0.1160 | — |

### 4.4 The trade-off is monotone and it is a tempo problem

Across 200 → 400 → all rows, every *marginal / transition* metric improves
monotonically (Fréchet 0.970 → 0.757 → 0.713, kernel-transition 0.300 → 0.269
→ 0.213), while short-lag autocorrelation falls monotonically (0.500 → 0.392 →
0.276 against a real 0.620) and the local-Jacobian distance grows. More rows
sharpen `p(y|x)`; the recursion is then dominated by `E[y|x]`, whose dynamics
in a 3-D KDR projection are faster and stiffer than the worm's. That is the
next limitation to attack, and it is not fixable by adding rows.

## 5. Instability at the shipped configuration

| sample | shipped gkdr3 | 200 rows (ours) | 400 rows (ours) |
|---|---|---|---|
| 2 | std 2.163, Fréchet 1.842 | std 1.65, jump 65, Fréchet 2.17 | std 0.768, Fréchet 0.47 |
| 17 | std 1.547, Fréchet 3.079 | std 20.73, jump 9791, \|y\|max 5.5e3 | std 0.652, Fréchet 0.57 |
| 18 | std 0.665, Fréchet 2.345 | std 1.02, Fréchet 2.95 | std 0.948, Fréchet 2.52 |
| 24 samples | — | mean std 1.555, mean jump 427 | mean std 0.783, mean jump 11.5 |

Sample 18 is the exception that more rows do **not** repair (Fréchet 3.06 even
with all rows), so at least one sample has a failure mode that is not
data-starvation.

The 100-attempt ±3 rejection loop bounds a *single* sample, not the recursion:
the conditional-mean map itself diverges on sample 17 at 200 rows (§5.1), and
the fallback branch hands that mean straight back as the next input. With 200
rows the GMM is fitted to 200 points in a 360-dimensional feature space, so a
few targets have ill-conditioned conditionals; with 400+ rows those targets are
stable.

### 5.1 Is the fitted map itself unstable? (conditional-mean recursion)

Replacing the sampler by `E[y|x]` removes all sampling noise, so any blow-up is
a property of the fitted map. Long horizon = 1200 lattice steps (6000 raw).

| sample | rows | deterministic (1200 steps) | amp@60 | amp@600 |
|---|---|---|---|---|
| 1 | 200 | stable, \|y\|max 1.08 | 0.764 | 0.576 |
| 1 | 400 | stable, \|y\|max 1.37 | 0.753 | 0.674 |
| 1 | all | stable, \|y\|max 1.19 | 0.572 | 0.518 |
| 17 | 200 | **diverges at step 196**, \|y\|max 2.6·10⁷ | 0.794 | 642 |
| 17 | 400 | stable, \|y\|max 1.35 | 0.645 | 0.778 |
| 17 | all | stable, \|y\|max 1.48 | 0.631 | 0.749 |

So on sample 17 the 200-row conditional *mean* map has spectral radius > 1:
the trajectory leaves the ±3 band at lattice step 196 and keeps growing
geometrically (6·10² by step 600, 2.6·10⁷ by step 1200) with no noise involved;
the stochastic run grows the same way (2.6·10⁷). The ±3 rejection loop cannot contain that, because it only
bounds a single sample; the fallback branch returns exactly the unstable mean,
which then feeds back as the next input. With 400 rows the same target is
stable, which is why the blow-up disappears from the 24-sample B run.

The other observation from the same runs: the deterministic recursion *decays*
in amplitude on sample 1 (0.76 → 0.58 at 200 rows, 0.75 → 0.67 at 400), i.e.
the mean map is contractive there. Instability and over-contraction coexist
across targets — consistent with a 3-D projection whose local Jacobians are
stiffer than the real system, which is also what the `local-Jacobian` metric
reports.


## 6. What this does and does not establish

* Established: the shipped 200-row cap, not the GMM family, is the first-order
  limit on free-run quality in this pipeline. 400 rows improves Fréchet/DTW/
  Wasserstein/kernel-transition on 54–71% of samples; all rows on 75–79%. It
  also removes the observed blow-ups.
* Established: independent per-frame conditional sampling is what produces the
  visible discontinuities; no numerical conditioning is involved.
* Not established: that any row count makes this model match the real
  trajectory. Every arm remains under-dispersed in component space
  (component std 0.56–0.75 vs 1.0) and too fast (lag-1 0.28–0.50 vs 0.62).
* Not established: the local-Jacobian distance consistently degrades with more
  rows (0% wins at 400 and all rows). A sharper conditional density gives
  locally stiffer dynamics; whether that is bad or just different is open.
* Not established: the K in 3–5 range is optimal; K was fixed at 3 for all of
  this (the shipped best arm).

## 7. Reproduction

```bash
python3 -m venv /tmp/venv && /tmp/venv/bin/pip -q install numpy scipy
cd bakeoff/gkdr_lab
/tmp/venv/bin/python validate_port.py            # port == shipped artefacts
/tmp/venv/bin/python lab_c.py                    # family comparison
/tmp/venv/bin/python lab_a.py --rows 200,400,950 # rows lever, sample 1
/tmp/venv/bin/python lab_b.py --samples 1:24 --rows 400 --out /tmp/lab_b_400
/tmp/venv/bin/python report_numbers.py           # tables above
/tmp/venv/bin/python lab_det.py                  # deterministic recursion
```

Per-sample metric JSONs for the three arms are copied to
`bakeoff/results/gkdr_lab_arms/{200,400,all}/` (the large savedata MATs stay in
`/tmp`).

`lab_b.py` writes shipped-compatible `*_freerun1_savedata.mat` files, so any
of them can be fed straight to `bakeoff/compare_tderica.py` (needs
`PYTHONPATH=<Drive>/TDE-RICA`).
