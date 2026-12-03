"""Evaluate rSLDS vs gKDR-GMM free-runs on many samples, aggregate.

For each sample: fit rSLDS (K=4, K=6) on the gKDR target-cell lattice,
free-run 601 lattice frames, project real + both sims into the TDE-RICA
component space (paper motifs, timeScale=5), score with the tderica
similarity suite, and aggregate over samples.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rslsd_freerun import fit_rslsd_lite, calibrate_variance, CONTEXT  # noqa: E402
from compare_tderica import (clean_report, safe_similarity_report,  # noqa: E402
                             bakeoff_extras, load_gkdr_sim,
                             load_rslsd_sim, project_to_components,
                             project_data, BAKEOFF_MAT)
import scipy.io  # noqa: E402

WORK = "/Users/yanlu/Documents/elegans/bakeoff/gkdr_work"
RESULTS = "/Users/yanlu/Documents/elegans/bakeoff/results"
DATA_CSV = "/Users/yanlu/Google Drive/マイドライブ/cleandata_smoothened2/{s}_ratio.csv"
COMMON = f"{WORK}/common_data/sample{{s}}_data.mat"
SIMDIR = f"{WORK}/simulation_results/indirect_k30_tau10_K{{K}}_kGMM2"
FREERUN = f"{SIMDIR}/sample{{s}}_freerun1_savedata.mat"
FREERUN_LEN = 601
GKDR_K = (3, 4, 5)
RSLSD_K = (4, 6)


def rslsd_sim(common_mat, K, out_npz):
    d = scipy.io.loadmat(common_mat)
    data = d["data"]
    targetcells = d["targetcells"].ravel().astype(int) - 1
    targetcellnames = [str(x[0]) for x in d["targetcellnames"].ravel()]
    Tc_real = np.arange(0, data.shape[0], 5)
    real_lat = data[Tc_real][:, targetcells]
    gen, Cov = fit_rslsd_lite(real_lat, K=K)
    calibrate_variance(gen, real_lat, Cov)
    rng = np.random.default_rng(0)
    sim = gen(real_lat[-CONTEXT:], FREERUN_LEN, 1, rng)[CONTEXT:]
    np.savez_compressed(out_npz, sim=sim, real_lat=real_lat,
                        names=np.array(targetcellnames),
                        params=np.array(json.dumps(
                            dict(K=K, freerun_length=FREERUN_LEN,
                                 context=CONTEXT, seed=0)), dtype=object))
    return sim, real_lat, targetcellnames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=",".join(str(i) for i in range(1, 25)))
    ap.add_argument("--tderica-mat", default=BAKEOFF_MAT)
    args = ap.parse_args()
    samples = [int(x) for x in args.samples.split(",")]

    coeff = scipy.io.loadmat(args.tderica_mat,
                             variable_names=["strNamesOrdered", "coeffEmbed2"])
    all_rows = []

    for s in samples:
        common = COMMON.format(s=s)
        if not os.path.exists(common):
            print(f"skip {s}: no common_data")
            continue
        row = {"sample": s}

        # ---- gKDR free-runs (already computed by octave batch) ----
        gkdr = {}
        missing_gkdr = [K for K in GKDR_K
                        if not os.path.exists(FREERUN.format(s=s, K=K))]
        if missing_gkdr:
            print(f"skip {s}: missing gKDR freerun K={missing_gkdr}")
            continue
        for K in GKDR_K:
            real, sim, names, tc_real, _ = load_gkdr_sim(
                FREERUN.format(s=s, K=K))
            gkdr[K] = (real, sim, names)

        # ---- rSLDS free-runs ----
        rslsd = {}
        for K in RSLSD_K:
            out_npz = os.path.join(RESULTS, f"rslsd_freerun_sample{s}_K{K}.npz")
            sim, real_lat, names2 = rslsd_sim(common, K, out_npz)
            rslsd[K] = (real_lat, sim, names2)
            print(f"sample {s}: rSLDS K={K} done")

        real0, _, names0 = gkdr[3]
        assert names0 == rslsd[6][2], f"sample {s}: cell set mismatch"

        # ---- TDE-RICA projection ----
        mapped_idx, coeff_g, cell_subset, missing = project_to_components(
            names0, coeff)
        comp_real = project_data(real0[:, cell_subset], coeff_g)
        comps = {}
        for K in GKDR_K:
            comps[f"gkdr{K}"] = project_data(
                gkdr[K][1][:, cell_subset], coeff_g)
        for K in RSLSD_K:
            comps[f"rslsd{K}"] = project_data(
                rslsd[K][1][:, cell_subset], coeff_g)
        print(f"sample {s}: mapped {len(mapped_idx)}/{len(names0)} "
              f"missing={missing}, comp_real {comp_real.shape}")

        # ---- metrics ----
        for key, comp in comps.items():
            rep = clean_report(safe_similarity_report(comp_real, comp))
            rep["bakeoff_extras"] = bakeoff_extras(comp_real, comp)
            row[key] = rep

        # gKDR-K4 vs rSLDS-K4 direct
        rep44 = clean_report(safe_similarity_report(
            comps["gkdr4"], comps["rslsd4"]))
        row["gkdr4_vs_rslsd4"] = rep44

        row["n_cells_mapped"] = int(len(mapped_idx))
        row["cells_missing"] = missing
        row["real_frames"] = int(len(comp_real))
        all_rows.append(row)
        np.savez_compressed(
            os.path.join(RESULTS, f"compare_tderica_sample{s}_comps.npz"),
            comp_real=comp_real,
            **{k: v for k, v in comps.items()})

        with open(os.path.join(RESULTS, f"compare_tderica_sample{s}.json"),
                  "w") as f:
            json.dump(row, f, indent=2, default=str)
        print(f"sample {s}: done")

    # ---- aggregate ----
    def _mean(key, path):
        vals = []
        for r in all_rows:
            if key not in r:
                continue
            v = r[key]
            for p in path.split("."):
                v = v[p]
            vals.append(v)
        if not vals:
            return float("nan")
        if isinstance(vals[0], list):
            vals = [x for v in vals for x in v]
        return float(np.mean(vals))

    agg = {"n_samples": len(all_rows), "samples": [r["sample"] for r in all_rows]}
    models = [f"gkdr{K}" for K in GKDR_K] + [f"rslsd{K}" for K in RSLSD_K]
    for m in models:
        agg[m] = {
            "wasserstein": _mean(m, "distribution.wasserstein_global"),
            "kl_mean": _mean(m, "distribution.kl_divergence"),
            "kernel_transition": _mean(m, "dynamics.kernel_transition"),
            "dtw": _mean(m, "time_alignment.dtw_distance"),
            "frechet": _mean(m, "time_alignment.frechet_distance"),
            "jacobian": _mean(m, "dynamics.local_jacobian.jacobian_distance"),
            "corr_mse": _mean(m, "bakeoff_extras.corr_mse"),
            "std_ratio": _mean(m, "bakeoff_extras.std_ratio"),
            "tail_decay": _mean(m, "bakeoff_extras.tail_decay"),
            "range_overlap": _mean(m, "bakeoff_extras.range_overlap"),
        }
    out = os.path.join(RESULTS, "compare_tderica_aggregate.json")
    with open(out, "w") as f:
        json.dump(agg, f, indent=2)
    print(f"\nwrote {out}  ({len(all_rows)} samples)")


if __name__ == "__main__":
    main()
