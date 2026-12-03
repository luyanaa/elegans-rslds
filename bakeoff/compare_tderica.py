"""Compare gKDR-GMM vs rSLDS free-running simulations using TDE-RICA metrics.

Protocol (mirrors the original test2022105_compare_real_and_simulation_
by_tderica_2.m): both simulations are time-delay embedded at the lattice
rate (timeScale=5, dimEmbed=60) and projected through the paper's
TDE-RICA motif matrix (coeffEmbed2) restricted to the sample's target
cells, into the shared 14-component occurrence space.  Real vs sim are
then scored with the tderica similarity metric suite (time alignment,
distribution, and continuous-dynamics D3 metrics) plus the bakeoff's
standalone metric mirrors.

Usage:
  python compare_tderica.py --gkdr-mat <sample1_freerun1_savedata.mat>
                            --rslsd-npz <rslsd_freerun_sample1_K6.npz>
                            --out results/compare_tderica_sample1.json
"""
import argparse
import json
import os

import numpy as np
import scipy.io

from tderica import delayembed, project
from tderica._similarity import (similarity_report, cosine_heatmap,
                                 dtw_distance, wasserstein_distance,
                                 kl_divergence_1d, kernel_transition_comparison,
                                 transfer_entropy, local_jacobian_comparison)
from tderica import compare_sim_to_real

BAKEOFF_MAT = ("/Users/yanlu/Library/CloudStorage/"
               "GoogleDrive-arkw.hideki@gmail.com/マイドライブ/"
               "test20220308_tderica_expansion_visualize_results_2_"
               "captured_comp_and_coeff.mat")
TIME_SCALE = 5          # lattice stride; coeffEmbed2 subsampled by this
DIM_EMBED_G = 60        # 300 / TIME_SCALE


# --- bakeoff standalone metric mirrors (bakeoff.py) -----------------------
def m_corr_mse(A, B):
    ra = np.corrcoef(A.T)
    rb = np.corrcoef(B.T)
    return float(np.mean((ra - rb) ** 2))


def m_std_ratio(A, B):
    return float(np.mean(B.std(0) / (A.std(0) + 1e-9)))


def m_tail_decay(B):
    n = len(B)
    if n < 400:
        return float("nan")
    return float(B[-200:].std(0).mean() / (B[:200].std(0).mean() + 1e-9))


def m_range_overlap(A, B):
    K = A.shape[1]
    ov = []
    for k in range(K):
        lo = max(A[:, k].min(), B[:, k].min())
        hi = min(A[:, k].max(), B[:, k].max())
        un = max(A[:, k].max(), B[:, k].max()) - min(A[:, k].min(), B[:, k].min())
        ov.append(max(0, hi - lo) / (un + 1e-12))
    return float(np.mean(ov))


def bakeoff_extras(comp_real, comp_sim):
    A, B = comp_real, comp_sim
    return {
        "corr_mse": m_corr_mse(A, B),
        "std_ratio": m_std_ratio(A, B),
        "tail_decay": m_tail_decay(B),
        "range_overlap": m_range_overlap(A, B),
    }


def _jsonify(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: _jsonify(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonify(v) for v in x]
    return x


def clean_report(rep):
    """JSON-safe report (drop the heatmap matrix, serialize arrays)."""
    out = _jsonify(rep)
    out["time_alignment"].pop("heatmap", None)
    return out


def frechet_distance_iter(comp_a, comp_b):
    """Discrete Frechet distance, iterative DP.

    Same definition as tderica._similarity.frechet_distance (which is
    recursive and overflows the stack at ~10^3 trajectory lengths).
    """
    A = np.asarray(comp_a, float)
    B = np.asarray(comp_b, float)
    A = A[~np.any(np.isnan(A), axis=1)]
    B = B[~np.any(np.isnan(B), axis=1)]
    n, m = len(A), len(B)
    if n == 0 or m == 0:
        return float("inf")
    from scipy.spatial.distance import cdist
    D = cdist(A, B, metric="euclidean")
    ca = np.full((n, m), -1.0)
    ca[0, 0] = D[0, 0]
    for j in range(1, m):
        ca[0, j] = max(ca[0, j - 1], D[0, j])
    for i in range(1, n):
        ca[i, 0] = max(ca[i - 1, 0], D[i, 0])
        for j in range(1, m):
            ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]),
                           D[i, j])
    return float(ca[n - 1, m - 1])


def safe_similarity_report(comp_a, comp_b):
    """similarity_report with an iterative Frechet (library's overflows)."""
    sim_mat, sim_stats = cosine_heatmap(comp_a, comp_b)
    n_test = 200
    # radius must at least span the length mismatch or the band is empty
    radius = max(50, abs(len(comp_a) - len(comp_b)))
    report = {
        "time_alignment": {
            "cosine_diagonal_mean": sim_stats.get("diagonal_mean", None),
            "cosine_diagonal_std": sim_stats.get("diagonal_std", None),
            "cosine_global_mean": sim_stats.get("global_mean"),
            "dtw_distance": dtw_distance(comp_a, comp_b, radius=radius),
            "frechet_distance": frechet_distance_iter(comp_a, comp_b),
            "heatmap": sim_mat,
        },
        "distribution": {
            "wasserstein_global": wasserstein_distance(comp_a, comp_b),
            "wasserstein_per_component": wasserstein_distance(
                comp_a, comp_b, per_component=True),
            "kl_divergence": kl_divergence_1d(comp_a, comp_b),
        },
        "dynamics": {
            "kernel_transition": kernel_transition_comparison(
                comp_a, comp_b, n_test_points=n_test),
            "transfer_entropy_a_to_b": transfer_entropy(comp_a, comp_b),
            "transfer_entropy_b_to_a": transfer_entropy(comp_b, comp_a),
            "local_jacobian": local_jacobian_comparison(
                comp_a, comp_b, n_test_points=min(n_test, 50)),
        },
    }
    return report


def load_gkdr_sim(mat_path):
    d = scipy.io.loadmat(mat_path)
    rp = d["real_predict"]                       # (nx, 1 + Mt) with salt
    tc_real = d["Tc_real"].ravel()               # 1-based lattice indices
    tc_all = d["Tc_all"].ravel()
    use_salt = rp.shape[1] > len(d["targetcellnames"].ravel())
    target_names = [str(x[0]) for x in d["targetcellnames"].ravel()]
    if use_salt:
        real = rp[:len(tc_real), 1:]
        sim = rp[len(tc_real):, 1:]
    else:
        real = rp[:len(tc_real), :]
        sim = rp[len(tc_real):, :]
    return real, sim, target_names, tc_real, tc_all


def load_rslsd_sim(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    return d["real_lat"], d["sim"], [str(x) for x in d["names"]]


def project_to_components(cells, coeff, time_scale=TIME_SCALE):
    """Map target names -> 177-cell motif columns; return column subset."""
    str_names = [str(x[0]) for x in coeff["strNamesOrdered"].ravel()]
    name_to_idx = {n: i for i, n in enumerate(str_names)}
    mapped = [name_to_idx.get(n) for n in cells]
    missing = [n for n, m in zip(cells, mapped) if m is None]
    mapped_idx = np.array([m for m in mapped if m is not None])
    if len(mapped_idx) == 0:
        raise RuntimeError(f"no target cells map into the 177-cell set; "
                           f"missing={missing}")
    coeff_full = coeff["coeffEmbed2"]            # (14, 300, 177)
    coeff_g = coeff_full[:, ::time_scale, :][:, :, mapped_idx]
    cell_subset = np.array([m is not None for m in mapped])
    return mapped_idx, coeff_g, cell_subset, missing


def project_data(lat_data, coeff_g):
    tde = delayembed(np.asarray(lat_data, float), coeff_g.shape[1])
    return project(tde, coeff_g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gkdr-mat", required=True)
    ap.add_argument("--rslsd-npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tderica-mat", default=BAKEOFF_MAT)
    ap.add_argument("--label", default="sample #1")
    args = ap.parse_args()

    real, gkdr_sim, gkdr_names, tc_real, tc_all = load_gkdr_sim(args.gkdr_mat)
    rslsd_real, rslsd_sim, rslsd_names = load_rslsd_sim(args.rslsd_npz)
    assert gkdr_names == rslsd_names, "cell sets must match"
    assert np.allclose(real, rslsd_real, atol=1e-8), \
        "real lattice mismatch between gKDR MAT and rSLDS npz"

    coeff = scipy.io.loadmat(args.tderica_mat,
                             variable_names=["strNamesOrdered", "coeffEmbed2"])
    mapped_idx, coeff_g, cell_subset, missing = project_to_components(
        gkdr_names, coeff)
    # keep only target cells present in the 177-cell motif set
    real = real[:, cell_subset]
    gkdr_sim = gkdr_sim[:, cell_subset]
    rslsd_sim = rslsd_sim[:, cell_subset]

    comp_real = project_data(real, coeff_g)          # (1141, 14)
    comp_gkdr = project_data(gkdr_sim, coeff_g)      # len(gkdr_sim)-59, 14
    comp_rslsd = project_data(rslsd_sim, coeff_g)    # len(rslsd_sim)-59, 14
    print(f"mapped {len(mapped_idx)}/{len(gkdr_names)} cells "
          f"missing={missing}")
    print(f"comp shapes: real {comp_real.shape}, gkdr {comp_gkdr.shape}, "
          f"rslsd {comp_rslsd.shape}")

    report = {
        "label": args.label,
        "time_scale": TIME_SCALE,
        "dim_embed_g": DIM_EMBED_G,
        "n_cells_mapped": int(len(mapped_idx)),
        "cells_missing_from_177": missing,
        "real_frames": int(len(real)),
        "sim_frames": int(len(gkdr_sim)),
        "real_vs_gkdr": clean_report(
            safe_similarity_report(comp_real, comp_gkdr)),
        "real_vs_rslsd": clean_report(
            safe_similarity_report(comp_real, comp_rslsd)),
        "gkdr_vs_rslsd": clean_report(
            safe_similarity_report(comp_gkdr, comp_rslsd)),
        "bakeoff_extras": {
            "real_vs_gkdr": bakeoff_extras(comp_real, comp_gkdr),
            "real_vs_rslsd": bakeoff_extras(comp_real, comp_rslsd),
        },
        "gkdr_mat": os.path.basename(args.gkdr_mat),
        "rslsd_npz": os.path.basename(args.rslsd_npz),
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"wrote {args.out}")

    # component trajectories for reuse/plotting
    npz_out = args.out.replace(".json", "_comps.npz")
    np.savez_compressed(
        npz_out, comp_real=comp_real, comp_gkdr=comp_gkdr,
        comp_rslsd=comp_rslsd, mapped_idx=mapped_idx)
    print(f"wrote {npz_out}")


if __name__ == "__main__":
    main()
