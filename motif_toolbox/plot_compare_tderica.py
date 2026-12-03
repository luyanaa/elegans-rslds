"""Scatter-matrix figures: real vs simulated TDE-RICA component trajectories.

Mirrors tderica.compare_sim_to_real's plot matrix (real blue, sim red),
saved as PNGs from the comparison's component outputs.
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--comps-npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--which", choices=["gkdr", "rslsd"], default="gkdr")
    args = ap.parse_args(argv)

    d = np.load(args.comps_npz)
    comp_real = d["comp_real"]
    comp_sim = d["comp_gkdr"] if args.which == "gkdr" else d["comp_rslsd"]
    label = "gKDR-GMM" if args.which == "gkdr" else "rSLDS"
    n = comp_real.shape[1]

    fig, axes = plt.subplots(n, n, figsize=(2.5 * n, 2.5 * n),
                             constrained_layout=True)
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if i == j:
                ax.hist(comp_real[:, i], bins=30, color="blue", alpha=0.5)
                ax.hist(comp_sim[:, i], bins=30, color="red", alpha=0.5)
            else:
                ax.plot(comp_real[:, j], comp_real[:, i], "b.",
                        markersize=1, alpha=0.3)
                ax.plot(comp_sim[:, j], comp_sim[:, i], "r-",
                        linewidth=0.5, alpha=0.5)
            if i == n - 1:
                ax.set_xlabel(f"Comp {j + 1}")
            if j == 0:
                ax.set_ylabel(f"Comp {i + 1}")
    fig.suptitle(f"TDE-RICA components: simulated ({label}, red) vs real "
                 f"(blue) — {args.title}", fontsize=10)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
