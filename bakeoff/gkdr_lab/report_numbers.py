"""Emit the markdown tables used in bakeoff/results/gkdr_estimation_report.md."""
import glob
import json
import os

import numpy as np

SHIP = "/Users/yanlu/Documents/elegans/bakeoff/results"


def load_arm(d):
    o = {}
    for f in glob.glob(d + "/sample*_metrics.json"):
        o[int(f.split("sample")[1].split("_")[0])] = json.load(open(f))
    return o


def quick(d):
    o = {}
    for f in glob.glob(d + "/sample*_quick.json"):
        o[int(f.split("sample")[1].split("_")[0])] = json.load(open(f))
    return o


def shipped():
    o = {}
    for f in sorted(glob.glob(SHIP + "/compare_tderica_sample*.json")):
        d = json.load(open(f))
        o[int(d["sample"])] = d
    return o


def metric(d, key):
    return {
        "frechet": lambda x: x["time_alignment"]["frechet_distance"],
        "dtw": lambda x: x["time_alignment"]["dtw_distance"],
        "w1": lambda x: x["distribution"]["wasserstein_global"],
        "kt": lambda x: x["dynamics"]["kernel_transition"],
        "jac": lambda x: x["dynamics"]["local_jacobian"]["jacobian_distance"],
        "corr_mse": lambda x: x["bakeoff_extras"]["corr_mse"],
        "std": lambda x: x["bakeoff_extras"]["std_ratio"],
        "overlap": lambda x: x["bakeoff_extras"]["range_overlap"],
        "tail": lambda x: x["bakeoff_extras"]["tail_decay"],
    }[key](d)


KEYS = ["frechet", "dtw", "w1", "kt", "jac", "corr_mse", "std"]


def table(arm, ship, label):
    sids = sorted(arm)
    print(f"\n### {label} (n={len(sids)})")
    print("| metric | ours | shipped gkdr3 | delta | ours better on |")
    print("|---|---|---|---|---|")
    for k in KEYS:
        a = np.array([float(metric(arm[s], k)) for s in sids])
        b = np.array([float(metric(ship[s]["gkdr3"], k)) for s in sids])
        d = a - b
        print(f"| {k} | {a.mean():.4f} | {b.mean():.4f} | {d.mean():+.4f} | "
              f"{(d < 0).mean()*100:.0f}% |")


def paired(dir_a, dir_b, name_a, name_b):
    a, b = load_arm(dir_a), load_arm(dir_b)
    sids = sorted(set(a) & set(b))
    print(f"\n### {name_a} vs {name_b} (paired, n={len(sids)})")
    print("| metric | %s | %s | delta | %s better on |" % (name_a, name_b, name_a))
    print("|---|---|---|---|---|")
    for k in KEYS:
        x = np.array([float(metric(a[s], k)) for s in sids])
        y = np.array([float(metric(b[s], k)) for s in sids])
        d = x - y
        print(f"| {k} | {x.mean():.4f} | {y.mean():.4f} | {d.mean():+.4f} | "
              f"{(d < 0).mean()*100:.0f}% |")
    qa, qb = quick(dir_a), quick(dir_b)
    print("\namplitude / autocorrelation (per-cell, 601 frames):\n")
    print("| arm | mean std ratio | mean lag1 | mean jump ratio |")
    print("|---|---|---|---|")
    for nm, q in ((name_a, qa), (name_b, qb)):
        ss = [q[s] for s in sids]
        print(f"| {nm} | {np.mean([x['std_ratio'] for x in ss]):.3f} | "
              f"{np.mean([x['lag1'] for x in ss]):.3f} | "
              f"{np.mean([x['jump_ratio'] for x in ss]):.1f} |")


ARCHIVE = {n: os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "results", "gkdr_lab_arms", n)
           for n in ("200", "400", "all")}


def pick(name):
    """Prefer the /tmp run, fall back to the archived metric JSONs."""
    tmp = f"/tmp/lab_b_{name}"
    if glob.glob(tmp + "/sample*_metrics.json"):
        return tmp
    return ARCHIVE["all" if name == "0" else name]


if __name__ == "__main__":
    ship = shipped()
    d200, d400, dall = pick("200"), pick("400"), pick("0")
    if glob.glob(d200 + "/sample*_metrics.json"):
        table(load_arm(d200), ship, "200 rows (in-house, same code/seed)")
        paired(d400, d200, "400 rows", "200 rows")
    table(load_arm(d400), ship, "400 rows")
    table(load_arm(dall), ship, "all rows")
