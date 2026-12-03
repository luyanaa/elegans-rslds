"""Export the occurrence-space bundle for the bake-off (self-contained npz).

For each animal: lattice (step-5) z-scored cells Xlat and the 14-D
occurrence trajectory W = project(delayembed(Xlat, 60), motifs[:, ::5, :]).
"""
import argparse
import numpy as np
import scipy.io

from . import paths

MAT = paths.motif_mat()
OUT = str(paths.data_dir() / "bakeoff_data.npz")
STEP, L = 5, 60


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Export the occurrence-space bundle for the bake-off.")
    ap.add_argument("--mat", default=MAT, help="TDE-RICA motif .mat")
    ap.add_argument("--out", default=OUT,
                    help="default: data/bakeoff_data.npz (ELEGANS_DATA)")
    args = ap.parse_args(argv)
    d = scipy.io.loadmat(args.mat, variable_names=["idxAnimal", "tcrsN3", "coeffEmbed2"])
    idx = d["idxAnimal"].ravel()
    Mg = d["coeffEmbed2"][:, ::STEP, :]      # (14, 60, 177)
    out = {}
    n = 0
    for a in np.argsort(idx)[:8]:
        Xa = d["tcrsN3"][:, :, a]
        cells = np.where(np.all(np.isfinite(Xa), axis=0))[0]
        if cells.size < 10:
            continue
        Xfull = Xa[:, cells]
        ntr = int(0.8 * len(Xfull))
        mu, sd = Xfull[:ntr].mean(0, keepdims=True), Xfull[:ntr].std(0, keepdims=True) + 1e-9
        Xz = (Xfull - mu) / sd
        Xl = Xz[::STEP]
        T, N = Xl.shape
        E = np.stack([Xl[p:T - L + 1 + p] for p in range(L)], axis=1)
        Msub = Mg[:, :, cells]
        Xr = E.reshape(T - L + 1, L * N)
        W, *_ = np.linalg.lstsq(Msub.reshape(14, L * N).T, Xr.T, rcond=None)
        W = W.T
        name = f"animal{int(idx[a])}"
        out[f"name_{n}"] = name
        out[f"W_{n}"] = W
        out[f"Xlat_{n}"] = Xl
        print(f"{name}: cells={N}  Xlat={Xl.shape}  W={W.shape}")
        n += 1
    out["n_animals"] = n
    out["meta"] = np.array({"lattice_step": STEP, "window": L,
                            "context": 30, "num_comp": 14}, dtype=object)
    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
