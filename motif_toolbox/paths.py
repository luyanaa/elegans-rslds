"""Central path resolution for motif_toolbox.

Every data/result location in the package resolves through this module.
Each path can be overridden with an environment variable; defaults point
at the in-repo ``data/`` and ``results/`` trees for repo-local artifacts
and at the original Google Drive locations for the external inputs, so
historic behaviour is unchanged when no variables are set.

Environment overrides:
  ELEGANS_ROOT       repository root (default: parent of this package)
  ELEGANS_DATA       data directory            (default: ROOT/data)
  ELEGANS_RESULTS    results directory         (default: ROOT/results)
  ELEGANS_MAT        TDE-RICA motif .mat       (Drive default below)
  ELEGANS_CLEAN_DIR  cleandata_smoothened2 dir (Drive default below)
  ELEGANS_TDERICA    TDE-RICA python library   (Drive default below)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DRIVE = Path("/Users/yanlu/Library/CloudStorage/"
             "GoogleDrive-arkw.hideki@gmail.com/マイドライブ")


def _env_path(name, default):
    v = os.environ.get(name)
    return Path(v).expanduser() if v else Path(default)


def root():
    return _env_path("ELEGANS_ROOT", ROOT)


def data_dir():
    return _env_path("ELEGANS_DATA", root() / "data")


def results_dir(sub=None):
    p = _env_path("ELEGANS_RESULTS", root() / "results")
    return p / sub if sub else p


def gkdr_work():
    return data_dir() / "gkdr_work"


def bakeoff_data():
    return data_dir() / "bakeoff_data.npz"


def motif_mat():
    """The paper's TDE-RICA expansion .mat (comp + coeffEmbed2, 157 MB)."""
    return _env_path("ELEGANS_MAT",
                     DRIVE / "test20220308_tderica_expansion_visualize_"
                             "results_2_captured_comp_and_coeff.mat")


def clean_dir():
    """cleandata_smoothened2: per-sample <id>_ratio.csv cell traces."""
    return _env_path("ELEGANS_CLEAN_DIR", DRIVE / "cleandata_smoothened2")


def tderica():
    """The TDE-RICA python library checkout (provides ``tderica`` module)."""
    return _env_path("ELEGANS_TDERICA", DRIVE / "TDE-RICA")


def require_tderica():
    """Make the external ``tderica`` library importable.

    Inserts its directory into sys.path (idempotent) and raises with a
    clear message if it is missing.
    """
    p = str(tderica())
    if p not in sys.path:
        sys.path.insert(0, p)
    import importlib
    try:
        importlib.import_module("tderica")
    except ImportError as e:
        raise ImportError(
            f"tderica library not found at {p}; "
            f"set ELEGANS_TDERICA to its checkout directory") from e
    return p
