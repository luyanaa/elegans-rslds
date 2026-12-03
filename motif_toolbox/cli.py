"""Command-line entry point: ``motif-toolbox <command> [args...]``.

Each command maps 1:1 onto one package module and forwards the remaining
arguments to that module's ``main(argv)``; ``motif-toolbox <command>
--help`` prints the module's own options.  Modules are imported lazily so
that ``motif-toolbox --help`` works without numpy/torch installed and so
each run only pays the import cost of the code it uses.
"""
import argparse
import importlib
import sys

# command -> (module, one-line description)
COMMANDS = {
    # mainline 1: motif-space linearity study
    "e0":            ("linearity",  "E0 linearity of motif-space dynamics"),
    "followups":     ("followups",  "follow-ups: ridge/RBF heads, period diagnostics"),
    "driftrobust":   ("driftrobust","time-split drift-robustness check"),
    "plateau":       ("plateau",    "plateau search over candidate feature maps"),
    "export-bundle": ("export_bundle", "export TDE-RICA .mat to the bakeoff .npz bundle"),
    # 2A/2B: generative bake-off in occurrence space
    "bakeoff":       ("bakeoff",    "2A five-model bake-off (smoke | full)"),
    "freerun":       ("rslsd_freerun", "2B RSLSD-lite free-run for one sample"),
    "compare":       ("compare_tderica", "2B TDE-RICA metrics, gKDR-GMM vs RSLSD, one sample"),
    "evaluate":      ("evaluate_samples", "2B freerun + compare over all 24 samples"),
    "plot-freerun":  ("plot_freerun_results", "2B figures: raw trajectories, metric tables"),
    "plot-compare":  ("plot_compare_tderica", "2B figure: per-sample metric scatter"),
    # 2C: gKDR-GMM estimation study
    "gkdr-validate": ("validate_port", "2C validate numpy port vs shipped sample-1 model"),
    "gkdr-lab-a":    ("lab_a",      "lab A: KDR fitted-row-count ablation"),
    "gkdr-lab-b":    ("lab_b",      "lab B: refit all samples with more rows"),
    "gkdr-lab-c":    ("lab_c",      "lab C: conditional-family comparison"),
    "gkdr-lab-det":  ("lab_det",    "lab D: deterministic vs stochastic long free-run"),
    "gkdr-report":   ("report_numbers", "2C markdown tables for the estimation report"),
    "gkdr-figs":     ("figs",       "2C figures: family | rows | stab | modes"),
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    ap = argparse.ArgumentParser(
        prog="motif-toolbox",
        description="TDE-RICA motif-space dynamics toolbox "
                    "(C. elegans whole-brain calcium imaging).",
        epilog="Run `motif-toolbox <command> --help` for command options. "
               "External inputs (Drive .mat, cleandata, TDE-RICA library) "
               "are located via the ELEGANS_* environment variables; "
               "see motif_toolbox/paths.py.")
    ap.add_argument("command", nargs="?", choices=sorted(COMMANDS),
                    metavar="command",
                    help="sub-command to run (see list below)")
    ap.add_argument("args", nargs=argparse.REMAINDER,
                    metavar="...",
                    help="arguments forwarded to the sub-command")
    a = ap.parse_args(argv)
    if a.command is None:
        ap.print_help()
        return 0
    module = importlib.import_module("." + COMMANDS[a.command][0],
                                     package="motif_toolbox")
    rc = module.main(a.args)
    return 0 if rc is None else rc


if __name__ == "__main__":
    sys.exit(main())
