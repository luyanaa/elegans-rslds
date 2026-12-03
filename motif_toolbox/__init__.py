"""motif_toolbox: TDE-RICA motif-space dynamics toolbox for C. elegans
whole-brain calcium imaging.

Modules (flat, one per experiment script):
  paths                central path resolution + env overrides
  metrics              distributional/dynamics metric suite (m_*, metric_report)
  datasets             delayembed / motif projection helpers
  linearity            E0: linearity of dynamics in motif space (主线1)
  followups            F1/F2 follow-up analyses on motif space (主线1)
  driftrobust          F3 drift-robust time-split scoring (主线1)
  plateau              plateau search over predictor variants (主线1)
  export_bundle        bundle the Drive .mat into data/bakeoff_data.npz (2A)
  bakeoff              generative-model bake-off in occurrence space (2A)
  rslsd_freerun        rSLDS free-run on the raw target-cell lattice (2B)
  compare_tderica      gKDR vs rSLDS scored with the tderica suite (2B)
  evaluate_samples     many-sample evaluation + aggregate (2B)
  plot_freerun_results plots for the 2B freerun bake-off
  plot_compare_tderica plots for compare_tderica aggregates
  gkdr                 gKDR-GMM port: load/fit/freerun/metrics (2C)
  kdr                  kernel dimension reduction (gKDR core, numpy port)
  validate_port        numerical validation of the Octave gKDR port (2C)
  lab_a/lab_b/lab_c/lab_det   gKDR estimation experiments (2C)
  report_numbers       canonical numbers for the gKDR report (2C)
  figs                 figures for the gKDR report (2C)
  cli                  ``motif-toolbox`` entry point (all mains)

Heavy/import-fragile modules (compare_tderica needs the external
``tderica`` library on Google Drive) are imported lazily; importing
``motif_toolbox`` itself only pulls numpy-based modules.
"""
__version__ = "0.1.0"

from . import paths, metrics, datasets
from .metrics import (m_corr_mse, m_std_ratio, m_tail_decay, m_wasserstein,
                      m_kl, m_kernel_transition, m_range_overlap,
                      metric_report)
from .datasets import delayembed, project

__all__ = [
    "paths", "metrics", "datasets",
    "delayembed", "project", "metric_report",
    "m_corr_mse", "m_std_ratio", "m_tail_decay", "m_wasserstein",
    "m_kl", "m_kernel_transition", "m_range_overlap",
]
