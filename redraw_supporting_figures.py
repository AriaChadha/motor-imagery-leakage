"""redraw_supporting_figures.py - Figs 7 and 9 at print resolution from the frozen
dataset and outputs/pipeline_results.json, without rerunning the pipeline.
Fig. 7: Phase 3 (subject-referenced) gain per trial, recomputed with the same
amplification code (deterministic). Fig. 9: per-subject paired accuracies.
Figs 3, 4 and 6 come from check_erd.py, check_subject_erd.py, erd_accuracy_corr.py.
Usage: python redraw_supporting_figures.py
"""
import contextlib
import io
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
import amplification_03 as amp                                       # noqa: E402
from evaluation_07 import plot_amplification_dist, plot_per_subject_paired  # noqa: E402

fig_dir = os.path.join(ROOT, "outputs", "figures")
os.makedirs(fig_dir, exist_ok=True)
d = np.load(os.path.join(ROOT, "cache", "clean_all_400.npz"), allow_pickle=True)
data = {g: (d[f"{g}_X"], np.asarray(d[f"{g}_y"]), np.asarray(d[f"{g}_s"]))
        for g in ("healthy", "stroke")}
with contextlib.redirect_stdout(io.StringIO()):
    _, factors, _ = amp.apply_amplification(data, enabled=True, mode="subject")
f = np.asarray(factors["stroke"])
print(f"stroke: {int((f > 1).sum())} of {len(f)} trials amplified, "
      f"mean gain {f[f > 1].mean():.4f}")
print(plot_amplification_dist(factors, fig_dir))
res = json.load(open(os.path.join(ROOT, "outputs", "pipeline_results.json")))
print(plot_per_subject_paired(res["phase_results"], fig_dir))
