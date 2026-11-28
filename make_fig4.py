"""make_fig4.py - Fig. 4: per-subject laterality effect size, healthy reference,
stroke, and stroke split by side of paralysis (data/figshare_stroke/participants.tsv).
Laterality is computed exactly as in check_lesion.py / check_subject_erd.py.
Usage: python make_fig4.py   -> figures/fig4_laterality.png
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
from data_loader_01 import CANONICAL_CHANS                      # noqa: E402
from check_lesion import read_meta, subject_effects             # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})
i3, i4 = CANONICAL_CHANS.index("C3"), CANONICAL_CHANS.index("C4")
d = np.load(os.path.join(ROOT, "cache", "clean_all_400.npz"), allow_pickle=True)
per = {}
for g in ("healthy", "stroke"):
    per[g] = subject_effects(d[f"{g}_X"], np.asarray(d[f"{g}_y"]).astype(int),
                             np.asarray(d[f"{g}_s"]), i3, i4)
meta = read_meta()
side = {}
for sid, v in per["stroke"].items():
    k = meta.get(str(sid), {}).get("paralysis")
    if k:
        side.setdefault(k, []).append(v)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for a, g, c in ((ax[0], "healthy", "#2196F3"), (ax[1], "stroke", "#F44336")):
    v = np.array(list(per[g].values()))
    a.hist(v, bins=18, color=c, alpha=.85, edgecolor="white")
    a.axvline(v.mean(), color="darkgreen", ls="--", lw=1.4, label=f"mean {v.mean():+.2f}")
    a.set_title(f"{'Healthy reference' if g == 'healthy' else 'Stroke'} (n = {len(v)})")
    a.set_ylim(0, a.get_ylim()[1] * 1.15)
    a.legend(frameon=False, loc="upper right", handlelength=1.5)
for (k, vals), c in zip(sorted(side.items()), ("#F44336", "#FF9800")):
    ax[2].hist(vals, bins=12, alpha=.6, color=c, edgecolor="white",
               label=f"{k} paralysis (n = {len(vals)})")
ax[2].set_title("Stroke by side of paralysis")
ax[2].set_ylim(0, ax[2].get_ylim()[1] * 1.45)
ax[2].legend(loc="upper left", handlelength=1.2, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
for a in ax:
    a.axvline(0, color="k", lw=0.9)
    a.grid(axis="y", alpha=.3)
    a.set_xlabel("Laterality effect (Cohen's d)")
ax[0].set_ylabel("Subjects")
for a, letter in zip(ax, "abc"):
    a.text(-0.12, 1.06, letter, transform=a.transAxes, fontweight="bold", fontsize=10)
fig.tight_layout()
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
out = os.path.join(ROOT, "figures", "fig4_laterality.png")
fig.savefig(out, dpi=300)
print("sides:", {k: len(v) for k, v in side.items()}, "->", out)
