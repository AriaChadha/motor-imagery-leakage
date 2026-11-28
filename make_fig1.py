"""make_fig1.py - redraw Fig. 1 with the new panel (c), entirely from outputs/leakage_scope.csv.

Run leakage_scope.py first (Steps 1-2 of RUN_REVISION.md). Nothing is computed
here; the figure only plots numbers your own runs produced.

  (a) within-subject regime, 38 trials (same as the submitted Fig. 1, left)
  (b) cross-subject regime, 38 trials (same as the submitted Fig. 1, right)
  (c) NEW: accuracy with CSP fitted before the split vs inside the fold, as a
      function of trials per subject, with the inflation labelled; the
      'project' and 'riemann' configurations at 38 trials are marked for
      comparison if they have been run.

Usage:  python make_fig1.py      -> figures/fig1_leakage.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
UNCTRL, CTRL = "#e15759", "#4e79a7"

df = pd.read_csv(os.path.join(ROOT, "outputs", "leakage_scope.csv"))
df = df.drop_duplicates(subset=["config", "trials_per_subject"], keep="last")   # latest run wins
paper = df[df.config == "paper"].sort_values("trials_per_subject")
ref = paper[paper.trials_per_subject == 38]
if ref.empty:
    raise SystemExit("no 'paper' row at 38 trials: run  python leakage_scope.py --config paper --trials 38")
ref = ref.iloc[0]
if ref.repeats != 20:
    print(f"!! the 38-trial row used {ref.repeats} repeats, not 20: rerun before making the final figure")

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7})
fig = plt.figure(figsize=(7.2, 6.4))                      # JNE page width; prints at about this size
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1], height_ratios=[1, 1], hspace=0.62, wspace=0.42)
axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1:]), fig.add_subplot(gs[1, 0:2])]
leg_ax = fig.add_subplot(gs[1, 2]); leg_ax.axis("off")

# ---- (a) within-subject
ax = axes[0]
m = [ref.within_out_mean, ref.within_in_mean]
s = [ref.within_out_sd, ref.within_in_sd]
bars = ax.bar(["before\nsplit", "inside\nfold"], m, yerr=s, capsize=4,
              color=[UNCTRL, CTRL], edgecolor="black", linewidth=0.6)
ax.axhline(0.5, color="black", ls=":", lw=1.3, zorder=0)
ax.set_xlim(-0.55, 2.05)
ax.text(2.0, 0.503, "chance\n0.50", va="bottom", ha="right", fontsize=7)
ax.annotate(f"+{(m[0] - 0.5) * 100:.1f} pp", xy=(0, m[0]), xytext=(0, m[0] + 0.03), ha="center",
            fontsize=8, fontweight="bold", color=UNCTRL)
ax.set_title("(a) Within-subject, 38 trials", fontweight="bold")
ax.set_ylabel("Accuracy")
ax.set_ylim(0.44, max(m) + 0.10)

# ---- (b) cross-subject
ax = axes[1]
keys = ["cross_out_strat", "cross_out_group", "cross_in_strat", "cross_in_group"]
labels = ["before split\npooled", "before split\ngrouped", "inside fold\npooled", "inside fold\ngrouped"]
m2 = [ref[k + "_mean"] for k in keys]
s2 = [ref[k + "_sd"] for k in keys]
bars2 = ax.bar(labels, m2, yerr=s2, capsize=4, color=[UNCTRL] * 3 + [CTRL], edgecolor="black", linewidth=0.6)
ctrl, base = ref.cross_in_group_mean, ref.baseline_mean
ax.axhline(ctrl, color=CTRL, lw=1.4, zorder=0)
ax.text(0.015, ctrl + 0.002, f"controlled protocol {ctrl:.3f}", transform=ax.get_yaxis_transform(),
        va="bottom", fontsize=7, color=CTRL, bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=6)
ax.axhline(base, color="darkgreen", ls="--", lw=1.2, zorder=0)
ax.text(0.985, base, f"majority-class ceiling {base:.3f}", transform=ax.get_yaxis_transform(),
        va="bottom", ha="right", fontsize=7, color="darkgreen")
for b, v, e in zip(bars2[:3], m2[:3], s2[:3]):
    ax.text(b.get_x() + b.get_width() / 2, v + e + 0.006, f"+{(v - ctrl) * 100:.1f} pp", ha="center",
            fontsize=8, fontweight="bold", color=UNCTRL)
ax.set_title("(b) Cross-subject, 38 trials",
             fontweight="bold")
ax.set_ylim(0.44, max(max(v + e for v, e in zip(m2, s2)), base) + 0.04)
ax.tick_params(axis="x", labelsize=7)

# ---- (c) trial-count dependence
ax = axes[2]
x = paper.trials_per_subject.values
ax.errorbar(x, paper.within_out_mean, yerr=paper.within_out_sd, color=UNCTRL, marker="o",
            capsize=3, label="CSP before split")
ax.errorbar(x, paper.within_in_mean, yerr=paper.within_in_sd, color=CTRL, marker="o",
            capsize=3, label="CSP inside fold")
for xi, row in zip(x, paper.itertuples()):
    ax.text(xi, row.within_out_mean + 0.03, f"+{(row.within_out_mean - 0.5) * 100:.1f}", ha="center",
            fontsize=7.5, fontweight="bold", color=UNCTRL)
other = {"project": ("s", "real-data CSP, 300 trees"), "riemann": ("D", "tangent space + LR")}
for cfg, (mk, lab) in other.items():
    r = df[(df.config == cfg) & (df.trials_per_subject == 38)]
    if not r.empty:
        r = r.iloc[0]
        ax.scatter([38, 38], [r.within_out_mean, r.within_in_mean], marker=mk, s=45,
                   facecolors="none", edgecolors=[UNCTRL, CTRL], zorder=5)
        ax.scatter([], [], marker=mk, facecolors="none", edgecolors="black",
                   label=f"{lab}, 38 trials: before split {r.within_out_mean:.3f}, inside fold {r.within_in_mean:.3f}")
ax.axhline(0.5, color="black", ls=":", lw=1.3, zorder=0)
ax.set_xscale("log", base=2)
ax.set_xticks(x)
ax.set_xticklabels([str(int(v)) for v in x])
ax.set_xlim(x.min() / 1.25, x.max() * 1.25)
ax.set_xlabel("Trials per subject (22 channels)")
ax.set_title("(c) Within-subject, by trials per subject (labels: pp above chance)", fontweight="bold")
ax.set_ylim(0.44, 1.04)
h, l = ax.get_legend_handles_labels()
leg_ax.legend(h, [s.replace(": before split", ":\nbefore split") for s in l], loc="center left", frameon=False,
              fontsize=7, borderaxespad=0)

for a in axes:
    a.grid(axis="y", alpha=0.25)
    a.set_axisbelow(True)
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
out = os.path.join(ROOT, "figures", "fig1_leakage.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("wrote", out)
