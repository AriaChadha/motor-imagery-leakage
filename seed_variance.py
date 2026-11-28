"""seed_variance.py - how much do the headline within-subject numbers move with the
random seed alone, and is the frozen-vs-re-derived difference larger than that?

For each dataset (cache) and each seed, runs the paper's CSP + RF within-subject
evaluation (classifier_rf_04._within_subject, identical code) on:
  healthy Phase 1, stroke Phase 1, stroke Phase 2 (population-referenced gain),
  stroke Phase 3 (subject-referenced gain).
The seed sets both the fold assignment and the Random Forest, exactly as in
run_pipeline.py. Cross-subject seed variance is already reported by
realdata_robustness.py (10 repeated grouped fold assignments).

Usage:
  python seed_variance.py --cache frozen=cache/clean_all_400.npz \
      --cache rederived="../eeg_wheelchair rederived/cache/clean_all_400.npz"
  python seed_variance.py --quick        # 2 seeds, stroke only: smoke test

Writes outputs/seed_variance_subjects.csv (one row per tag, group, phase, seed,
subject; resumable: finished tag/group/phase/seed combinations are skipped) and
outputs/seed_variance_summary.csv, and prints the comparison.
"""
import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from sklearn.preprocessing import LabelEncoder                       # noqa: E402
from classifier_rf_04 import (_within_subject, bandpass_filter,      # noqa: E402
                              scale_invariant_features, SFREQ)
import amplification_03 as amp                                       # noqa: E402

OUT = os.path.join(ROOT, "outputs")
SUBJ_CSV = os.path.join(OUT, "seed_variance_subjects.csv")
SUMM_CSV = os.path.join(OUT, "seed_variance_summary.csv")
PHASES = [("Phase1", False, None), ("Phase2", True, "population"),
          ("Phase3", True, "subject")]


def load(path):
    d = np.load(path, allow_pickle=True)
    return {g: (d[f"{g}_X"], np.asarray(d[f"{g}_y"]), np.asarray(d[f"{g}_s"]))
            for g in ("healthy", "stroke")}


def phase_data(data, enabled, mode):
    """Same function run_pipeline.py uses; its prints are silenced."""
    if not enabled:
        return data
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        out, _, _ = amp.apply_amplification(data, enabled=True, mode=mode)
    return out


def features(X, y):
    y = LabelEncoder().fit_transform(y)
    Si, _ = scale_invariant_features(X, SFREQ)
    Xb = bandpass_filter(X, SFREQ, 8.0, 30.0)
    return Si, Xb, y


def done_keys():
    if not os.path.exists(SUBJ_CSV):
        return set()
    d = pd.read_csv(SUBJ_CSV, dtype={"subject": str})
    return set(zip(d.tag, d.group, d.phase, d.seed))


def run(caches, seeds, groups):
    os.makedirs(OUT, exist_ok=True)
    have = done_keys()
    for tag, path in caches:
        print(f"\n=== {tag}: {path}", flush=True)
        data = load(path)
        for ph, enabled, mode in PHASES:
            dph = phase_data(data, enabled, mode)
            for g in groups:
                if g == "healthy" and ph != "Phase1":
                    continue          # healthy trials are never amplified
                X, y, s = dph[g]
                Si, Xb, yy = features(X, y)
                for seed in seeds:
                    if (tag, g, ph, seed) in have:
                        continue
                    t0 = time.time()
                    m, _, per = _within_subject(Si, Xb, yy, s, seed)
                    rows = pd.DataFrame({"tag": tag, "group": g, "phase": ph,
                                         "seed": seed, "subject": list(per),
                                         "acc": list(per.values())})
                    rows.to_csv(SUBJ_CSV, mode="a", index=False,
                                header=not os.path.exists(SUBJ_CSV))
                    print(f"  {g:7s} {ph}  seed {seed}  within {m:.4f}  "
                          f"({time.time() - t0:.0f} s)", flush=True)


def summarize():
    d = pd.read_csv(SUBJ_CSV, dtype={"subject": str})
    rows = []
    for (tag, g, ph), q in d.groupby(["tag", "group", "phase"]):
        per_seed = q.groupby("seed").acc.mean()
        rows.append({"tag": tag, "quantity": f"within-subject, {g}, {ph}",
                     "n_seeds": len(per_seed), "mean": per_seed.mean(),
                     "sd_over_seeds": per_seed.std(ddof=1),
                     "min": per_seed.min(), "max": per_seed.max(),
                     "seed42": per_seed.get(42, np.nan)})
    # amplification effect, stroke: paired by subject within each seed
    for tag, q in d[d.group == "stroke"].groupby("tag"):
        w = q.pivot_table(index=["seed", "subject"], columns="phase", values="acc")
        for ph in ("Phase2", "Phase3"):
            if ph not in w or "Phase1" not in w:
                continue
            diff = (w[ph] - w["Phase1"]).dropna() * 100
            eff = diff.groupby(level="seed").mean()
            pv = diff.groupby(level="seed").apply(
                lambda v: stats.ttest_1samp(v, 0).pvalue)
            # robust estimate: average each subject over seeds, then test once
            subj = diff.groupby(level="subject").mean()
            t = stats.ttest_1samp(subj, 0)
            wil = stats.wilcoxon(subj).pvalue if len(subj) > 5 else np.nan
            rows.append({"tag": tag, "quantity": f"amplification effect (pp), stroke, {ph}",
                         "n_seeds": len(eff), "mean": eff.mean(),
                         "sd_over_seeds": eff.std(ddof=1), "min": eff.min(),
                         "max": eff.max(), "seed42": eff.get(42, np.nan),
                         "seeds_p<0.05": int((pv < 0.05).sum()),
                         "seed_avg_effect_pp": subj.mean(),
                         "seed_avg_p_t": t.pvalue, "seed_avg_p_wilcoxon": wil})
    s = pd.DataFrame(rows)
    s.to_csv(SUMM_CSV, index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\n" + s.round(4).to_string(index=False))

    tags = list(s.tag.unique())
    if len(tags) == 2:
        a, b = tags
        print(f"\n--- {b} minus {a}, against seed-to-seed SD ---")
        for qn, q in s.groupby("quantity"):
            if set(q.tag) != {a, b}:
                continue
            ma = q[q.tag == a]["mean"].iloc[0]
            mb = q[q.tag == b]["mean"].iloc[0]
            sd = q["sd_over_seeds"].max()
            k = 100 if "within" in qn else 1
            print(f"  {qn:45s} diff {k * (mb - ma):+6.2f} pp   seed SD "
                  f"{k * sd:5.2f} pp   ratio {abs(mb - ma) / sd if sd else float('nan'):4.2f}")
    print(f"\nwrote {SUMM_CSV}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", action="append", default=None,
                    help="tag=path; repeat for each dataset")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--start", type=int, default=42)
    ap.add_argument("--groups", nargs="+", default=["stroke", "healthy"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    caches = [tuple(c.split("=", 1)) for c in
              (a.cache or [f"frozen={os.path.join(ROOT, 'cache', 'clean_all_400.npz')}"])]
    seeds = list(range(a.start, a.start + (2 if a.quick else a.seeds)))
    groups = ["stroke"] if a.quick else a.groups
    if not a.summary_only:
        run(caches, seeds, groups)
    summarize()


if __name__ == "__main__":
    main()
