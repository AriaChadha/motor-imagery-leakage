"""laterality_splithalf.py - is the laterality-decodability correlation (Section 3.3,
Fig. 6) an artefact of computing both quantities on the same trials?

For each of N random splits, every stroke subject's trials are divided into two
class-stratified halves A and B. Laterality (Cohen's d of the C4-vs-C3 mu-power
index, as in erd_accuracy_corr.py) and CSP + RF within-subject accuracy (as in
classifier_rf_04, same code) are computed on each half separately. Then:

  cross-half  rho(lat_A, acc_B) and rho(lat_B, acc_A)  - no shared trials
  same-half   rho(lat_A, acc_A) and rho(lat_B, acc_B)  - shared trials, same n

If shared trials drove the association, cross-half rho would fall well below
same-half rho. Both are attenuated relative to the full-data rho (0.38) because
each half has half the trials; the comparison that matters is cross vs same.

Usage: python laterality_splithalf.py [--splits 20] [--cache cache/clean_all_400.npz]
Writes outputs/laterality_splithalf.csv and .json.
"""
import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import welch
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_loader_01 import CANONICAL_CHANS                           # noqa: E402
from classifier_rf_04 import (_within_subject, bandpass_filter,      # noqa: E402
                              scale_invariant_features, SFREQ)

MU = (8.0, 13.0)
I3, I4 = CANONICAL_CHANS.index("C3"), CANONICAL_CHANS.index("C4")


def lat_index(X):
    f, p = welch(X.astype(np.float64), fs=SFREQ,
                 nperseg=min(X.shape[-1], int(SFREQ)), axis=-1)
    P = np.log(p[..., (f >= MU[0]) & (f <= MU[1])].mean(-1) + 1e-20)
    return (P[:, I4] - P[:, I3]) / (np.abs(P[:, I4]) + np.abs(P[:, I3]) + 1e-12)


def dz(a, b):
    if len(a) < 3 or len(b) < 3:
        return np.nan
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                 / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / (sp + 1e-12))


def half_masks(y, s, seed):
    """Class-stratified 50/50 split inside every subject."""
    A = np.zeros(len(y), bool)
    for sid in np.unique(s):
        idx = np.where(s == sid)[0]
        if len(np.unique(y[idx])) < 2 or np.bincount(y[idx]).min() < 2:
            continue
        tr, _ = next(StratifiedKFold(2, shuffle=True, random_state=seed)
                     .split(idx, y[idx]))
        A[idx[tr]] = True
    return A, ~A


def lat_per_subject(LI, y, s, m):
    out = {}
    for sid in np.unique(s[m]):
        k = m & (s == sid)
        v = dz(LI[k & (y == 1)], LI[k & (y == 0)])
        if np.isfinite(v):
            out[str(sid)] = v
    return out


def rho(lat, acc):
    ids = sorted(set(lat) & set(acc))
    r, p = stats.spearmanr([lat[i] for i in ids], [acc[i] for i in ids])
    return float(r), float(p), len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--start", type=int, default=1000)
    ap.add_argument("--cache", default=os.path.join(ROOT, "cache", "clean_all_400.npz"))
    a = ap.parse_args()

    d = np.load(a.cache, allow_pickle=True)
    X = d["stroke_X"]
    y = np.asarray(d["stroke_y"]).astype(int)
    s = np.asarray(d["stroke_s"])
    y = (y == y.max()).astype(int)            # same coding as erd_accuracy_corr.py
    LI = lat_index(X)
    Si, _ = scale_invariant_features(X, SFREQ)
    Xb = bandpass_filter(X, SFREQ, 8.0, 30.0)

    full_lat = lat_per_subject(LI, y, s, np.ones(len(y), bool))
    print(f"stroke: {len(y)} trials, {len(np.unique(s))} subjects; "
          f"laterality on all trials for {len(full_lat)}", flush=True)
    _, _, full_acc = _within_subject(Si, Xb, y, s, 42)
    r0, p0, n0 = rho(full_lat, full_acc)
    print(f"full data, seed 42 (should match erd_accuracy_corr.py): "
          f"rho {r0:+.3f}  p {p0:.4f}  n {n0}", flush=True)

    rows = []
    for k in range(a.splits):
        seed = a.start + k
        t0 = time.time()
        A, B = half_masks(y, s, seed)
        lat = {"A": lat_per_subject(LI, y, s, A), "B": lat_per_subject(LI, y, s, B)}
        acc = {}
        for h, m in (("A", A), ("B", B)):
            _, _, acc[h] = _within_subject(Si[m], Xb[m], y[m], s[m], seed)
        for kind, pairs in (("cross", (("A", "B"), ("B", "A"))),
                            ("same", (("A", "A"), ("B", "B")))):
            for lh, ah in pairs:
                r, p, n = rho(lat[lh], acc[ah])
                rows.append({"split": k, "seed": seed, "kind": kind,
                             "lat_half": lh, "acc_half": ah, "rho": r, "p": p, "n": n})
        cr = np.mean([r["rho"] for r in rows[-4:-2]])
        sr = np.mean([r["rho"] for r in rows[-2:]])
        print(f"  split {k + 1:2d}/{a.splits}  cross rho {cr:+.3f}  same rho {sr:+.3f}  "
              f"({time.time() - t0:.0f} s)", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
    df.to_csv(os.path.join(ROOT, "outputs", "laterality_splithalf.csv"), index=False)

    # one value per split and kind (mean of the two directions), so splits are the unit
    per = df.groupby(["split", "kind"]).rho.mean().unstack()
    summ = {}
    for kind in ("cross", "same"):
        v = per[kind]
        summ[kind] = {"median_rho": float(v.median()), "mean_rho": float(v.mean()),
                      "q05": float(v.quantile(0.05)), "q95": float(v.quantile(0.95)),
                      "frac_rho_gt0": float((v > 0).mean()),
                      "frac_p_lt_0.05": float((df[df.kind == kind].p < 0.05).mean())}
    gap = per["same"] - per["cross"]
    summ["same_minus_cross"] = {"median": float(gap.median()),
                                "q05": float(gap.quantile(0.05)),
                                "q95": float(gap.quantile(0.95))}
    summ["n_splits"] = a.splits
    summ["full_data_rho"] = {"rho": r0, "p": p0, "n": n0}
    json.dump(summ, open(os.path.join(ROOT, "outputs", "laterality_splithalf.json"), "w"),
              indent=2)

    print("\nSpearman rho between laterality and within-subject accuracy, half-data:")
    for kind in ("cross", "same"):
        q = summ[kind]
        print(f"  {kind:5s}-half  median {q['median_rho']:+.3f}  "
              f"[5-95%: {q['q05']:+.3f}, {q['q95']:+.3f}]  rho>0 in "
              f"{100 * q['frac_rho_gt0']:.0f}% of splits, p<0.05 in "
              f"{100 * q['frac_p_lt_0.05']:.0f}% of tests")
    g = summ["same_minus_cross"]
    print(f"  same minus cross: median {g['median']:+.3f}  [{g['q05']:+.3f}, {g['q95']:+.3f}]")
    print("wrote outputs/laterality_splithalf.csv / .json")


if __name__ == "__main__":
    main()
