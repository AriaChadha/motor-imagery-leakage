"""compare_runs.py - Supplementary Table S1: every headline number on the frozen
dataset vs. re-derived epochs (Reviewer 2: "report this sensitivity for all
headline numbers, state clearly which values come from the frozen dataset").

Usage:
  python compare_runs.py <frozen project folder> <re-derived project folder>
e.g.
  python compare_runs.py . "../eeg_wheelchair rederived"

Reads each folder's outputs/ and writes outputs/table_S1_epoch_sensitivity.csv
in the FIRST folder. Missing files are reported, not guessed.
"""
import json
import os
import sys

import pandas as pd


def j(folder, name):
    p = os.path.join(folder, "outputs", name)
    return json.load(open(p)) if os.path.exists(p) else None


def c(folder, name):
    p = os.path.join(folder, "outputs", name)
    return pd.read_csv(p) if os.path.exists(p) else None


def collect(folder):
    v = {}
    r = j(folder, "pipeline_results.json")
    if r:
        for g in ("healthy", "stroke"):
            p1 = r["phase_results"]["Phase1"][g]
            v[f"CSP+RF within-subject, {g}"] = p1["within_subject"]["mean"]
            v[f"CSP+RF cross-subject (fixed folds), {g}"] = p1["cross_subject"]["mean"]
    s = j(folder, "statistics.json")
    if s:
        for ph in ("Phase2", "Phase3"):
            v[f"Amplification change, stroke, {ph} (pp)"] = s[f"{ph}|stroke"]["mean_change_pp"]
            v[f"Amplification paired-t p, stroke, {ph}"] = s[f"{ph}|stroke"]["p_paired_t"]
    e = j(folder, "erd_accuracy.json")
    if e:
        v["Laterality-accuracy Spearman rho, stroke"] = e["spearman_rho"]
        v["Laterality-accuracy Spearman p, stroke"] = e["spearman_p"]
    p = j(folder, "permutation_stroke.json")
    if not p and r and r.get("permutation", {}).get("stroke"):
        p = r["permutation"]["stroke"]          # written by run_pipeline.py --permutation
    if p and "observed" in p and "p" in p:
        v["Permutation test: observed within-subject, stroke"] = p["observed"]
        v["Permutation test: p, stroke"] = p["p"]
    lk = c(folder, "leakage_real.csv")
    if lk is not None:
        for _, row in lk.iterrows():
            v[f"Real-data within-subject inflation, {row['group']} (pp)"] = row["within_inflation_pp"]
    rm = c(folder, "riemann_results.csv")
    if rm is not None:
        for _, row in rm.iterrows():
            v[f"Riemann+LR within-subject, {row['group']}"] = row["within_mean"]
            v[f"Riemann+LR cross-subject (fixed folds), {row['group']}"] = row["cross_mean"]
    for tag in ("frozen", "rederived"):
        rb = c(folder, f"robustness_{tag}.csv")
        if rb is None:
            continue
        sel = rb[(rb.regime == "cross") & (rb.protocol == "grouped_inside_fold")]
        for _, row in sel.iterrows():
            v[f"{row['pipeline']} cross-subject, repeated grouped CV, norm={row['norm']}, {row['group']}"] = row["mean"]
    return v


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a, b = sys.argv[1], sys.argv[2]
    va, vb = collect(a), collect(b)
    keys = list(dict.fromkeys(list(va) + list(vb)))
    rows = []
    for k in keys:
        fa, fb = va.get(k), vb.get(k)
        diff = (fb - fa) if (fa is not None and fb is not None) else None
        is_accuracy = ("within-subject" in k or "cross-subject" in k) and "(pp)" not in k
        diff_pp = diff * 100 if (diff is not None and is_accuracy) else None
        rows.append(dict(quantity=k, frozen=fa, rederived=fb, difference=diff,
                         difference_pp=diff_pp))
        print(f"{k:75s} {fa if fa is None else round(fa, 4)!s:>8}  {fb if fb is None else round(fb, 4)!s:>8}"
              + ("" if diff is None else f"  {diff:+.4f}"))
    missing = [k for k in keys if va.get(k) is None or vb.get(k) is None]
    if missing:
        print("\nmissing in one folder (run that analysis there first):")
        for k in missing:
            print("  -", k)
    out = os.path.join(a, "outputs", "table_S1_epoch_sensitivity.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
