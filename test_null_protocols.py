"""test_null_protocols.py - sanity test run by reproduce.sh before anything else.

On pure noise with balanced random labels, the leakage-controlled protocols used
for every reported number must score at chance, and the leaky protocol must not.
If the first check fails, the evaluation code is leaking; if the second fails,
the leakage experiment cannot detect leakage. Plain asserts, no test framework.

Run: python test_null_protocols.py      (about 1-2 minutes)
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
import classifier_rf_04 as rf                                       # noqa: E402

rf.N_TREES = 100                      # protocol check, not a benchmark
N_SUBJ, N_TRIALS, N_CH, N_T, SEED = 12, 30, 22, 200, 7
TOL = 0.07                            # |acc - 0.5| allowed for "chance"


def noise():
    rng = np.random.default_rng(SEED)
    X = rng.standard_normal((N_SUBJ * N_TRIALS, N_CH, N_T))
    y = np.concatenate([rng.permutation(np.repeat([0, 1], N_TRIALS // 2))
                        for _ in range(N_SUBJ)])
    s = np.repeat(np.arange(N_SUBJ), N_TRIALS)
    return X, y, s


def leaky_within(Si, Xb, y, s):
    """CSP fitted on all of a subject's trials, then cross-validated: the error."""
    per = []
    for sid in np.unique(s):
        m = s == sid
        W = rf.fit_csp(Xb[m], y[m])
        F = np.hstack([Si[m], rf.apply_csp(Xb[m], W)])
        acc = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(F, y[m]):
            acc.append(rf._make_rf(SEED).fit(F[tr], y[m][tr]).score(F[te], y[m][te]))
        per.append(np.mean(acc))
    return float(np.mean(per))


def main():
    X, y, s = noise()
    Si, _ = rf.scale_invariant_features(X, rf.SFREQ)
    Xb = rf.bandpass_filter(X, rf.SFREQ, 8.0, 30.0)

    w, _, _ = rf._within_subject(Si, Xb, y, s, SEED)
    c, _, _ = rf._cross_subject(Si, Xb, y, s, SEED)
    lk = leaky_within(Si, Xb, y, s)
    print(f"within-subject, CSP in fold : {w:.3f}   (expect 0.50 +/- {TOL})")
    print(f"cross-subject, grouped folds: {c:.3f}   (expect 0.50 +/- {TOL})")
    print(f"within-subject, CSP pre-split: {lk:.3f}   (expect clearly above 0.50)")

    assert abs(w - 0.5) < TOL, "controlled within-subject protocol is above chance on noise"
    assert abs(c - 0.5) < TOL, "controlled cross-subject protocol is above chance on noise"
    assert lk > 0.5 + 2 * TOL, "pre-split CSP did not inflate accuracy; leakage check is blind"
    print("PASS")


if __name__ == "__main__":
    main()
