# Evaluation leakage from supervised spatial filtering in motor imagery decoding

Code for the manuscript of the same title (Chadha, J. Neural Eng., under revision).

Setup: `python -m pip install -r requirements.txt` (pinned; results were produced
with scikit-learn 1.8.0, MNE 1.11.0, pyriemann 0.12 - other versions can shift
values in the fourth decimal place).

**Reproduce everything:** `bash reproduce.sh` (one to two days on a laptop;
`PERMS=0 bash reproduce.sh` skips the permutation tests and takes a few hours).
It first runs `test_null_protocols.py`, which checks that the controlled
protocols score at chance on pure noise and that pre-split CSP does not.

| Script | Produces |
| --- | --- |
| `run_pipeline.py --ptp 400` | Tables 3-5, Figs 3-11, navigation, permutation test |
| `check_leakage.py`, `leakage_scope.py` | Table 1, Fig. 1 (trial counts, CSP config, label-free pipeline) |
| `leakage_real.py` | Table 2 |
| `riemann_baseline.py` | Table 4 (Riemannian pipeline) |
| `erd_accuracy_corr.py`, `laterality_splithalf.py` | Laterality-decodability correlation and its split-half check |
| `realdata_robustness.py`, `crosssubject_significance.py` | Repeated grouped CV, normalisation, re-centring, cross-subject permutation tests |
| `seed_variance.py` | Seed-to-seed variance of within-subject values and amplification effects |
| `compare_runs.py` | Supplementary Table S1 (frozen vs re-derived epochs) |
| `make_fig1.py`, `csp_patterns.py`, `redraw_figures.py` | Figures 1, 2, 5, 8, 10, 11 |
| `check_erd.py`, `make_fig4.py`, `erd_accuracy_corr.py`, `redraw_supporting_figures.py` | Figures 3, 4, 6, 7, 9 (300 dpi) |

Raw data: PhysioNet EEGMMIDB (doi:10.13026/C28G6P) and the stroke corpus
of Liu et al. (doi:10.1038/s41597-023-02787-8). The frozen preprocessed
dataset used for every reported value is archived on Zenodo: version 2.0, doi:10.5281/zenodo.24637183 (version 1, doi:10.5281/zenodo.22885171, is the original submission).
