#!/usr/bin/env bash
# reproduce.sh - regenerate every table, figure and supplementary value from
# the frozen dataset (cache/clean_all_400.npz, archived on Zenodo).
#
#   python -m pip install -r requirements.txt      # pinned versions, once
#   bash reproduce.sh                               # everything (about 1-2 days on a laptop)
#   PERMS=0 bash reproduce.sh                       # skip the 200-shuffle permutation tests (hours)
#
# Each step logs to logs/<step>.txt. The script stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")"

PERMS="${PERMS:-200}"
export PYTHONUNBUFFERED=1                                   # progress reaches the logs as it happens
export PYTHONWARNINGS="ignore::UserWarning,ignore::DeprecationWarning"   # keeps logs readable
mkdir -p logs outputs figures

step() {
  local name="$1"; shift
  local t0=$SECONDS
  echo "[$(date +%H:%M:%S)] $name ..."
  if ! "$@" > "logs/$name.txt" 2>&1; then
    echo "  FAILED - see logs/$name.txt"; tail -20 "logs/$name.txt"; exit 1
  fi
  echo "  done in $(( (SECONDS - t0) / 60 )) min"
}

[ -f cache/clean_all_400.npz ] || { echo "cache/clean_all_400.npz missing: download it from Zenodo (see README)"; exit 1; }
python -c "import sklearn, mne, pyriemann; assert sklearn.__version__ == '1.8.0', sklearn.__version__" \
  || { echo "install the pinned environment first: python -m pip install -r requirements.txt"; exit 1; }

step 00_test_null_protocols   python test_null_protocols.py
# Tables 3-5, Figs 3-11, navigation; permutation test of within-subject accuracy
if [ "$PERMS" -gt 0 ]; then
  step 01_pipeline            python run_pipeline.py --ptp 400 --ablation --permutation "$PERMS"
else
  step 01_pipeline            python run_pipeline.py --ptp 400 --ablation
fi
# Table 1 and Fig. 1: synthetic leakage, trial counts, real-data CSP config, label-free pipeline
step 02_leakage_synthetic     python check_leakage.py
step 03_scope_paper           python leakage_scope.py --config paper   --trials 20 38 80 160
step 04_scope_project         python leakage_scope.py --config project --trials 38
step 05_scope_riemann         python leakage_scope.py --config riemann --trials 38
# Table 2 and Table 4: leakage and the Riemannian pipeline on the real corpora
step 06_leakage_real          python leakage_real.py
step 07_riemann               python riemann_baseline.py
# Section 3.3: laterality vs decodability, and its split-half check
step 08_laterality            python erd_accuracy_corr.py
step 09_laterality_splithalf  python laterality_splithalf.py
# Section 2.9: repeated grouped CV, normalisation, re-centring; cross-subject permutation tests
step 10_robustness            python realdata_robustness.py --tag frozen
if [ "$PERMS" -gt 0 ]; then
  step 11_cross_significance  python crosssubject_significance.py --perms "$PERMS"
fi
# Supplementary: seed-to-seed variance of the within-subject values and amplification effects
step 12_seed_variance         python seed_variance.py
# Figures drawn from the saved outputs
step 13_fig1                  python make_fig1.py
step 14_fig2_csp_patterns     python csp_patterns.py
step 15_redraw_figures        python redraw_figures.py
step 16_onset_latency         python onset_range.py
step 17_fig3                  python check_erd.py
step 18_fig4                  python make_fig4.py
step 19_figs7_9               python redraw_supporting_figures.py

cp logs/02_leakage_synthetic.txt outputs/leakage_synthetic.txt
echo "All steps finished. Tables: outputs/*.csv, *.json   Figures: figures/, outputs/figures/"
echo "Epoch-sensitivity table (Supplementary Table S1): re-derive the epochs in a copy of this folder"
echo "(python run_pipeline.py --ptp 400 --no-cache, then steps 06-10 there) and run"
echo "  python compare_runs.py . <that folder>"
