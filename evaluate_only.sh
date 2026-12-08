#!/usr/bin/env bash
# Reproduce our scores from the trained models in checkpoints/, WITHOUT retraining (~30 min).
#
# Needs, in this folder:
#   imagesTr_topbrain_mr/, labelsTr_topbrain_mr/   the TopBrain 2025 MRA training data
#   checkpoints/                                   our 10 trained models (included in the repo)
# and the Python environment described in README.md.
#
# Usage:  bash evaluate_only.sh
set -euo pipefail              # stop at the first error

# 1. convert the data and recreate the same 5 folds (fixed seed)
python prepare_data.py --images imagesTr_topbrain_mr --labels labelsTr_topbrain_mr --out data_h5

# 2. write the configs with the settings we used (paths are machine-specific, so they are regenerated)
python make_configs.py --data data_h5 --out configs --tasks binary multiclass \
       --iters 4000 --val-every 500 --patch 48 128 128 --num-workers 2

# 3. predict the test patients of every fold with both trained models
for task in binary multiclass; do
  for fold in 0 1 2 3 4; do
    predict3dunet --config configs/$task/test_fold$fold.yaml
  done
done

# 4. scores over all 25 patients
python evaluate.py --pred 'predictions/binary/fold*' --gt data_h5/labelled --out results/binary_all --binary
python evaluate.py --pred 'predictions/multiclass/fold*' --gt data_h5/labelled --out results/multiclass_all --no-cldice
