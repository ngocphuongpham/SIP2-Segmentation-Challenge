#!/usr/bin/env bash
# Reproduce our scores from the trained models, without retraining (~30 min).
# Needs: the TopBrain MRA data in imagesTr_topbrain_mr/ and labelsTr_topbrain_mr/,
# and our checkpoints/ folder (binary/fold0-4 and multiclass/fold0-4) in this folder.
set -euo pipefail
python prepare_data.py --images imagesTr_topbrain_mr --labels labelsTr_topbrain_mr --out data_h5
python make_configs.py --data data_h5 --out configs --tasks binary multiclass --iters 4000 --val-every 500 --patch 48 128 128 --num-workers 2
for task in binary multiclass; do
  for fold in 0 1 2 3 4; do
    predict3dunet --config configs/$task/test_fold$fold.yaml
  done
done
python evaluate.py --pred 'predictions/binary/fold*' --gt data_h5/labelled --out results/binary_all --binary
python evaluate.py --pred 'predictions/multiclass/fold*' --gt data_h5/labelled --out results/multiclass_all --no-cldice
