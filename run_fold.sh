#!/usr/bin/env bash
# Step 3 of the pipeline: train, predict and evaluate ONE fold of ONE model.
#
# Usage:  bash run_fold.sh binary 0        (vessel vs background, fold 0)
#         bash run_fold.sh multiclass 3    (42 vessel classes, fold 3)
#
# Needs the configs written by make_configs.py. Training takes ~70 min per fold on a laptop GPU
# (4,000 iterations); the best model is saved as checkpoints/<task>/fold<k>/best_checkpoint.pytorch.
set -euo pipefail              # stop at the first error
TASK=${1:?task: binary or multiclass}
FOLD=${2:?fold number 0-4}

# 1. train on the other 4 folds (validation on this fold picks the best checkpoint)
train3dunet   --config configs/$TASK/train_fold$FOLD.yaml

# 2. predict the test patients of this fold with the best checkpoint
predict3dunet --config configs/$TASK/test_fold$FOLD.yaml

# 3. score the predictions (the binary model has no per-vessel scores)
EXTRA=""
[ "$TASK" = "binary" ] && EXTRA="--binary"
python evaluate.py --pred predictions/$TASK/fold$FOLD --gt data_h5/labelled \
       --out results/${TASK}_fold$FOLD $EXTRA
