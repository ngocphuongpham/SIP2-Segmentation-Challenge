#!/usr/bin/env bash
# Train, predict and evaluate one fold of one task.
# Usage: bash run_fold.sh binary 0      or      bash run_fold.sh multiclass 0
set -euo pipefail
TASK=${1:?task: binary or multiclass}
FOLD=${2:?fold number 0-4}

train3dunet   --config configs/$TASK/train_fold$FOLD.yaml
predict3dunet --config configs/$TASK/test_fold$FOLD.yaml

EXTRA=""
[ "$TASK" = "binary" ] && EXTRA="--binary"
python evaluate.py --pred predictions/$TASK/fold$FOLD --gt data_h5/labelled \
       --out results/${TASK}_fold$FOLD $EXTRA
