# SIP2-Segmentation-Challenge

Brain-vessel segmentation in 3D MRA scans with a 3D U-Net, on the
[TopBrain 2025](https://topbrain2025.grand-challenge.org) challenge data.
Image Processing (SIP2) project, INSA Lyon, 2026.

We train two models with [pytorch-3dunet](https://github.com/wolny/pytorch-3dunet):

- **binary**: vessel vs background
- **42-class**: every voxel labelled as one of the 42 named TopBrain MRA vessels (or background)

Both are evaluated with 5-fold cross-validation on the 25 labelled MRA scans, so every patient
is tested by a model that never saw it during training.

## Results (25 patients, 5-fold cross-validation, 4,000 training iterations per fold)

| Model | Dice (all vessels merged) | clDice | Betti-0 error | Mean Dice over the 42 classes |
|---|---|---|---|---|
| Binary U-Net | **0.70 ± 0.10** | 0.59 ± 0.08 | 444 ± 167 | – |
| 42-class U-Net | 0.60 ± 0.08 | – | 1,139 ± 336 | 0.01 |

The 42-class model finds vessels but names only the largest ones (ICA, M2): with this short
training it collapses onto a few frequent classes. Per-patient and per-vessel scores are in
`results/`.

## Reproducing our results (no retraining, ~30 minutes)

The 10 trained models are included in `checkpoints/`, so the scores above can be reproduced
without training.

1. **Get the code and set up Python** (3.11 or newer):

   ```bash
   git clone https://github.com/ngocphuongpham/SIP2-Segmentation-Challenge.git
   cd SIP2-Segmentation-Challenge
   python3 -m venv .venv
   source .venv/bin/activate
   pip install torch          # on an NVIDIA GPU, use the CUDA build from pytorch.org instead
   git clone https://github.com/wolny/pytorch-3dunet.git pytorch-3dunet-master
   pip install -e ./pytorch-3dunet-master    # provides train3dunet / predict3dunet
   pip install -r requirements.txt
   ```

2. **Download the data.** Get the TopBrain 2025 MRA training release from
   <https://topbrain2025.grand-challenge.org> and put its two MRA folders here:

   ```
   imagesTr_topbrain_mr/topcow_mr_001_0000.nii.gz ...
   labelsTr_topbrain_mr/topcow_mr_001.nii.gz ...
   ```

3. **Run:**

   ```bash
   bash evaluate_only.sh
   ```

   It prepares the data, predicts the test patients of every fold with both models, and prints
   the scores over all 25 patients (also written to `results/binary_all/` and
   `results/multiclass_all/`).

## Retraining from scratch (~14 hours on a laptop GPU)

```bash
python prepare_data.py --images imagesTr_topbrain_mr --labels labelsTr_topbrain_mr --out data_h5
python make_configs.py --data data_h5 --out configs --iters 4000 --val-every 500 --patch 48 128 128 --num-workers 2
for task in binary multiclass; do for fold in 0 1 2 3 4; do bash run_fold.sh $task $fold; done; done
python evaluate.py --pred 'predictions/binary/fold*' --gt data_h5/labelled --out results/binary_all --binary
python evaluate.py --pred 'predictions/multiclass/fold*' --gt data_h5/labelled --out results/multiclass_all --no-cldice
```

Training is random, so retrained models give close but not identical scores.

## Files

| File | Pipeline step | What it does |
|---|---|---|
| `prepare_data.py` | 1 | NIfTI → HDF5: intensity scaling, per-scan normalisation, resampling of mr_006, cropping, axis reordering; 5 balanced folds (fixed seed) |
| `make_configs.py` | 2 | Writes the pytorch-3dunet training and prediction configs for every fold, with class weights for the 42-class loss |
| `run_fold.sh` | 3 | Trains, predicts and evaluates one fold of one model |
| `evaluate.py` | 4 | Dice, clDice, Betti-0 error and per-vessel presence → CSV files |
| `evaluate_only.sh` | – | Reproduces our scores from the trained models |
| `checkpoints/` | – | Our 10 trained models (`<binary or multiclass>/fold<k>/best_checkpoint.pytorch`) |
| `results/` | – | Our scores per fold and over all 25 patients |
| `export_nifti.py` | optional | Converts predictions back to NIfTI, to view them in ITK-SNAP with `labelmap_topbrain_mr.txt` |
| `export_figure_data.py` | optional | Exports the 2D projections used for the prediction figure in our presentation |
| `frangi_baseline.py` | optional | Classical baseline: Frangi vesselness filter + threshold |
| `labelmap_topbrain_mr.txt` | – | Vessel names and colours (ITK-SNAP label file from the challenge) |

## Main design choices

- **Per-scan normalisation** (clip to the 0.5–99.5 percentiles of the head, then z-score) instead
  of pytorch-3dunet's per-patch normalisation, so a vessel looks the same in every patch.
- **No flips or 90° rotations** during augmentation: they swap the left and right side of the
  head and would make the `R-`/`L-` vessel labels wrong.
- **Class-weighted cross-entropy** for the 42-class model: vessel sizes differ by more than 250×
  and background is ~99.5 % of the voxels.
- **Patches of 48 × 128 × 128 voxels** (Z, Y, X): fewer slices along Z because voxels are twice
  as thick in that direction (0.3 × 0.3 × 0.6 mm).

## Data and citation

The data is not included in this repository. It belongs to the University Hospital Zurich and is
released for non-commercial use under the terms in the challenge's `License.txt`. If you use it,
cite the TopBrain challenge (<https://topbrain2025.grand-challenge.org>) and the TopCoW preprint
(<https://arxiv.org/abs/2312.17670>).
