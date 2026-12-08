# SIP2-Segmentation-Challenge

This contains files to reproduce the results we gathered from the TopBrain 2025 challenge as INSA Lyon students in 2026.

**To reproduce our scores** (no retraining): put the TopBrain MRA data and our checkpoints folder in this folder, then run bash evaluate_only.sh

## TopBrain MRA vessel segmentation with pytorch-3dunet

Code for segmenting 42 brain-vessel classes in the TopBrain 2025 MRA data with a 3D U-Net
(pytorch-3dunet), plus a classical Frangi baseline for comparison.

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | NIfTI → HDF5: scale intensities, resample mr_006, normalise each scan, crop, reorder axes to Z-Y-X, make 5 folds |
| `make_configs.py` | Writes pytorch-3dunet train/test configs for every fold (binary and 42-class tasks) |
| `run_fold.sh` | Train → predict → evaluate one fold |
| `evaluate.py` | Per-class Dice, vessel presence/absence, merged-vessel Dice, clDice, Betti-0 error → CSV |
| `export_nifti.py` | Puts predictions back on the original NIfTI grid, for viewing in ITK-SNAP |
| `frangi_baseline.py` | Classical baseline (Frangi vesselness + threshold), CPU only |
| `labelmap_topbrain_mr.txt` | Class names/colours (ITK-SNAP label file) |

## Setup

```bash
conda create -n topbrain python=3.11 -y && conda activate topbrain
pip install torch --index-url https://download.pytorch.org/whl/cu121   # pick the CUDA build that matches your GPU
pip install -e ./pytorch-3dunet-master                                  # provides train3dunet / predict3dunet
pip install -r requirements.txt
```

Expected data layout (from the TopBrain release):

```
imagesTr_topbrain_mr/topcow_mr_001_0000.nii.gz ...
labelsTr_topbrain_mr/topcow_mr_001.nii.gz ...
```

## 1. Prepare the data (once, ~3-5 min, CPU)

```bash
python prepare_data.py --images imagesTr_topbrain_mr --labels labelsTr_topbrain_mr --out data_h5
```

Creates `data_h5/labelled/*.h5`, `data_h5/unlabelled/*.h5` (scans with no label file) and
`data_h5/splits.json` (5 folds of 4 validation patients; rare classes spread across folds).

## 2. Write the configs

```bash
python make_configs.py --data data_h5 --out configs
# smaller GPU (< 12 GB): python make_configs.py --data data_h5 --out configs --patch 48 128 128
# quick test run:        add --iters 2000
```

Paths inside the configs are absolute, so run this on the machine you train on.

## 3. Train, predict and evaluate

Start with the binary task to check the whole pipeline, then the 42-class one:

```bash
bash run_fold.sh binary 0
bash run_fold.sh multiclass 0
# then folds 1-4 for the final numbers
python evaluate.py --pred 'predictions/multiclass/fold*' --gt data_h5/labelled --out results/multiclass_all
```

Training curves: `tensorboard --logdir checkpoints`.

Predictions on the unlabelled scans (023-027), e.g. for figures:

```bash
predict3dunet --config configs/multiclass/test_unlabelled_fold0.yaml
python export_nifti.py --pred predictions/multiclass/unlabelled_fold0 --data data_h5/unlabelled --out nifti_preds
```

Open the original scan in ITK-SNAP, load `nifti_preds/mr_025_pred.nii.gz` as segmentation and
`labelmap_topbrain_mr.txt` as the label description file.

## 4. Classical baseline (optional, CPU, ~2-3 min per scan)

```bash
python frangi_baseline.py --data data_h5 --out predictions/frangi
python evaluate.py --pred 'predictions/frangi/fold*' --gt data_h5/labelled --out results/frangi --binary
```

The threshold is tuned on each fold's training scans only, so it is directly comparable
with the binary U-Net.

## Design choices worth explaining in the report

- **Normalisation once per scan** (percentile clip + z-score on head voxels) instead of
  pytorch-3dunet's `Standardize`, which normalises every patch separately.
- **No flips or 90° rotations**: they swap the left and right side of the head and would
  make `R-`/`L-` labels wrong. Only small in-plane rotations, elastic deformation and noise.
- **Class-weighted cross-entropy** (square root of median-frequency balancing): background
  is ~99.5% of voxels and the ICA is ~100× bigger than the Acom or AChA.
- **Anisotropic voxels** (0.3 × 0.3 × 0.6 mm): patches are smaller along Z (64 × 160 × 160).
- **mr_006** has a different spacing and is resampled to match the others.
- **Cropping**: labelled scans are cropped to the vessels plus 20 mm. In practice this keeps
  almost the whole scan because the external carotid branches reach the scalp.

## Memory

`StandardHDF5Dataset` loads all training scans into RAM (~250 MB each, ~5 GB for one fold).
If that's too much, set `dataset: LazyHDF5Dataset` in the train configs.

## Data citation

TopBrain challenge: https://topbrain2025.grand-challenge.org
TopCoW preprint: https://arxiv.org/abs/2312.17670
