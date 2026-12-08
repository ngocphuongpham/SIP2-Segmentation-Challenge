#!/usr/bin/env python3
"""
Put predictions back into the original NIfTI grid so you can open them in ITK-SNAP
on top of the original scan (load labelmap_topbrain_mr.txt as the label description file).

Undoes what prepare_data.py did: axis reordering, cropping and (for mr_006) resampling.

Usage
  python export_nifti.py --pred predictions/multiclass/fold0 --data data_h5/labelled --out nifti_preds
  python export_nifti.py --pred predictions/multiclass/unlabelled_fold0 --data data_h5/unlabelled --out nifti_preds
"""
import argparse
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
from scipy import ndimage


def to_original_grid(pred_zyx, attrs):
    pred = np.squeeze(pred_zyx).transpose(2, 1, 0)  # back to X, Y, Z
    original = np.array(attrs["original_shape_xyz"], int)
    zoom = np.array(attrs["zoom_xyz"], float)
    resampled_shape = np.round(original * zoom).astype(int) if not np.allclose(zoom, 1) else original
    full = np.zeros(resampled_shape, np.uint8)
    lo, hi = np.array(attrs["crop_lo_xyz"], int), np.array(attrs["crop_hi_xyz"], int)
    full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = pred
    if not np.allclose(zoom, 1):
        full = ndimage.zoom(full, original / np.array(full.shape), order=0)
        assert tuple(full.shape) == tuple(original), (full.shape, original)
    return full


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="folder with *_predictions.h5")
    ap.add_argument("--data", required=True, help="folder with the matching prepare_data.py .h5 files")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for pf in sorted(Path(a.pred).glob("*_predictions.h5")):
        cid = pf.name.replace("_predictions.h5", "")
        with h5py.File(pf, "r") as f:
            pred = f["predictions"][()]
        with h5py.File(Path(a.data) / f"{cid}.h5", "r") as f:
            attrs = dict(f.attrs)
        seg = to_original_grid(pred, attrs)
        img = nib.Nifti1Image(seg.astype(np.uint8), np.array(attrs["affine"]))
        img.header.set_zooms(tuple(np.array(attrs["original_spacing_xyz"], float)))
        name = out / f"{cid}_pred.nii.gz"
        nib.save(img, name)
        print(f"{cid}: wrote {name}  shape {seg.shape}  classes {np.unique(seg).size - 1}")


if __name__ == "__main__":
    main()
