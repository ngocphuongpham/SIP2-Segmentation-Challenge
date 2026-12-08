#!/usr/bin/env python3
"""
Classical baseline: Frangi vesselness filter + threshold (vessel vs background only). Runs on CPU.

For each fold, the threshold is chosen to maximise the mean Dice on that fold's TRAINING cases,
then applied to its validation cases. That keeps the comparison with the U-Net fair.
Predictions are written in the same format as pytorch-3dunet's (<case>_predictions.h5, dataset
'predictions'), so you can score them with:
  python evaluate.py --pred 'predictions/frangi/fold*' --gt data_h5/labelled --out results/frangi --binary

Usage
  python frangi_baseline.py --data data_h5 --out predictions/frangi
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage
from skimage.filters import frangi


def vesselness(raw, inplane_factor, sigmas):
    """Frangi on a roughly isotropic copy (Y and X downsampled), then back to the original grid."""
    small = ndimage.zoom(raw, (1, 1 / inplane_factor, 1 / inplane_factor), order=1)
    v = frangi(small, sigmas=sigmas, black_ridges=False)  # MRA: vessels are bright
    v = ndimage.zoom(v, np.array(raw.shape) / np.array(small.shape), order=1)
    return v.astype(np.float32)


def segment(v, t, min_size):
    mask = v > t
    if min_size:
        lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
        if n:
            sizes = np.bincount(lab.ravel())
            keep = sizes >= min_size
            keep[0] = False
            mask = keep[lab]
    return mask


def dice(a, b):
    s = a.sum() + b.sum()
    return 2.0 * np.logical_and(a, b).sum() / s if s else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="output folder of prepare_data.py")
    ap.add_argument("--out", default="predictions/frangi")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.75, 1.0, 1.5, 2.0, 3.0],
                    help="vessel scales in voxels of the ~0.6 mm isotropic copy")
    ap.add_argument("--inplane-factor", type=float, default=2.0, help="Y/X downsampling (0.3 mm -> 0.6 mm)")
    ap.add_argument("--min-size", type=int, default=200, help="remove connected pieces smaller than this (voxels)")
    ap.add_argument("--cache", default=None, help="folder to cache vesselness maps (default: <out>/cache)")
    a = ap.parse_args()

    data = Path(a.data)
    splits = json.loads((data / "splits.json").read_text())
    cache = Path(a.cache or Path(a.out) / "cache")
    cache.mkdir(parents=True, exist_ok=True)

    cases = sorted({c for f in splits["folds"] for c in f["val"]})
    v_maps, gts = {}, {}
    for cid in cases:
        with h5py.File(data / "labelled" / f"{cid}.h5", "r") as f:
            raw, gt = f["raw"][()], f["label_binary"][()].astype(bool)
        cf = cache / f"{cid}_vesselness.npy"
        if cf.exists():
            v = np.load(cf)
        else:
            v = vesselness(raw, a.inplane_factor, a.sigmas)
            np.save(cf, v)
        v_maps[cid], gts[cid] = v, gt
        print(f"vesselness ready: {cid}")

    # candidate thresholds: quantiles of the vesselness values, shared by all cases
    allv = np.concatenate([v[::4, ::4, ::4].ravel() for v in v_maps.values()])
    thresholds = np.unique(np.quantile(allv, np.linspace(0.90, 0.999, 60)))

    results = []
    for fold in splits["folds"]:
        k = fold["fold"]
        # pick the threshold that gives the best mean Dice on this fold's training cases
        scores = [np.mean([dice(v_maps[c] > t, gts[c]) for c in fold["train"]]) for t in thresholds]
        t_best = float(thresholds[int(np.argmax(scores))])
        out = Path(a.out) / f"fold{k}"
        out.mkdir(parents=True, exist_ok=True)
        for cid in fold["val"]:
            seg = segment(v_maps[cid], t_best, a.min_size)
            with h5py.File(out / f"{cid}_predictions.h5", "w") as f:
                f.create_dataset("predictions", data=seg.astype(np.uint8), compression="gzip")
            d = dice(seg, gts[cid])
            results.append(d)
            print(f"fold {k}  threshold {t_best:.4g}  {cid}: Dice {d:.3f}")
    print(f"\nmean validation Dice over {len(results)} cases: {np.nanmean(results):.3f}")


if __name__ == "__main__":
    main()
