#!/usr/bin/env python3
"""
Classical baseline (no deep learning): Frangi vesselness filter + threshold, vessel vs background.
Runs on the CPU, about 2-3 minutes per scan.

The Frangi filter looks at the second derivatives (Hessian matrix) of the image at several
scales and gives a high "vesselness" score to bright, tube-shaped structures. Thresholding that
score gives a vessel mask; connected pieces smaller than --min-size voxels are removed as noise.

For a fair comparison with the U-Net, the same 5 folds are used: for each fold the threshold is
chosen to maximise the mean Dice on that fold's TRAINING patients only, then applied to its test
patients. Predictions are saved in the same format as pytorch-3dunet's, so they are scored with
the same script:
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
    """Frangi vesselness of a (Z, Y, X) volume.

    Voxels are 0.3 x 0.3 x 0.6 mm, but the filter assumes cubic voxels, so Y and X are first
    downsampled by `inplane_factor` (to ~0.6 mm). The result is interpolated back to the original
    grid. `sigmas` are the vessel radii tried, in voxels of the downsampled copy.
    """
    small = ndimage.zoom(raw, (1, 1 / inplane_factor, 1 / inplane_factor), order=1)
    v = frangi(small, sigmas=sigmas, black_ridges=False)  # MRA: vessels are bright on dark
    v = ndimage.zoom(v, np.array(raw.shape) / np.array(small.shape), order=1)
    return v.astype(np.float32)


def segment(v, t, min_size):
    """Threshold the vesselness map at t, then drop connected pieces smaller than min_size voxels."""
    mask = v > t
    if min_size:
        lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
        if n:
            sizes = np.bincount(lab.ravel())
            keep = sizes >= min_size
            keep[0] = False  # label 0 is the background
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
    ap.add_argument("--search-step", type=int, default=2,
                    help="use every n-th voxel per axis when searching the threshold (much faster)")
    ap.add_argument("--cache", default=None, help="folder to cache vesselness maps (default: <out>/cache)")
    a = ap.parse_args()

    data = Path(a.data)
    splits = json.loads((data / "splits.json").read_text())
    cache = Path(a.cache or Path(a.out) / "cache")
    cache.mkdir(parents=True, exist_ok=True)

    # ---- 1. vesselness map of every labelled scan (cached on disk: the slow step)
    cases = sorted({c for f in splits["folds"] for c in f["val"]})
    for cid in cases:
        cf = cache / f"{cid}_vesselness.npy"
        if not cf.exists():
            with h5py.File(data / "labelled" / f"{cid}.h5", "r") as f:
                raw = f["raw"][()]
            np.save(cf, vesselness(raw, a.inplane_factor, a.sigmas))
        print(f"vesselness ready: {cid}")

    def load(cid, step=1):
        """Vesselness map and ground-truth vessel mask, optionally subsampled by `step`."""
        v = np.load(cache / f"{cid}_vesselness.npy", mmap_mode="r")[::step, ::step, ::step]
        with h5py.File(data / "labelled" / f"{cid}.h5", "r") as f:
            gt = f["label_binary"][::step, ::step, ::step].astype(bool)
        return np.asarray(v), gt

    # ---- 2. candidate thresholds: high quantiles of the vesselness values over all scans
    small = {c: load(c, a.search_step) for c in cases}
    allv = np.concatenate([v[::2, ::2, ::2].ravel() for v, _ in small.values()])
    thresholds = np.unique(np.quantile(allv, np.linspace(0.90, 0.999, 60)))

    # ---- 3. per fold: choose the threshold on the training patients, apply it to the test patients
    results = []
    for fold in splits["folds"]:
        k = fold["fold"]
        scores = [np.mean([dice(small[c][0] > t, small[c][1]) for c in fold["train"]]) for t in thresholds]
        t_best = float(thresholds[int(np.argmax(scores))])
        out = Path(a.out) / f"fold{k}"
        out.mkdir(parents=True, exist_ok=True)
        for cid in fold["val"]:
            v, gt = load(cid)
            seg = segment(v, t_best, a.min_size)
            with h5py.File(out / f"{cid}_predictions.h5", "w") as f:
                f.create_dataset("predictions", data=seg.astype(np.uint8), compression="gzip")
            d = dice(seg, gt)
            results.append(d)
            print(f"fold {k}  threshold {t_best:.4g}  {cid}: Dice {d:.3f}")
    print(f"\nmean test Dice over {len(results)} patients: {np.nanmean(results):.3f}")


if __name__ == "__main__":
    main()
