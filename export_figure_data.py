#!/usr/bin/env python3
"""
Optional: export small 2D projections of three test patients, used to draw the
"predictions vs ground truth" figure of our presentation.

For each patient and each view (top, front) it stores:
  raw          maximum-intensity projection (MIP) of the scan
  gt           label of the brightest labelled voxel along each ray (what a MIP of the labels shows)
  binary       the same for the binary model's prediction
  multiclass   the same for the 42-class model's prediction

Run from the project folder after prediction; writes figure_data.npz (~1 MB).
  python export_figure_data.py
"""
from pathlib import Path

import h5py
import numpy as np

CASES = ["mr_001", "mr_003", "mr_012"]  # fold 0 test patients: two good cases and the hardest one


def label_projection(label, raw, axis):
    """Project a 3D label volume to 2D along `axis`: on each ray keep the label of the brightest
    labelled voxel, so the colours match what the MIP of the scan shows."""
    weights = np.where(label > 0, raw, -1e9)
    idx = weights.argmax(axis=axis)
    lab = np.take_along_axis(label, np.expand_dims(idx, axis), axis).squeeze(axis)
    lab[(label > 0).sum(axis=axis) == 0] = 0  # rays with no labelled voxel stay background
    return lab.astype(np.uint8)


def main():
    out = {}
    for cid in CASES:
        with h5py.File(f"data_h5/labelled/{cid}.h5", "r") as f:
            raw = f["raw"][()]
            gt = f["label"][()]
        preds = {}
        for task in ("binary", "multiclass"):
            hits = sorted(Path("predictions", task).glob(f"fold*/{cid}_predictions.h5"))
            if hits:
                with h5py.File(hits[0], "r") as f:
                    preds[task] = np.squeeze(f["predictions"][()]).astype(np.uint8)
        for axis, view in ((0, "top"), (1, "front")):  # arrays are (Z, Y, X)
            out[f"{cid}_{view}_raw"] = raw.max(axis=axis).astype(np.float16)
            out[f"{cid}_{view}_gt"] = label_projection(gt, raw, axis)
            for task, p in preds.items():
                out[f"{cid}_{view}_{task}"] = label_projection(p, raw, axis)
        print(cid, "done", list(preds))
    np.savez_compressed("figure_data.npz", **out)
    print("wrote figure_data.npz")


if __name__ == "__main__":
    main()
