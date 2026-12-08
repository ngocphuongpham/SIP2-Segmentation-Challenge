#!/usr/bin/env python3
"""
Step 4 of the pipeline: score the predictions against the expert labels.

Reads the <case>_predictions.h5 files written by pytorch-3dunet (dataset 'predictions', saved
with save_segmentation: true) and the matching ground-truth .h5 files from prepare_data.py.

Metrics
  all vessels merged into one class (both models)
    dice          voxel overlap 2|P ∩ G| / (|P| + |G|), 1 = perfect
    clDice        overlap of the vessel centrelines (Shit et al., CVPR 2021): checks that vessels
                  are found and followed, even if they are drawn too thin or too thick
    betti0_error  |number of connected pieces in the prediction - in the ground truth|;
                  0 = the vessel tree is in as many pieces as it should be
  per vessel class (42-class model only)
    dice          as above, for one vessel; averaged only over patients who have that vessel
    presence      TP: vessel present and predicted      FN: present but missed
                  FP: absent but predicted              TN: absent and not predicted

Output CSV files in <out>:
  per_case_binary.csv     one row per patient, merged-vessel metrics
  per_case_per_class.csv  one row per patient and vessel (42-class model)
  summary_per_class.csv   one row per vessel, averaged over patients (42-class model)

Usage
  python evaluate.py --pred predictions/binary/fold0 --gt data_h5/labelled --out results/binary_fold0 --binary
  python evaluate.py --pred predictions/multiclass/fold0 --gt data_h5/labelled --out results/multiclass_fold0
  python evaluate.py --pred 'predictions/multiclass/fold*' --gt data_h5/labelled --out results/multiclass_all
"""
import argparse
import csv
import glob
import re
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

N_CLASSES = 43  # background + 42 vessel classes


# ============================================================================ metrics
def dice(a, b):
    """Dice coefficient of two boolean masks; NaN when both are empty (nothing to compare)."""
    s = a.sum() + b.sum()
    return 2.0 * np.logical_and(a, b).sum() / s if s else np.nan


def cl_dice(pred, gt):
    """clDice: harmonic mean of
       topology precision    = fraction of the predicted centreline lying inside the true vessels
       topology sensitivity  = fraction of the true centreline lying inside the predicted vessels
    Centrelines are obtained by 3D skeletonisation (the slow part of this script)."""
    if not pred.any() or not gt.any():
        return np.nan
    s_pred, s_gt = skeletonize(pred), skeletonize(gt)
    tprec = np.logical_and(s_pred, gt).sum() / max(s_pred.sum(), 1)
    tsens = np.logical_and(s_gt, pred).sum() / max(s_gt.sum(), 1)
    return 2 * tprec * tsens / (tprec + tsens) if (tprec + tsens) else 0.0


def n_components(mask):
    """Number of connected pieces (Betti-0 number), 26-connectivity: voxels touching by a face,
    an edge or a corner belong to the same piece."""
    return ndimage.label(mask, structure=np.ones((3, 3, 3)))[1]


# ============================================================================ helpers
def read_names(labelmap):
    """Vessel names from the ITK-SNAP label file, e.g. {1: 'BA', 4: 'R-ICA', ...}."""
    names = {i: f"class_{i}" for i in range(1, N_CLASSES)}
    if labelmap and Path(labelmap).exists():
        for line in open(labelmap):
            m = re.match(r'\s*(\d+)\s+.*"(.+)"', line)
            if m and 0 < int(m.group(1)) < N_CLASSES:
                names[int(m.group(1))] = m.group(2)
    return names


def find_pairs(pred_patterns, gt_dir):
    """List (case_id, prediction file, ground-truth file) for every prediction found."""
    pairs = []
    for pattern in pred_patterns:
        for d in sorted(glob.glob(pattern)):
            for p in sorted(Path(d).glob("*_predictions.h5")):
                cid = p.name.replace("_predictions.h5", "")
                g = Path(gt_dir) / f"{cid}.h5"
                if g.exists():
                    pairs.append((cid, p, g))
                else:
                    print(f"skip {cid}: no ground truth in {gt_dir}")
    return pairs


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarise_classes(class_rows, names):
    """Average the per-patient, per-vessel rows into one row per vessel."""
    summary = []
    for c in range(1, N_CLASSES):
        rows = [r for r in class_rows if r["class"] == c]
        gp = np.array([r["gt_present"] for r in rows], bool)    # vessel exists in the ground truth
        pp = np.array([r["pred_present"] for r in rows], bool)  # vessel was predicted
        d = np.array([r["dice"] for r in rows], float)
        summary.append({
            "class": c, "name": names[c], "n_cases_present": int(gp.sum()),
            # Dice averaged over the patients where the vessel exists in the ground truth
            "dice_mean": np.nanmean(d[gp]) if gp.any() else np.nan,
            "dice_std": np.nanstd(d[gp]) if gp.any() else np.nan,
            "TP": int((gp & pp).sum()), "FP": int((~gp & pp).sum()),
            "FN": int((gp & ~pp).sum()), "TN": int((~gp & ~pp).sum()),
        })
    return summary


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", nargs="+", required=True, help="prediction folder(s); glob patterns allowed")
    ap.add_argument("--gt", required=True, help="folder with ground-truth .h5 (data_h5/labelled)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labelmap", default="labelmap_topbrain_mr.txt", help="ITK-SNAP label file for class names")
    ap.add_argument("--pred-dataset", default="predictions")
    ap.add_argument("--binary", action="store_true", help="predictions come from the binary (vessel vs background) model")
    ap.add_argument("--no-cldice", action="store_true", help="skip clDice (skeletonisation is the slow part)")
    a = ap.parse_args()

    names = read_names(a.labelmap)
    pairs = find_pairs(a.pred, a.gt)
    if not pairs:
        raise SystemExit("no prediction/ground-truth pairs found")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- score every patient
    class_rows, bin_rows = [], []
    multiclass = not a.binary
    for cid, pf, gf in pairs:
        with h5py.File(pf, "r") as f:
            pred = f[a.pred_dataset][()]
        with h5py.File(gf, "r") as f:
            gt = f["label"][()]
        pred = np.squeeze(pred).astype(np.int64)  # predictions are saved with an extra leading axis
        if pred.shape != gt.shape:
            raise ValueError(f"{cid}: prediction {pred.shape} vs ground truth {gt.shape}")
        pv, gv = pred > 0, gt > 0  # all vessels merged into one class

        row = {"case": cid, "dice": dice(pv, gv), "betti0_error": abs(n_components(pv) - n_components(gv))}
        if not a.no_cldice:
            row["cldice"] = cl_dice(pv, gv)
        bin_rows.append(row)

        if multiclass:
            for c in range(1, N_CLASSES):
                p, g = pred == c, gt == c
                class_rows.append({"case": cid, "class": c, "name": names[c],
                                   "gt_present": int(g.any()), "pred_present": int(p.any()), "dice": dice(p, g)})
        msg = f"{cid}: vessel dice {row['dice']:.3f}"
        if "cldice" in row:
            msg += f"  clDice {row['cldice']:.3f}"
        print(msg + f"  betti0 error {row['betti0_error']}")

    # ---- merged-vessel summary
    write_csv(out / "per_case_binary.csv", bin_rows)
    print("\n== all vessels merged ==")
    for k in [k for k in bin_rows[0] if k != "case"]:
        v = np.array([r[k] for r in bin_rows], float)
        print(f"  {k:13s} mean {np.nanmean(v):.3f}  std {np.nanstd(v):.3f}  (n={np.isfinite(v).sum()})")

    # ---- per-vessel summary (42-class model)
    if multiclass:
        write_csv(out / "per_case_per_class.csv", class_rows)
        summary = summarise_classes(class_rows, names)
        write_csv(out / "summary_per_class.csv", summary)
        print("\n== per class (dice over cases where the class is present; presence TP/FP/FN/TN) ==")
        for s in summary:
            print(f"  {s['class']:2d} {s['name']:8s} dice {s['dice_mean']:.3f}  "
                  f"present {s['n_cases_present']:2d}  TP {s['TP']:2d} FP {s['FP']:2d} FN {s['FN']:2d} TN {s['TN']:2d}")
        md = np.nanmean([s["dice_mean"] for s in summary])
        print(f"\n  mean class Dice: {md:.3f}")
        tp, fp, fn, tn = (sum(s[k] for s in summary) for k in ("TP", "FP", "FN", "TN"))
        print(f"  presence detection: accuracy {(tp + tn) / (tp + fp + fn + tn):.3f}  "
              f"(missed present vessels {fn}, hallucinated absent vessels {fp})")
    print(f"\nCSV files written to {out}")


if __name__ == "__main__":
    main()
