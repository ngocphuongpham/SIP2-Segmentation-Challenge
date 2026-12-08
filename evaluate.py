#!/usr/bin/env python3
"""
Score predictions against the ground-truth labels.

Reads the *_predictions.h5 files written by pytorch-3dunet's predict.py (dataset 'predictions',
written with save_segmentation: true) and the matching ground-truth .h5 files from prepare_data.py.

Metrics
  per class (multiclass only)
    dice            overlap between prediction and ground truth, computed only when the class
                    is present in the ground truth or in the prediction
    presence        whether the class was correctly predicted as present / absent
                    (TP, FP = predicted but absent, FN = present but missed, TN)
  all vessels merged into one class (binary and multiclass)
    dice, clDice    clDice measures whether vessel centrelines are preserved (topology-aware)
    betti0_error    |number of connected vessel pieces in prediction - in ground truth|

Outputs <out>/per_case_per_class.csv, <out>/per_case_binary.csv, <out>/summary_per_class.csv
and prints a summary.

Usage
  python evaluate.py --pred predictions/multiclass/fold0 --gt data_h5/labelled --out results/multiclass_fold0
  python evaluate.py --pred predictions/binary/fold0 --gt data_h5/labelled --out results/binary_fold0 --binary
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

N_CLASSES = 43


def read_names(labelmap):
    names = {i: f"class_{i}" for i in range(1, N_CLASSES)}
    if labelmap and Path(labelmap).exists():
        for line in open(labelmap):
            m = re.match(r'\s*(\d+)\s+.*"(.+)"', line)
            if m and 0 < int(m.group(1)) < N_CLASSES:
                names[int(m.group(1))] = m.group(2)
    return names


def dice(a, b):
    s = a.sum() + b.sum()
    return 2.0 * np.logical_and(a, b).sum() / s if s else np.nan


def cl_dice(pred, gt):
    """clDice (Shit et al., CVPR 2021): harmonic mean of topology precision and sensitivity."""
    if not pred.any() or not gt.any():
        return np.nan
    s_pred, s_gt = skeletonize(pred), skeletonize(gt)
    tprec = np.logical_and(s_pred, gt).sum() / max(s_pred.sum(), 1)
    tsens = np.logical_and(s_gt, pred).sum() / max(s_gt.sum(), 1)
    return 2 * tprec * tsens / (tprec + tsens) if (tprec + tsens) else 0.0


def n_components(mask):
    return ndimage.label(mask, structure=np.ones((3, 3, 3)))[1]


def find_pairs(pred_patterns, gt_dir):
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

    class_rows, bin_rows = [], []
    multiclass = not a.binary
    for cid, pf, gf in pairs:
        with h5py.File(pf, "r") as f:
            pred = f[a.pred_dataset][()]
        with h5py.File(gf, "r") as f:
            gt = f["label"][()]
        pred = np.squeeze(pred).astype(np.int64)
        if pred.shape != gt.shape:
            raise ValueError(f"{cid}: prediction {pred.shape} vs ground truth {gt.shape}")
        pv, gv = pred > 0, gt > 0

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

    def write(path, rows):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    write(out / "per_case_binary.csv", bin_rows)
    print("\n== all vessels merged ==")
    for k in [k for k in bin_rows[0] if k != "case"]:
        v = np.array([r[k] for r in bin_rows], float)
        print(f"  {k:13s} mean {np.nanmean(v):.3f}  std {np.nanstd(v):.3f}  (n={np.isfinite(v).sum()})")

    if multiclass:
        write(out / "per_case_per_class.csv", class_rows)
        summary = []
        for c in range(1, N_CLASSES):
            rows = [r for r in class_rows if r["class"] == c]
            gp = np.array([r["gt_present"] for r in rows], bool)
            pp = np.array([r["pred_present"] for r in rows], bool)
            d = np.array([r["dice"] for r in rows], float)
            summary.append({
                "class": c, "name": names[c], "n_cases_present": int(gp.sum()),
                # Dice averaged over cases where the class exists in the ground truth
                "dice_mean": np.nanmean(d[gp]) if gp.any() else np.nan,
                "dice_std": np.nanstd(d[gp]) if gp.any() else np.nan,
                "TP": int((gp & pp).sum()), "FP": int((~gp & pp).sum()),
                "FN": int((gp & ~pp).sum()), "TN": int((~gp & ~pp).sum()),
            })
        write(out / "summary_per_class.csv", summary)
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
