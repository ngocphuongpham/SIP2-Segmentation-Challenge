#!/usr/bin/env python3
"""
Convert TopBrain MRA NIfTI files into HDF5 files that pytorch-3dunet can read.

For every case this script:
  1. loads the image (intensity scale factor applied) and, if present, its label mask
  2. resamples it to the common voxel spacing (only mr_006 differs: 0.35 x 0.35 x 0.5 mm)
  3. clips intensities to the 0.5-99.5 percentiles of the head and z-scores them (once per scan)
  4. crops labelled cases to the bounding box of the vessels plus a safety margin
  5. reorders axes from NIfTI (X, Y, Z) to (Z, Y, X), the order pytorch-3dunet expects
  6. writes <out>/<case>.h5 with datasets
        raw           float32  normalised image
        label         uint8    42-class vessel labels (0 = background)
        label_binary  uint8    1 wherever label > 0
     and attributes needed to map predictions back to the original NIfTI grid.

Labelled cases are then split into cross-validation folds so that the rarely
present classes (3rd-A2, Pcom, AChA, ...) are spread evenly across folds.
The split is written to <out>/splits.json.

Usage
  python prepare_data.py --images imagesTr_topbrain_mr --labels labelsTr_topbrain_mr --out data_h5
"""
import argparse
import gzip
import json
import re
import struct
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage

N_CLASSES = 43  # background + 42 MRA vessel classes
CASE_RE = re.compile(r"(?:topcow_)?(mr|ct)_(\d{3})")


# --------------------------------------------------------------------------- I/O
def load_nifti(path):
    """Return (array in X,Y,Z order as float32, voxel spacing (3,), 4x4 affine).

    Uses nibabel when installed. The fallback reader only handles the plain,
    uncompressed-header NIfTI-1 files of this dataset; it exists so the script
    can be tested without nibabel.
    """
    try:
        import nibabel as nib

        img = nib.load(str(path))
        # get_fdata applies the header's intensity scale factor (scl_slope / scl_inter)
        return img.get_fdata(dtype=np.float32), np.array(img.header.get_zooms()[:3], dtype=float), img.affine
    except ImportError:
        dtypes = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 512: np.uint16}
        b = gzip.open(path, "rb").read() if str(path).endswith(".gz") else open(path, "rb").read()
        dim = struct.unpack("<8h", b[40:56])
        dtype = dtypes[struct.unpack("<h", b[70:72])[0]]
        pixdim = struct.unpack("<8f", b[76:108])
        offset = int(struct.unpack("<f", b[108:112])[0])
        slope, inter = struct.unpack("<2f", b[112:120])
        shape = dim[1 : 1 + dim[0]]
        arr = np.frombuffer(b, dtype, count=int(np.prod(shape)), offset=offset).reshape(shape, order="F")
        arr = arr.astype(np.float32)
        if slope not in (0.0, 1.0) or inter != 0.0:
            arr = arr * slope + inter
        affine = np.eye(4)
        affine[:3] = np.array(struct.unpack("<12f", b[280:328])).reshape(3, 4)
        return arr, np.array(pixdim[1:4], dtype=float), affine


def find_cases(images_dir, labels_dir):
    """Match image files (topcow_mr_001_0000.nii.gz) to label files (topcow_mr_001.nii.gz)."""
    def case_id(p):
        m = CASE_RE.search(p.name)
        return f"{m.group(1)}_{m.group(2)}" if m else None

    images = {case_id(p): p for p in sorted(Path(images_dir).glob("*.nii*")) if case_id(p)}
    labels = {}
    if labels_dir:
        labels = {case_id(p): p for p in sorted(Path(labels_dir).glob("*.nii*")) if case_id(p)}
    missing_img = sorted(set(labels) - set(images))
    if missing_img:
        print(f"WARNING: labels without an image, skipped: {missing_img}")
    return [(cid, images[cid], labels.get(cid)) for cid in sorted(images)]


# ------------------------------------------------------------------ processing
def head_mask(img):
    """Rough head mask: Otsu threshold on a downsampled copy, then largest component."""
    from skimage.filters import threshold_otsu

    t = threshold_otsu(img[::4, ::4, ::2])
    mask = img > t
    mask = ndimage.binary_opening(mask, iterations=2)
    lab, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        mask = lab == (np.argmax(sizes) + 1)
    return mask


def normalise(img, low_pct=0.5, high_pct=99.5):
    """Clip to head percentiles then z-score using head voxels. Returns float32 and the stats used."""
    mask = head_mask(img)
    vals = img[mask]
    lo, hi = np.percentile(vals, [low_pct, high_pct])
    img = np.clip(img, lo, hi)
    vals = np.clip(vals, lo, hi)
    mean, std = float(vals.mean()), float(vals.std()) + 1e-8
    return ((img - mean) / std).astype(np.float32), dict(clip_low=float(lo), clip_high=float(hi), mean=mean, std=std)


def resample(img, lab, spacing, target):
    zoom = spacing / target
    if np.allclose(zoom, 1.0, atol=0.01):
        return img, lab, np.ones(3)
    img = ndimage.zoom(img, zoom, order=1)
    if lab is not None:
        lab = ndimage.zoom(lab, zoom, order=0)  # nearest neighbour keeps labels integer
    return img, lab, zoom


def crop_box(lab, spacing, margin_mm, shape):
    """Bounding box of all vessel voxels, grown by margin_mm on each side."""
    idx = np.argwhere(lab > 0)
    margin = np.ceil(margin_mm / spacing).astype(int)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + 1 + margin, shape)
    return lo, hi


def process_case(cid, img_path, lab_path, out_dir, target_spacing, margin_mm, crop_unlabelled):
    img, spacing, affine = load_nifti(img_path)
    lab = None
    if lab_path is not None:
        lab_arr, lab_spacing, _ = load_nifti(lab_path)
        lab = np.rint(lab_arr).astype(np.uint8)
        if lab.shape != img.shape or not np.allclose(lab_spacing, spacing, atol=1e-3):
            raise ValueError(f"{cid}: label {lab.shape}/{lab_spacing} does not match image {img.shape}/{spacing}")
        bad = np.setdiff1d(np.unique(lab), np.arange(N_CLASSES))
        if bad.size:
            raise ValueError(f"{cid}: unexpected label values {bad}")
    original_shape = img.shape

    img, norm_stats = normalise(img)  # stats from the whole head, before cropping
    img, lab, zoom = resample(img, lab, spacing, target_spacing)

    if lab is not None:
        lo, hi = crop_box(lab, target_spacing, margin_mm, img.shape)
    elif crop_unlabelled:
        lo, hi = crop_box(head_mask(img).astype(np.uint8), target_spacing, 2.0, img.shape)
    else:
        lo, hi = np.zeros(3, int), np.array(img.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    img = img[sl]
    if lab is not None:
        lab = lab[sl]

    # NIfTI (X, Y, Z) -> pytorch-3dunet (Z, Y, X)
    img = np.ascontiguousarray(img.transpose(2, 1, 0))
    if lab is not None:
        lab = np.ascontiguousarray(lab.transpose(2, 1, 0))

    out_path = Path(out_dir) / f"{cid}.h5"
    with h5py.File(out_path, "w") as f:
        f.create_dataset("raw", data=img, compression="gzip", compression_opts=4)
        if lab is not None:
            f.create_dataset("label", data=lab, compression="gzip", compression_opts=4)
            f.create_dataset("label_binary", data=(lab > 0).astype(np.uint8), compression="gzip", compression_opts=4)
            f.attrs["class_voxels"] = np.bincount(lab.ravel(), minlength=N_CLASSES)[:N_CLASSES]
        # everything needed to put a prediction back into the original NIfTI grid
        f.attrs["case_id"] = cid
        f.attrs["source_image"] = Path(img_path).name
        f.attrs["axis_order"] = "ZYX (transposed from NIfTI XYZ)"
        f.attrs["original_shape_xyz"] = np.array(original_shape)
        f.attrs["original_spacing_xyz"] = spacing
        f.attrs["spacing_xyz"] = np.asarray(target_spacing, float)
        f.attrs["zoom_xyz"] = zoom
        f.attrs["crop_lo_xyz"] = lo
        f.attrs["crop_hi_xyz"] = hi
        f.attrs["affine"] = affine
        for k, v in norm_stats.items():
            f.attrs[k] = v

    present = (np.bincount(lab.ravel(), minlength=N_CLASSES)[1:N_CLASSES] > 0) if lab is not None else None
    print(
        f"{cid}: {'labelled' if lab is not None else 'unlabelled'}  cropped ZYX shape {img.shape}"
        + (f"  resampled x{np.round(zoom, 3)}" if not np.allclose(zoom, 1) else "")
        + (f"  classes present {int(present.sum())}" if present is not None else "")
    )
    return present


# ---------------------------------------------------------------------- folds
def make_folds(case_ids, presence, n_folds, seed, n_trials=5000):
    """Random search for a split that spreads each class's positive cases evenly over folds.

    Score = sum over classes of the variance of 'number of cases containing the class' per fold,
    with rare classes weighted more. Lower is better.
    """
    rng = np.random.default_rng(seed)
    presence = np.asarray(presence, float)  # (n_cases, 42)
    rarity = 1.0 / np.maximum(presence.mean(0), 1e-3)
    best, best_score = None, np.inf
    n = len(case_ids)
    for _ in range(n_trials):
        order = rng.permutation(n)
        folds = np.array_split(order, n_folds)
        per_fold = np.stack([presence[f].sum(0) / len(f) for f in folds])
        score = float((per_fold.var(0) * rarity).sum())
        if score < best_score:
            best, best_score = folds, score
    return [[case_ids[i] for i in sorted(f)] for f in best]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder with topcow_mr_XXX_0000.nii.gz")
    ap.add_argument("--labels", default=None, help="folder with topcow_mr_XXX.nii.gz label masks")
    ap.add_argument("--out", required=True, help="output folder for .h5 files")
    ap.add_argument("--spacing", type=float, nargs=3, default=[0.2969, 0.2969, 0.6],
                    help="target voxel spacing in mm (X Y Z); default = spacing of most scans")
    ap.add_argument("--margin-mm", type=float, default=20.0, help="margin around vessels when cropping")
    ap.add_argument("--crop-unlabelled", action="store_true", help="crop unlabelled scans to the head")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "labelled").mkdir(parents=True, exist_ok=True)
    (out / "unlabelled").mkdir(parents=True, exist_ok=True)
    target = np.array(args.spacing, float)

    cases = find_cases(args.images, args.labels)
    labelled, presence = [], []
    for cid, img_p, lab_p in cases:
        sub = out / ("labelled" if lab_p else "unlabelled")
        p = process_case(cid, img_p, lab_p, sub, target, args.margin_mm, args.crop_unlabelled)
        if p is not None:
            labelled.append(cid)
            presence.append(p)

    splits = {"n_folds": args.folds, "seed": args.seed, "folds": [], "unlabelled": [c for c, _, l in cases if l is None]}
    if len(labelled) >= args.folds:
        folds = make_folds(labelled, presence, args.folds, args.seed)
        pres = dict(zip(labelled, presence))
        for k, val in enumerate(folds):
            train = [c for c in labelled if c not in val]
            splits["folds"].append({"fold": k, "train": train, "val": val})
            n_rare = {name: int(sum(pres[c][i] for c in val)) for i, name in [(14, "3rd-A2"), (7, "R-Pcom"), (8, "L-Pcom")]}
            print(f"fold {k}: val = {val}  rare classes in val: {n_rare}")
    with open(out / "splits.json", "w") as f:
        json.dump(splits, f, indent=2)
    print(f"\nWrote {len(labelled)} labelled and {len(splits['unlabelled'])} unlabelled cases to {out}")


if __name__ == "__main__":
    main()
