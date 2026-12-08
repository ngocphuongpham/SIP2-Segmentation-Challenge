#!/usr/bin/env python3
"""
Step 2 of the pipeline: write the pytorch-3dunet settings files (YAML) for every
cross-validation fold.

Two tasks are generated:
  binary      vessel vs background (trained on the 'label_binary' dataset), 2 output channels
  multiclass  all 42 TopBrain MRA vessel classes (trained on 'label'), 43 output channels

For each task and fold k it writes, into <out>/<task>/:
  train_fold{k}.yaml            training on the other folds, validation on fold k
  test_fold{k}.yaml             prediction of fold k with the trained model
  test_unlabelled_fold{k}.yaml  prediction of the unlabelled scans (only if there are any)

The configs contain absolute paths, so run this on the machine that will use them.

Settings we used for our results (laptop GPU):
  python make_configs.py --data data_h5 --out configs --iters 4000 --val-every 500 \
         --patch 48 128 128 --num-workers 2
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import yaml

N_CLASSES = 43  # background + 42 vessel classes


class NoAliasDumper(yaml.SafeDumper):
    """Write repeated lists in full instead of YAML anchors (&id001), so the configs stay readable."""

    def ignore_aliases(self, data):
        return True


# ============================================================================ building blocks
def class_weights(files):
    """Weights for the cross-entropy loss of the 42-class model.

    Vessel sizes differ by more than 250x (ICA ~50,000 voxels, AChA ~200), and background is
    ~99.5 % of all voxels. Without weights the network can ignore small vessels and still get
    a low loss. We use square-root median-frequency balancing:
        weight(c) = sqrt( median frequency / frequency of class c )
    computed on the training scans of the fold only, clipped to [0.05, 20] and scaled to a
    mean of 1. The square root keeps the weights from becoming extreme.
    """
    counts = np.zeros(N_CLASSES)
    for f in files:
        with h5py.File(f, "r") as h:
            counts += h.attrs["class_voxels"]  # stored by prepare_data.py
    freq = counts / counts.sum()
    present = freq > 0
    w = np.ones(N_CLASSES)
    w[present] = np.sqrt(np.median(freq[present]) / freq[present])
    w = np.clip(w, 0.05, 20.0)
    return (w / w[present].mean()).round(4).tolist()


def train_transforms():
    """Data augmentation applied to training patches (the same random values to image and label).

    - small rotation (up to 15 degrees) in the Y-X plane only, because voxels are twice as thick along Z
    - occasional elastic deformation (10 % of patches)
    - occasional Gaussian noise on the image (20 % of patches)
    No flips and no 90-degree rotations: they would swap the left and right side of the head and
    make the 'R-' and 'L-' vessel labels wrong. Labels use interpolation order 0 to stay integers.
    """
    raw = [
        {"name": "RandomRotate", "axes": [[2, 1]], "angle_spectrum": 15, "mode": "reflect", "order": 1},
        {"name": "ElasticDeformation", "spline_order": 3, "execution_probability": 0.1},
        {"name": "AdditiveGaussianNoise", "scale": [0.0, 0.1], "execution_probability": 0.2},
        {"name": "ToTensor", "expand_dims": True},
    ]
    label = [
        {"name": "RandomRotate", "axes": [[2, 1]], "angle_spectrum": 15, "mode": "reflect", "order": 0},
        {"name": "ElasticDeformation", "spline_order": 0, "execution_probability": 0.1},
        {"name": "ToTensor", "expand_dims": False, "dtype": "int64"},
    ]
    return {"raw": raw, "label": label}


def eval_transforms(with_label=True):
    """No augmentation for validation/testing. The data is already normalised by prepare_data.py,
    so the repo's own per-patch 'Standardize' step is deliberately left out."""
    t = {"raw": [{"name": "ToTensor", "expand_dims": True}]}
    if with_label:
        t["label"] = [{"name": "ToTensor", "expand_dims": False, "dtype": "int64"}]
    return t


def model_cfg(out_channels, f_maps):
    """3D U-Net: 1 input channel (the MRA), 4 levels with f_maps feature maps per level
    (32, 64, 128, 256), GroupNorm + Conv + ReLU blocks ('gcr'), softmax output."""
    return {
        "name": "UNet3D",
        "in_channels": 1,
        "out_channels": out_channels,
        "layer_order": "gcr",
        "f_maps": f_maps,
        "num_groups": 8,
        "final_sigmoid": False,
        "is_segmentation": True,
    }


# ============================================================================ full configs
def train_config(task, fold, train_files, val_files, a):
    """Training config for one task and fold."""
    n_out = 2 if task == "binary" else N_CLASSES
    label_path = "label_binary" if task == "binary" else "label"
    loss = {"name": "CrossEntropyLoss"}
    if task == "multiclass":
        loss["weight"] = class_weights(train_files)
    patch = list(a.patch)
    return {
        "model": model_cfg(n_out, a.f_maps),
        "trainer": {
            "checkpoint_dir": str(Path(a.checkpoints) / task / f"fold{fold}"),
            "resume": None,
            "pre_trained": None,
            "validate_after_iters": a.val_every,   # validate (and save checkpoints) this often
            "log_after_iters": 100,
            "max_num_epochs": 1000,                # placeholder: max_num_iterations stops training first
            "max_num_iterations": a.iters,
            "eval_score_higher_is_better": True,   # keep the checkpoint with the highest mean IoU
        },
        "loss": loss,
        "optimizer": {"learning_rate": a.lr, "weight_decay": 1e-5},  # Adam
        "eval_metric": {"name": "MeanIoU", "skip_background": True},
        # halve the learning rate when the validation score stops improving for 6 validations
        "lr_scheduler": {"name": "ReduceLROnPlateau", "mode": "max",
                         "factor": 0.5, "patience": 6},
        "loaders": {
            "dataset": "StandardHDF5Dataset",
            "batch_size": a.batch_size,
            "num_workers": a.num_workers,
            "raw_internal_path": "raw",
            "label_internal_path": label_path,
            "global_normalization": False,
            "train": {
                "file_paths": train_files,
                "slice_builder": {
                    "name": "FilterSliceBuilder",
                    "patch_shape": patch,
                    # 50 % overlap between neighbouring training patches
                    "stride_shape": [max(1, p // 2) for p in patch],
                    # keep patches with >= 0.5 % vessel voxels, plus 5 % of the near-empty ones
                    "threshold": 0.005,
                    "slack_acceptance": 0.05,
                },
                "transformer": train_transforms(),
            },
            "val": {
                "file_paths": val_files,
                "slice_builder": {"name": "FilterSliceBuilder", "patch_shape": patch, "stride_shape": patch,
                                  "threshold": 0.005, "slack_acceptance": 0.05},
                "transformer": eval_transforms(),
            },
        },
    }


def test_config(task, fold, test_files, a, output_dir):
    """Prediction config: runs the best checkpoint of the fold over whole scans, patch by patch."""
    n_out = 2 if task == "binary" else N_CLASSES
    patch = list(a.patch)
    # The halo is extra context read around each patch and thrown away afterwards, which avoids
    # visible seams between patches. A multiple of 4 keeps patch + 2*halo divisible by 8,
    # as the 4-level U-Net requires.
    halo = [max(4, 4 * round(p / 32)) for p in patch]
    return {
        "model_path": str(Path(a.checkpoints) / task / f"fold{fold}" / "best_checkpoint.pytorch"),
        "model": model_cfg(n_out, a.f_maps),
        # save_segmentation: store the predicted class per voxel (argmax), not probabilities
        "predictor": {"name": "StandardPredictor", "save_segmentation": True},
        "loaders": {
            "dataset": "StandardHDF5Dataset",
            "batch_size": 1,
            "num_workers": a.num_workers,
            "raw_internal_path": "raw",
            "global_normalization": False,
            "output_dir": output_dir,
            "test": {
                "file_paths": test_files,
                "slice_builder": {"name": "SliceBuilder", "patch_shape": patch, "stride_shape": patch,
                                  "halo_shape": halo},
                "transformer": eval_transforms(with_label=False),
            },
        },
    }


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="output folder of prepare_data.py")
    ap.add_argument("--out", default="configs")
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--predictions", default="predictions")
    ap.add_argument("--tasks", nargs="+", default=["binary", "multiclass"], choices=["binary", "multiclass"])
    ap.add_argument("--patch", type=int, nargs=3, default=[64, 160, 160], help="patch shape Z Y X")
    ap.add_argument("--f-maps", type=int, nargs="+", default=[32, 64, 128, 256])
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--iters", type=int, default=30000, help="max training iterations")
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--lr", type=float, default=2e-4)
    a = ap.parse_args()

    # Each U-Net level halves the patch size, so every dimension must be divisible by 2^(levels-1).
    depth_factor = 2 ** (len(a.f_maps) - 1)
    if any(p % depth_factor for p in a.patch):
        ap.error(f"every patch dimension must be divisible by {depth_factor} for {len(a.f_maps)} U-Net levels")

    data = Path(a.data).resolve()
    splits = json.loads((data / "splits.json").read_text())
    unlabelled = [str(data / "unlabelled" / f"{c}.h5") for c in splits["unlabelled"]]
    out = Path(a.out)

    for task in a.tasks:
        (out / task).mkdir(parents=True, exist_ok=True)
        for fold in splits["folds"]:
            k = fold["fold"]
            train = [str(data / "labelled" / f"{c}.h5") for c in fold["train"]]
            val = [str(data / "labelled" / f"{c}.h5") for c in fold["val"]]
            cfgs = {
                f"train_fold{k}.yaml": train_config(task, k, train, val, a),
                f"test_fold{k}.yaml": test_config(task, k, val, a, str(Path(a.predictions) / task / f"fold{k}")),
            }
            if unlabelled:
                cfgs[f"test_unlabelled_fold{k}.yaml"] = test_config(
                    task, k, unlabelled, a, str(Path(a.predictions) / task / f"unlabelled_fold{k}"))
            for name, cfg in cfgs.items():
                with open(out / task / name, "w") as f:
                    yaml.dump(cfg, f, Dumper=NoAliasDumper, sort_keys=False, default_flow_style=None, width=120)
        print(f"wrote configs for '{task}' ({len(splits['folds'])} folds) to {out / task}")


if __name__ == "__main__":
    main()
