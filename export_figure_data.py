from pathlib import Path
import h5py, numpy as np
out = {}
def proj(label, raw, axis):
    w = np.where(label > 0, raw, -1e9); idx = w.argmax(axis=axis)
    lab = np.take_along_axis(label, np.expand_dims(idx, axis), axis).squeeze(axis)
    lab[(label > 0).sum(axis=axis) == 0] = 0
    return lab.astype(np.uint8)
for cid in ["mr_001", "mr_003", "mr_012"]:
    with h5py.File(f"data_h5/labelled/{cid}.h5", "r") as f:
        raw = f["raw"][()]; gt = f["label"][()]
    preds = {}
    for task in ("binary", "multiclass"):
        hits = sorted(Path("predictions", task).glob(f"fold*/{cid}_predictions.h5"))
        if hits:
            with h5py.File(hits[0], "r") as f:
                preds[task] = np.squeeze(f["predictions"][()]).astype(np.uint8)
    for axis, view in ((0, "top"), (1, "front")):
        out[f"{cid}_{view}_raw"] = raw.max(axis=axis).astype(np.float16)
        out[f"{cid}_{view}_gt"] = proj(gt, raw, axis)
        for task, p in preds.items():
            out[f"{cid}_{view}_{task}"] = proj(p, raw, axis)
    print(cid, "done", list(preds))
np.savez_compressed("figure_data.npz", **out)
print("wrote figure_data.npz")
