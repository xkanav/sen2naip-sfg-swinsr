"""Unpack SEN2NAIP v1 cross-sensor (2,851 pairs) into compact arrays + a fixed split.

Outputs (in --out):
  lr.npy        uint16 [N, 4, 121, 121]   Sentinel-2 L2A B04,B03,B02,B08 (reflectance x 10000)
  hr.npy        uint8  [N, 4, 484, 484]   NAIP (histogram-matched to S2), R,G,B,NIR
  meta.csv      one row per pair (roi folder, ids, dates, sun angles, bounds, split)
  split.json    {"train": [...], "test": [...]} indices into the arrays

Scaling used everywhere downstream (as in the dataset card): LR/10000, HR/255.
"""
import argparse
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import rasterio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-test", type=int, default=571)  # SFG-SwinSR: 2,280 train / 571 test
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    if args.stats_only:
        write_norm(out)
        return
    raw = out / "raw"
    if not raw.exists():
        print("unzipping ...", flush=True)
        with zipfile.ZipFile(args.zip) as z:
            z.extractall(raw)

    rois = sorted({p.parent for p in raw.rglob("lr.tif") if (p.parent / "hr.tif").exists()})
    print(f"found {len(rois)} ROI folders with lr.tif + hr.tif", flush=True)

    lrs, hrs, rows = [], [], []
    for i, d in enumerate(rois):
        with rasterio.open(d / "lr.tif") as s:
            lr = s.read()
            lr_dtype = s.dtypes[0]
        with rasterio.open(d / "hr.tif") as s:
            hr = s.read()
            hr_dtype = s.dtypes[0]
        if i == 0:
            print(f"lr {lr.shape} {lr_dtype} | hr {hr.shape} {hr_dtype}", flush=True)
        if lr.shape != (4, 121, 121) or hr.shape != (4, 484, 484):
            print(f"SKIP {d}: lr {lr.shape} hr {hr.shape}", flush=True)
            continue
        meta = {}
        if (d / "metadata.json").exists():
            meta = json.load(open(d / "metadata.json"))
        lrs.append(lr.astype(np.uint16))
        hrs.append(hr.astype(np.uint8))
        rows.append({"folder": d.name, **{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in meta.items()}})
        if (i + 1) % 500 == 0:
            print(f"  read {i + 1}/{len(rois)}", flush=True)

    lr_arr = np.stack(lrs)
    hr_arr = np.stack(hrs)
    np.save(out / "lr.npy", lr_arr)
    np.save(out / "hr.npy", hr_arr)
    n = len(rows)

    # Split: use the dataset's own test flag if it exists and is ~20%; otherwise a fixed seeded split.
    keys = set().union(*[r.keys() for r in rows])
    test_key = next((k for k in ("test", "split", "is_test") if k in keys), None)
    flagged = None
    if test_key is not None:
        flagged = [i for i, r in enumerate(rows) if str(r.get(test_key)).lower() in ("true", "1", "test")]
        print(f"metadata field '{test_key}' marks {len(flagged)} test pairs", flush=True)
    if flagged and 0.15 * n <= len(flagged) <= 0.25 * n:
        test_idx = sorted(flagged)
        split_source = f"metadata:{test_key}"
    else:
        rng = np.random.default_rng(args.split_seed)
        test_idx = sorted(rng.choice(n, size=args.n_test, replace=False).tolist())
        split_source = f"random(seed={args.split_seed}, n_test={args.n_test})"
    test_set = set(test_idx)
    train_idx = [i for i in range(n) if i not in test_set]
    json.dump({"train": train_idx, "test": test_idx, "source": split_source}, open(out / "split.json", "w"))

    import csv
    for i, r in enumerate(rows):
        r["split"] = "test" if i in test_set else "train"
    cols = sorted(set().union(*[r.keys() for r in rows]))
    with open(out / "meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print(f"N={n} train={len(train_idx)} test={len(test_idx)} split={split_source}")
    print(f"metadata keys: {sorted(keys)}")
    lr_f = lr_arr.astype(np.float32) / 10000.0
    hr_f = hr_arr.astype(np.float32) / 255.0
    for b, name in enumerate("RGBN"):
        print(f"band {name}: LR/10000 mean {lr_f[:, b].mean():.4f} p99 {np.percentile(lr_f[:, b], 99):.4f} max {lr_f[:, b].max():.4f}"
              f" | HR/255 mean {hr_f[:, b].mean():.4f} p99 {np.percentile(hr_f[:, b], 99):.4f} max {hr_f[:, b].max():.4f}")


    write_norm(out)


def write_norm(out):
    """Per-band z-score stats from the TRAIN split only (as SFG-SwinSR's 'standard' normalization).
    LR = clip(LR/10000, 0, 1) (6 images carry saturated values up to 6.5); HR = HR/255.
    NAIP/255 is ~3.8x brighter than S2 reflectance, so LR and HR get separate stats."""
    split = json.load(open(out / "split.json"))
    tr = np.array(split["train"])
    lr = np.clip(np.load(out / "lr.npy", mmap_mode="r")[tr].astype(np.float64) / 10000.0, 0, 1)
    hr = np.load(out / "hr.npy", mmap_mode="r")[tr].astype(np.float64) / 255.0
    norm = {"lr_mean": lr.mean((0, 2, 3)).tolist(), "lr_std": lr.std((0, 2, 3)).tolist(),
            "hr_mean": hr.mean((0, 2, 3)).tolist(), "hr_std": hr.std((0, 2, 3)).tolist(),
            "lr_scale": 10000.0, "lr_clip": [0.0, 1.0], "hr_scale": 255.0}
    json.dump(norm, open(out / "norm.json", "w"), indent=1)
    print("norm.json:", json.dumps(norm))


if __name__ == "__main__":
    main()
