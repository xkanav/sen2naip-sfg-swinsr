"""Evaluate bicubic or a trained checkpoint on the full 121->484 test images.

Metrics per image, on [0,1] data (LR/10000, HR/255), outputs clamped to [0,1]:
  PSNR (data_range 1), SSIM (skimage, channel_axis, data_range 1 - same call as SFG-SwinSR), MAE
for RGBN (4 bands, the SFG-SwinSR setting) and RGB. Writes per-image CSV + summary JSON.
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity

from models import build_model, forward
from train import Norm


def metrics(sr, hr):
    sr = np.clip(sr, 0, 1).astype(np.float64)
    hr = hr.astype(np.float64)
    out = {}
    for name, bands in (("rgbn", [0, 1, 2, 3]), ("rgb", [0, 1, 2])):
        a, b = sr[bands], hr[bands]
        mse = np.mean((a - b) ** 2)
        out[f"psnr_{name}"] = float(10 * np.log10(1.0 / mse))
        out[f"ssim_{name}"] = float(structural_similarity(b.transpose(1, 2, 0), a.transpose(1, 2, 0), data_range=1.0, channel_axis=-1))
        out[f"mae_{name}"] = float(np.mean(np.abs(a - b)))
        # brightness-corrected PSNR: remove each band's mean offset per image (isolates detail from radiometry)
        a_bc = a + (b.mean(axis=(1, 2), keepdims=True) - a.mean(axis=(1, 2), keepdims=True))
        out[f"psnr_{name}_bc"] = float(10 * np.log10(1.0 / np.mean((a_bc - b) ** 2)))
        out[f"cpsnr_{name}"] = cpsnr(a, b)
    return out


def cpsnr(sr, hr, m=4):
    """PROBA-V-style cPSNR (Martens et al., 2019): crop an m-pixel border from SR, try every integer shift of the
    HR window within +/-m px, remove each band's mean brightness offset, keep the best PSNR.
    m=4 HR px = one Sentinel-2 pixel (the measured misregistration in SEN2NAIP)."""
    H, W = sr.shape[-2:]
    s = sr[:, m:H - m, m:W - m]
    best = np.inf
    for u in range(2 * m + 1):
        for v in range(2 * m + 1):
            d = hr[:, u:u + H - 2 * m, v:v + W - 2 * m] - s
            d = d - d.mean(axis=(1, 2), keepdims=True)
            best = min(best, float(np.mean(d * d)))
    return float(10 * np.log10(1.0 / best))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--method", required=True, help="'bicubic', 'bicubic_raw', or a run dir containing final.pt/args.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="final.pt")
    ap.add_argument("--subset", choices=["test", "train"], default="test")
    args = ap.parse_args()

    split = json.load(open(os.path.join(args.data, "split.json")))
    idx = split[args.subset]
    lr_all = np.load(os.path.join(args.data, "lr.npy"), mmap_mode="r")
    hr_all = np.load(os.path.join(args.data, "hr.npy"), mmap_mode="r")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    norm = Norm(args.data, dev)
    model = None
    if args.method not in ("bicubic", "bicubic_raw"):
        a = json.load(open(os.path.join(args.method, "args.json")))
        model = build_model(a["model"], pretrained=False, img_size=a["crop"]).to(dev).eval()
        model.load_state_dict(torch.load(os.path.join(args.method, args.ckpt), map_location=dev))

    rows = []
    with torch.no_grad():
        for k in idx:
            hr = np.asarray(hr_all[k], dtype=np.float32) / 255.0
            if args.method == "bicubic_raw":  # no radiometric matching: LR/10000 vs NAIP/255 (reference only)
                lr = torch.from_numpy(np.clip(np.asarray(lr_all[k], dtype=np.float32) / 10000.0, 0, 1))[None].to(dev)
                sr = F.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False)
            else:
                lr = torch.from_numpy(norm.lr_np(lr_all[k]))[None].to(dev)
                if model is None:  # Bicubic: fixed formula, nothing learned. Applied in the same per-band normalised
                    # space the models see (fixed train-split mean/std from norm.json), then mapped to HR units,
                    # as in SFG-SwinSR's pipeline. This is the 21.03 dB row of the report.
                    sr = norm.to_hr(F.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False))
                else:
                    sr = norm.to_hr(forward(model, lr).float())
            sr = sr[0, :, : hr.shape[1], : hr.shape[2]].float().cpu().numpy()
            rows.append({"index": k, **metrics(sr, hr)})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    summ = {m: float(np.mean([r[m] for r in rows])) for m in rows[0] if m != "index"}
    summ |= {"n": len(rows), "method": args.method, "ckpt": args.ckpt, "subset": args.subset}
    json.dump(summ, open(args.out + ".json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
