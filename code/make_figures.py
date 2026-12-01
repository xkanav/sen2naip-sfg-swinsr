"""Visual comparison figures on test images: LR input | Bicubic | SOTA | Ours | NAIP ground truth.

For each selected test image writes
  <out>/img<idx>_row.png    full 484x484 panels side by side, PSNR/SSIM in each label
  <out>/img<idx>_zoom.png   the same panels, 128x128 HR crop enlarged 2x (fine detail)
  <out>/img<idx>_<name>.png every panel on its own (for slides)
  <out>/img<idx>_sr.npz     raw 4-band predictions in [0,1] (bicubic / each model / gt)
and <out>/comparison_grid.png stacking all rows (+ zoom rows).
Display: true-colour RGB, 2-98 % stretch taken from the NAIP ground truth and applied identically
to every panel of that image (the LR input gets its own stretch, it is in different units).

Selection (honest): if per-image result CSVs exist for the two models, picks the images with the
largest gain, median gain and smallest gain (ours - SOTA PSNR); otherwise the first --n test images.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from evaluate import metrics
from models import build_model, forward
from train import Norm


def load(run_dir, ckpt, dev):
    a = json.load(open(os.path.join(run_dir, "args.json")))
    m = build_model(a["model"], pretrained=False, img_size=a["crop"]).to(dev).eval()
    p = os.path.join(run_dir, ckpt)
    if not os.path.exists(p):
        p = os.path.join(run_dir, "latest.pt")
        print(f"[warn] {ckpt} missing in {run_dir}, using latest.pt (training not finished)")
    sd = torch.load(p, map_location=dev, weights_only=False)
    m.load_state_dict(sd["model"] if "model" in sd else sd)
    return m


def to_rgb8(x, lo, hi):  # x [C,H,W] float -> uint8 HxWx3 using per-band stretch lo/hi
    rgb = (x[:3] - lo[:, None, None]) / (hi - lo)[:, None, None]
    return (np.clip(rgb, 0, 1).transpose(1, 2, 0) * 255).round().astype(np.uint8)


def labelled(img, text, font):
    w, h = img.size
    canvas = Image.new("RGB", (w, h + 26), "white")
    canvas.paste(img, (0, 26))
    ImageDraw.Draw(canvas).text((4, 4), text, fill="black", font=font)
    return canvas


def hcat(imgs, gap=6):
    w = sum(i.width for i in imgs) + gap * (len(imgs) - 1)
    out = Image.new("RGB", (w, max(i.height for i in imgs)), "white")
    x = 0
    for i in imgs:
        out.paste(i, (x, 0)); x += i.width + gap
    return out


def vcat(imgs, gap=10):
    out = Image.new("RGB", (max(i.width for i in imgs), sum(i.height for i in imgs) + gap * (len(imgs) - 1)), "white")
    y = 0
    for i in imgs:
        out.paste(i, (0, y)); y += i.height + gap
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="label=run_dir, e.g. SOTA=runs/sfg_scratch_s0 Ours=runs/sfg_pre_s0")
    ap.add_argument("--results", default=None, help="results dir with per-image CSVs (used for image selection)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--ckpt", default="final.pt")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    split = json.load(open(os.path.join(args.data, "split.json")))
    lr_all = np.load(os.path.join(args.data, "lr.npy"), mmap_mode="r")
    hr_all = np.load(os.path.join(args.data, "hr.npy"), mmap_mode="r")
    norm = Norm(args.data, dev)
    runs = [r.split("=", 1) for r in args.runs]
    models = {lab: load(d, args.ckpt, dev) for lab, d in runs}

    # --- choose images
    picks = [(k, "") for k in split["test"][: args.n]]
    if args.results and len(runs) >= 2:
        f = [os.path.join(args.results, os.path.basename(d.rstrip("/")) + ".csv") for _, d in runs[-2:]]
        if all(os.path.exists(x) for x in f):
            a, b = (pd.read_csv(x).set_index("index")["psnr_rgbn"] for x in f)
            gain = (b - a).sort_values()  # last run minus second-to-last (Ours - SOTA)
            k3 = max(1, args.n // 3)
            mid = len(gain) // 2
            sel = [(i, "largest gain") for i in gain.index[-k3:][::-1]] + \
                  [(i, "median gain") for i in gain.index[mid - k3 // 2: mid - k3 // 2 + k3]] + \
                  [(i, "smallest gain") for i in gain.index[:k3]]
            picks = [(int(i), f"{tag}: {gain[i]:+.2f} dB") for i, tag in sel]
    print("images:", picks)

    try:
        font = ImageFont.load_default(size=16)
    except TypeError:
        font = ImageFont.load_default()
    rows = []
    with torch.no_grad():
        for k, why in picks:
            hr = np.asarray(hr_all[k], dtype=np.float32) / 255.0
            lr_refl = np.clip(np.asarray(lr_all[k], dtype=np.float32) / 10000.0, 0, 1)
            lr = torch.from_numpy(norm.lr_np(lr_all[k]))[None].to(dev)
            preds = {"Bicubic": norm.to_hr(F.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False))}
            for lab, m in models.items():
                preds[lab] = norm.to_hr(forward(m, lr).float())
            preds = {n: np.clip(p[0].float().cpu().numpy(), 0, 1) for n, p in preds.items()}

            lo, hi = np.percentile(hr[:3], 2, axis=(1, 2)), np.percentile(hr[:3], 98, axis=(1, 2))
            llo, lhi = np.percentile(lr_refl[:3], 2, axis=(1, 2)), np.percentile(lr_refl[:3], 98, axis=(1, 2))
            lr_up = np.repeat(np.repeat(lr_refl, 4, 1), 4, 2)  # nearest x4, shows true input pixels
            panels = [("Sentinel-2 input (10 m)", to_rgb8(lr_up, llo, lhi))]
            for n, p in preds.items():
                mt = metrics(p, hr)
                panels.append((f"{n}  {mt['psnr_rgbn']:.2f} dB / {mt['ssim_rgbn']:.3f}", to_rgb8(p, lo, hi)))
            panels.append(("NAIP ground truth (2.5 m)", to_rgb8(hr, lo, hi)))

            for title, arr in panels:
                Image.fromarray(arr).save(os.path.join(args.out, f"img{k}_{title.split()[0].replace('-', '')}.png"))
            np.savez_compressed(os.path.join(args.out, f"img{k}_sr.npz"), gt=hr, **{n.replace(" ", "_"): p for n, p in preds.items()})

            row = hcat([labelled(Image.fromarray(a), t, font) for t, a in panels])
            y0 = x0 = (484 - 128) // 2
            zoom = hcat([labelled(Image.fromarray(a[y0:y0 + 128, x0:x0 + 128]).resize((256, 256), Image.NEAREST), t.split("  ")[0], font)
                         for t, a in panels])
            head = Image.new("RGB", (row.width, 24), "white")
            ImageDraw.Draw(head).text((4, 4), f"test image {k}" + (f"  ({why})" if why else ""), fill="black", font=font)
            row = vcat([head, row], gap=0)
            row.save(os.path.join(args.out, f"img{k}_row.png"))
            zoom.save(os.path.join(args.out, f"img{k}_zoom.png"))
            rows += [row, zoom]
            print(f"img {k}: " + ", ".join(t for t, _ in panels[1:-1]), flush=True)
    vcat(rows, gap=18).save(os.path.join(args.out, "comparison_grid.png"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
