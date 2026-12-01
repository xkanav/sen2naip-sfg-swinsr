"""Train Swin2SR / SFG-SwinSR on SEN2NAIP v1 cross-sensor (RGBN, x4).

Recipe copied from the SFG-SwinSR repo (sen2venus/config.yml + train.py, commit in SFGSwinSR.COMMIT):
  loss  = 1.0*L1 + 0.1*SSIM(win 5) + 0.05*Sobel-edge L1 + 0.01*log-FFT-amplitude L1   (on [0,1], clamped)
  AdamW lr 2e-4, wd 1e-4, cosine to 1e-6, batch 4, one random 64x64 LR crop / image / epoch
  (their config runs 200 epochs; we run 50 epochs = 28,500 steps for every model, the default here)
Normalization as in their code: per-band z-score of LR and HR with separate (train-split) stats,
loss/metrics in HR space (NAIP/255 in [0,1]). Differences (identical for every run): no checkpoint
selection on the test set (we evaluate the final epoch), resumable for Slurm time limits.
"""
import argparse
import json
import math
import os
import random
import time

import kornia
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models import MODELS, build_model, forward


class Norm:
    """SFG-SwinSR-style normalization: model sees z-scored LR, predicts z-scored HR;
    loss and metrics are computed after mapping back to HR [0,1] (= NAIP/255)."""

    def __init__(self, data_dir, device="cpu"):
        n = json.load(open(os.path.join(data_dir, "norm.json")))
        t = lambda v: torch.tensor(v, dtype=torch.float32, device=device).view(1, -1, 1, 1)
        self.lm, self.ls, self.hm, self.hs = t(n["lr_mean"]), t(n["lr_std"]), t(n["hr_mean"]), t(n["hr_std"])
        self.np = {k: np.asarray(n[k], dtype=np.float32)[:, None, None] for k in ("lr_mean", "lr_std")}

    def lr_np(self, lr_raw):  # uint16 array [C,h,w] -> z-scored float32
        x = np.clip(np.asarray(lr_raw, dtype=np.float32) / 10000.0, 0.0, 1.0)
        return (x - self.np["lr_mean"]) / self.np["lr_std"]

    def to_hr(self, z):  # model output (HR z-space) -> HR [0,1] space
        return z * self.hs + self.hm


class CropDataset(Dataset):
    def __init__(self, data_dir, idx, crop=64, scale=4):
        self.lr = np.load(os.path.join(data_dir, "lr.npy"), mmap_mode="r")
        self.hr = np.load(os.path.join(data_dir, "hr.npy"), mmap_mode="r")
        self.norm = Norm(data_dir)
        self.idx, self.crop, self.scale = list(idx), crop, scale

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        k = self.idx[i]
        c, s = self.crop, self.scale
        h = self.lr.shape[-1]
        y, x = random.randint(0, h - c), random.randint(0, h - c)
        lr = self.norm.lr_np(self.lr[k, :, y:y + c, x:x + c])
        hr = np.asarray(self.hr[k, :, y * s:(y + c) * s, x * s:(x + c) * s], dtype=np.float32) / 255.0
        return torch.from_numpy(lr), torch.from_numpy(hr)


class DetailGuidedSRLoss(nn.Module):
    def __init__(self, l1=1.0, ssim=0.1, edge=0.05, freq=0.01, window=5):
        super().__init__()
        self.w = (l1, ssim, edge, freq)
        self.ssim = kornia.losses.SSIMLoss(window_size=window, reduction="mean")

    def forward(self, sr, hr):
        sr, hr = sr.clamp(0, 1), hr.clamp(0, 1)
        l1 = F.l1_loss(sr, hr)
        ss = self.ssim(sr, hr)
        edge = F.l1_loss(kornia.filters.sobel(sr.mean(1, keepdim=True)), kornia.filters.sobel(hr.mean(1, keepdim=True)))
        fq = F.l1_loss(torch.log1p(torch.fft.rfft2(sr, norm="ortho").abs()), torch.log1p(torch.fft.rfft2(hr, norm="ortho").abs()))
        return self.w[0] * l1 + self.w[1] * ss + self.w[2] * edge + self.w[3] * fq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--eta-min", type=float, default=1e-6)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", choices=["none", "bf16"], default="none")
    ap.add_argument("--max-minutes", type=float, default=1e9, help="exit cleanly after this wall time (resume later)")
    ap.add_argument("--max-iters", type=int, default=0, help="smoke test: stop after N iterations")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    split = json.load(open(os.path.join(args.data, "split.json")))
    ds = CropDataset(args.data, split["train"], crop=args.crop)

    def worker_init(wid):
        s = torch.initial_seed() % 2**32
        random.seed(s + wid); np.random.seed((s + wid) % 2**32)

    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True,
                    drop_last=False, worker_init_fn=worker_init, persistent_workers=args.workers > 0)

    ckpt_path = os.path.join(args.out, "latest.pt")
    resuming = os.path.exists(ckpt_path)
    model = build_model(args.model, pretrained=(args.pretrained and not resuming), img_size=args.crop).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.eta_min)
    crit = DetailGuidedSRLoss().to(dev)
    norm = Norm(args.data, dev)
    start = 0
    if resuming:
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start = ck["epoch"] + 1
        torch.set_rng_state(ck["rng_cpu"]); torch.cuda.set_rng_state(ck["rng_cuda"])
        random.setstate(ck["rng_py"]); np.random.set_state(ck["rng_np"])
        print(f"resumed from epoch {ck['epoch']}", flush=True)
    print(f"model={args.model} pretrained={args.pretrained} params={n_params / 1e6:.2f}M train_pairs={len(ds)} "
          f"iters/epoch={len(dl)} gpu={torch.cuda.get_device_name(0)}", flush=True)
    json.dump(vars(args) | {"params": n_params}, open(os.path.join(args.out, "args.json"), "w"), indent=1)

    t0 = time.time()
    it = 0
    for ep in range(start, args.epochs):
        model.train()
        tl, te = 0.0, time.time()
        for lr, hr in dl:
            lr, hr = lr.to(dev, non_blocking=True), hr.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp == "bf16"):
                sr = forward(model, lr)
            loss = crit(norm.to_hr(sr.float()), hr)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += loss.item()
            it += 1
            if args.max_iters and it >= args.max_iters:
                dt = time.time() - t0
                print(f"SMOKE: {it} iters in {dt:.1f}s -> {dt / it:.3f}s/iter, est. epoch {dt / it * len(dl) / 60:.1f} min, "
                      f"est. {args.epochs} epochs {dt / it * len(dl) * args.epochs / 3600:.1f} h | loss {loss.item():.4f} | "
                      f"max mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
                return
        sched.step()
        if not math.isfinite(tl):
            raise RuntimeError("non-finite loss")
        print(f"epoch {ep + 1}/{args.epochs} loss {tl / len(dl):.5f} lr {opt.param_groups[0]['lr']:.2e} "
              f"time {time.time() - te:.0f}s", flush=True)
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
              "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
              "rng_py": random.getstate(), "rng_np": np.random.get_state()}
        torch.save(ck, ckpt_path + ".tmp"); os.replace(ckpt_path + ".tmp", ckpt_path)
        if (time.time() - t0) / 60 > args.max_minutes and ep + 1 < args.epochs:
            print("time budget reached; exiting for resubmission", flush=True)
            return
    torch.save(model.state_dict(), os.path.join(args.out, "final.pt"))
    open(os.path.join(args.out, "DONE"), "w").write("ok\n")
    print("training complete", flush=True)


if __name__ == "__main__":
    main()
