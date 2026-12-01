"""Collect results/*.csv into the results table (mean ± sd over seeds, gain over bicubic) and print paired
per-image tests (bootstrap CI, Wilcoxon) for every comparison in the report. Rows whose CSV is absent are skipped."""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

res = sys.argv[1] if len(sys.argv) > 1 else "/scratch/" + os.environ["USER"] + "/sen2naip/results"
runs = {}
for f in sorted(glob.glob(os.path.join(res, "*.csv"))):
    name = os.path.basename(f)[:-4]
    if name == "bicubic_raw":
        continue
    cfg = re.sub(r"_s\d+$", "", name)
    runs.setdefault(cfg, []).append(pd.read_csv(f).set_index("index").sort_index())

metrics = [m for m in ["psnr_rgbn", "ssim_rgbn", "mae_rgbn", "psnr_rgb", "ssim_rgb", "psnr_rgbn_bc", "cpsnr_rgbn"]
           if all(m in d.columns for dfs in runs.values() for d in dfs)]
bic = runs["bicubic"][0]
rows = []
for cfg, dfs in runs.items():
    per_seed = np.array([[d[m].mean() for m in metrics] for d in dfs])
    r = {"config": cfg, "seeds": len(dfs)}
    for j, m in enumerate(metrics):
        r[m] = f"{per_seed[:, j].mean():.4f} ± {per_seed[:, j].std(ddof=1) if len(dfs) > 1 else 0:.4f}"
    r["dPSNR_vs_bicubic"] = f"{per_seed[:, 0].mean() - bic['psnr_rgbn'].mean():+.3f}"
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))


def paired(a, b, label, m="psnr_rgbn"):
    if a not in runs or b not in runs:
        return
    if m == "psnr_rgbn":
        for extra, tag in (("psnr_rgbn_bc", "brightness-corrected"), ("cpsnr_rgbn", "cPSNR")):
            if extra in metrics:
                paired(a, b, f"{label} [{tag}]", extra)
    A = pd.concat([d[m] for d in runs[a]], axis=1).mean(axis=1)  # seed-averaged per image
    B = pd.concat([d[m] for d in runs[b]], axis=1).mean(axis=1)
    d = (A - B).dropna()
    rng = np.random.default_rng(0)
    boot = [rng.choice(d.values, len(d)).mean() for _ in range(10000)]
    p = wilcoxon(d.values).pvalue
    print(f"\n{label}: mean ΔPSNR {d.mean():+.4f} dB, 95% bootstrap CI [{np.percentile(boot, 2.5):+.4f}, "
          f"{np.percentile(boot, 97.5):+.4f}], Wilcoxon p={p:.2e}, images improved {(d > 0).mean():.1%} (n={len(d)})")


# report names (Table 2): Baseline, Variants A-C, Final; Section 9 ablations; Section 5 other models
LABELS = {"bicubic": "Bicubic", "sfg_scratch_e50": "Baseline: SFG-SwinSR, re-run as published",
          "sfg_pre_e50": "Variant A: + warm start", "sfgh_pre_e50": "Variant B: + Spectral Refinement Head",
          "sfghr_pre_e50": "Variant C: + GRC", "sfghru_pre_e50": "Final: + reworked PixelShuffle upsampler",
          "sfgu_pre_e50": "Variant A + reworked upsampler only",
          "sfg_w16_pre_e50": "[Sec. 9] 16x16 windows", "sfg_d8_pre_e50": "[Sec. 9] 8 Swin blocks",
          "swin2sr_pre_e50": "[Sec. 9] plain feed-forward", "sfg_tconv_pre_e50": "[Sec. 9] transposed conv",
          "edsr_scratch_e50": "EDSR", "rcan_scratch_e50": "RCAN", "swin2sr_scratch_e50": "Swin2SR",
          "swin2mose_scratch_e50": "Swin2-MoSE"}
print("\n" + "\n".join(f"{c:24s} {LABELS.get(c, '')}" for c in runs))

paired("sfg_pre_e50", "sfg_scratch_e50", "Variant A (warm start) vs Baseline")
paired("sfgh_pre_e50", "sfg_pre_e50", "Variant B (+ Spectral Head) vs Variant A")
paired("sfghr_pre_e50", "sfgh_pre_e50", "Variant C (+ GRC) vs Variant B")
paired("sfghr_pre_e50", "sfg_scratch_e50", "Variant C vs Baseline")
paired("sfghru_pre_e50", "sfghr_pre_e50", "Final (+ reworked upsampler) vs Variant C")
paired("sfghru_pre_e50", "sfg_scratch_e50", "Final vs Baseline (re-run SOTA)")
paired("sfgu_pre_e50", "sfg_pre_e50", "reworked upsampler alone vs Variant A")
for abl in ("sfg_w16_pre_e50", "sfg_d8_pre_e50", "swin2sr_pre_e50", "sfg_tconv_pre_e50"):  # Section 9
    paired(abl, "sfg_pre_e50", f"{LABELS[abl]} vs Variant A")
for other in ("edsr_scratch_e50", "rcan_scratch_e50", "swin2sr_scratch_e50", "swin2mose_scratch_e50"):  # Section 5
    paired(other, "sfg_scratch_e50", f"{LABELS[other]} vs Baseline")
