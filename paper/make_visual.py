"""Report Figure 2: one test image (median gain), full view + centre zoom. Left to right: Sentinel-2 input, bicubic,
re-run SOTA (Baseline), Variant C (warm start + Spectral Head + GRC), NAIP ground truth."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

k = 2323
panels = [("Sentinel2", "Sentinel-2 input (10 m)"), ("Bicubic", "Bicubic\n19.75 dB / 0.685"),
          ("SOTA", "SFG-SwinSR baseline\n21.10 dB / 0.733"), ("Ours", "Variant C\n21.54 dB / 0.736"),
          ("NAIP", "NAIP ground truth (2.5 m)")]
fig, axes = plt.subplots(2, 5, figsize=(10, 4.3), dpi=200, gridspec_kw=dict(hspace=0.04, wspace=0.03))
for j, (n, t) in enumerate(panels):
    im = Image.open(f"img/img{k}_{n}.png")
    axes[0, j].imshow(im)
    axes[0, j].set_title(t, fontsize=8.5, color="#191919")
    c0 = (484 - 128) // 2
    axes[1, j].imshow(im.crop((c0, c0, c0 + 128, c0 + 128)), interpolation="nearest")
    for a in axes[:, j]:
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_color("#cccccc")
axes[0, 0].set_ylabel("full image", fontsize=8)
axes[1, 0].set_ylabel("centre zoom", fontsize=8)
fig.savefig("img/visual.png", bbox_inches="tight", pad_inches=0.02)
