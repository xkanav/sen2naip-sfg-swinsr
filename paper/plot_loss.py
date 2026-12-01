"""Training-loss curves of the four 50-epoch runs, parsed from the Slurm logs."""
import re, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logdir = sys.argv[1]
runs = {  # label: (log file, run tag)
    "Baseline: SFG-SwinSR (random init)": ("s2n-short-18802.out", "sfg_scratch_e50_s1"),
    "Variant A: + warm start": ("s2n-short-18790.out", "sfg_pre_e50_s1"),
    "Variant B: + Spectral Refinement Head": ("s2n-short-18819.out", "sfgh_pre_e50_s1"),
    "Variant C: + GRC": ("s2n-short-18819.out", "sfghr_pre_e50_s1"),
}
colors = ["#666666", "#257de0", "#00b894", "#f47230"]
fig, ax = plt.subplots(figsize=(6.4, 2.9), dpi=200)
for (lab, (f, tag)), c, dy in zip(runs.items(), colors, [0, 4, -5, 0]):
    txt = open(f"{logdir}/{f}").read()
    sec = txt.split(f"=== {tag} start")[1].split(f"=== {tag} end")[0]
    ys = [float(m) for m in re.findall(r"epoch \d+/50 loss ([\d.]+)", sec)]
    assert len(ys) == 50, (tag, len(ys))
    ax.plot(range(1, 51), ys, color=c, lw=2, label=lab)
    ax.annotate(f"{ys[-1]:.4f}", (50, ys[-1]), xytext=(4, dy), textcoords="offset points", va="center", fontsize=7, color="#191919")
    print(lab, ys[0], ys[-1])
ax.set_xlabel("Epoch", fontsize=8); ax.set_ylabel("Training loss", fontsize=8)
ax.tick_params(labelsize=7, colors="#666666")
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#bbbbbb")
ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_xlim(1, 56)
ax.legend(fontsize=7, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig("img/train_loss.png")
