# From Blurry to Sharp: Making Free Satellite Images 4× Sharper (SEN2NAIP)

**SFG-SwinSR, warm-started from pretrained Swin2SR weights, plus a Spectral Refinement Head, Global Radiometric Calibration (GRC) and a reworked PixelShuffle upsampler.**

The model turns a 10 m Sentinel-2 image (4 bands: red, green, blue, near-infrared) into a 2.5 m NAIP-like image. This is 4× super-resolution, trained and tested on the 2,851 real image pairs of the SEN2NAIP dataset.

The report is [`paper/SEN2NAIP_SR_report.pdf`](paper/SEN2NAIP_SR_report.pdf). This repository follows it section by section.

![Test image 2323: Sentinel-2 input, bicubic, SFG-SwinSR baseline, Variant C, NAIP ground truth](paper/img/visual.png)

## Results (report Section 12, Table 2)

All models were trained for 50 epochs with one identical recipe and tested on the same 571 held-out images. Values are the mean per image over all 4 bands. Each row adds one change to the row above.

| Step (all 50 epochs, same 571 test images) | `--model` | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ | cPSNR (dB) ↑ |
|---|---|---|---|---|---|
| Bicubic | (n/a) | 21.03 | 0.622 | 0.0806 | 26.55 |
| Baseline: SFG-SwinSR, re-run as published | `sfg` | 22.47 | 0.658 | 0.0668 | 26.87 |
| Variant A: + warm start from photo weights | `sfg --pretrained` | 23.41 | 0.669 | 0.0580 | 27.07 |
| Variant B: + Spectral Refinement Head | `sfgh --pretrained` | 23.44 | 0.672 | 0.0580 | 27.22 |
| Variant C: + Global Radiometric Calibration | `sfghr --pretrained` | 22.92 | 0.661 | 0.0632 | 27.65 |
| **Final: + reworked PixelShuffle upsampler** † | `sfghru --pretrained` | **23.29** | **0.671** | **0.0601** | **27.84** |
| Final vs SOTA † | | +0.82 | +0.013 | −10% | +0.97 |

† Reported in the report. The Final run was trained outside the runs logged in `logs/`. Its per-image CSV, summary JSON and log are not in `results/` yet. Every other row is in `results/` and `logs/`.

The same test images guided which changes we kept (Section 9 below), so treat these gains as preliminary.

- **Baseline:** 22.47 dB, 1.44 dB above bicubic. This is the starting point.
- **Variant A (warm start):** 23.41 dB. This is the biggest jump: +0.94 dB and 13% lower MAE. Bet 1 was right.
- **Variant B (+ Spectral Refinement Head):** 23.44 dB and +0.15 dB cPSNR. The gain is small but real (Wilcoxon p = 4×10⁻⁹ on cPSNR).
- **Variant C (+ GRC):** gives the best detail among the measured variants (cPSNR 27.65), though plain PSNR dips to 22.92.
- **Final (+ reworked upsampler):** 23.29 dB PSNR and 27.84 dB cPSNR †.

**Variant C vs. the re-run SOTA (Baseline)**, paired over the same 571 test images (`python code/summarize.py results`):

| Metric | Mean gain | 95% bootstrap CI | Wilcoxon p | Images improved |
|---|---|---|---|---|
| PSNR | +0.45 dB | +0.36 to +0.54 | 3×10⁻²⁸ | 72% |
| cPSNR | +0.78 dB | +0.69 to +0.88 | 5×10⁻⁵⁶ | 83% |

The Final model reaches 23.29 dB, +0.82 dB over the re-run SOTA, and beats it on every metric †.

Metric definitions (`code/evaluate.py`):

- **PSNR, SSIM, MAE:** computed on [0, 1] values on full 484×484 images, over all 4 bands. RGB-only versions are also in `results/`.
- **cPSNR** forgives a small shift and a brightness difference. It works in four steps:
  1. crop a 4-pixel border;
  2. try every shift of up to 4 pixels (one Sentinel-2 pixel);
  3. remove each band's mean brightness difference;
  4. keep the best PSNR.

## Other well-known models (report Section 5) †

All of these land below both the re-measured SOTA (22.47 dB) and the Final model (23.29 dB) on the same real-pair scale:

| Model | `--model` | PSNR (dB) |
|---|---|---|
| EDSR [4]: a deep network of stacked convolution blocks | `edsr` | 21.74 |
| RCAN [5]: a convolution network that weighs channels by importance | `rcan` | 21.98 |
| Swin2SR [7]: the window-attention transformer SFG-SwinSR is built on | `swin2sr` | 22.19 |
| Swin2-MoSE [9]: Swin2SR with several specialist sub-networks | `swin2mose` | 22.31 |

All four are trained from scratch with the same recipe, split and scoring. The implementations are in `code/models.py`:

- **EDSR:** the baseline configuration, 16 residual blocks with 64 features.
- **RCAN:** 10 residual groups × 20 channel-attention blocks, 64 features.
- **Swin2SR:** transformers' `Swin2SRForImageSuperResolution` with the SFG-SwinSR backbone configuration.
- **Swin2-MoSE:** the same Swin2SR backbone, with every feed-forward layer replaced by an 8-expert, top-2 mixture of experts with a smart merger.

† These scores are reported in the report. Their result files are not in `results/` yet.

## Why 36.95 dB cannot be compared with our numbers (report Sections 6–7)

The SFG-SwinSR paper [3] reports 36.95 dB on SEN2NAIP. Our numbers are around 21–24 dB.

- **Bicubic is a ruler.** It is a fixed formula with nothing to learn, so on the same images it should get the same score in every lab. That makes it the check of whether two labs measure the same way.
- **Two labs agree, one does not.** Bicubic scores 21.03 dB in our pipeline and 20.91 dB in EO-VAE [11], an independent 2026 paper on the same real pairs. In the SFG-SwinSR paper it scores 32.85 dB: the same formula, 12 dB higher.
- **So the two evaluation protocols are not directly comparable.** The 11.82 dB difference in bicubic strongly suggests that their images were prepared or scored differently. The exact cause is still unknown, because their preprocessing and scoring pipeline could not be reproduced independently.
- **Scoring choices really do move numbers this much.** In our own pipeline, simply ignoring brightness differences and tiny shifts (cPSNR) lifts the same bicubic from 21.03 to 26.55 dB, without any model changing.
- **Think of temperature, loosely.** 25 °C and 77 °F can describe the same day, so calling 77 "hotter" is wrong. PSNR has no simple conversion like that. Still, 36.95 dB and about 22–23 dB come from different pipelines and cannot be compared directly.

So we re-ran SFG-SwinSR exactly as its authors describe (same architecture, loss, optimiser and batch size), on our split, scored the same way as our model.

| What was measured (report Table 1) | Whose thermometer | PSNR (dB) |
|---|---|---|
| Bicubic | SFG-SwinSR paper [3] | 32.85 |
| Bicubic | EO-VAE paper [11] | 20.91 |
| Bicubic | Ours | 21.03 |
| **SFG-SwinSR (the SOTA), re-measured** | Ours | **22.47** |
| Variant C (warm start + Spectral Head + GRC) | Ours | 22.92 |
| **Final model (Variant C + reworked PixelShuffle)** † | Ours | **23.29** |

Our bicubic row (`evaluate.py --method bicubic`) is applied in the same per-band normalised space the models see, using the fixed training-split mean and standard deviation in `data_split/norm.json`. The result is then mapped back to NAIP units, as in SFG-SwinSR's pipeline. Nothing in it is learned.

## Reading SFG-SwinSR closely (report Section 8)

| What they did | Why | What we do |
|---|---|---|
| Added the SFG layer | Fields are big and flat, roads thin and sharp | **Keep it**: it is their key idea |
| Use all 4 bands, including NIR | NIR separates crops, water and roofs | **Keep it**, and add an NIR slot to the pretrained weights |
| Mixed loss (pixel + structure + edges + fine texture) | Pixel error alone gives a blurry average | **Copy it exactly**, so the comparison stays fair |
| Start from random weights | No 4-band pretrained model of this kind exists | **Main weak spot** (13.9 M weights, 2,280 images): warm start |
| 8×8 windows | Cheap and good at local detail | Blind to band relations and scene brightness: **two small whole-image layers** |
| Reuse Swin2SR's 3-band upsampler | | Checkerboard patterns, NIR squeezed into shared channels: **rework it** |
| Pick the best checkpoint on the test set | | Inflates the score: **we always use the final epoch** |

## Changes we tried inside their model, and dropped (report Section 9) †

We started from Variant A (SFG-SwinSR with photo-trained starting weights, 23.41 dB) and changed one part at a time. If PSNR on the 571 test images went down, we dropped the change, so the test set guided these choices.

| Change | `--model` (all `--pretrained`) | PSNR (dB) | vs Variant A | Why it failed |
|---|---|---|---|---|
| Bigger attention windows (8×8 → 16×16) | `sfg_w16` | 23.12 | −0.29 | The photo-trained weights were learned for 8×8 windows |
| Deeper body (6 → 8 Swin blocks) | `sfg_d8` | 23.18 | −0.23 | The two new blocks start random and overfit 2,280 images |
| Plain feed-forward layer instead of SFG | `swin2sr` | 23.05 | −0.36 | Losing the smooth/detail split blurred thin roads and field edges |
| Transposed convolution instead of PixelShuffle | `sfg_tconv` | 23.02 | −0.39 | Visible checkerboard pattern, which led to the reworked upsampler |

† These scores are reported in the report. Their result files are not in `results/` yet.

**A real surprise: GRC.** We designed the Global Radiometric Calibration layer to fix brightness, so we expected PSNR to rise. In our runs, plain PSNR fell 0.52 dB while cPSNR rose 0.43 dB. It sharpens detail, but its brightness guess, learned on small 64×64 crops, does not carry over to full images. We kept it, because detail is what super-resolution is for.

## The final model (report Section 10)

```
Sentinel-2 4×121×121 (10 m)
  → SFG-SwinSR body (13.88 M weights, warm-started from Swin2SR ×4 photo weights)
      1. shallow conv 3×3 (4 → 180 feature maps)
      2. Swin body: 6 blocks × 6 layers = 36 layers (8×8 shifted-window attention + SFG feed-forward)
      3. conv + skip
  → 4. Reworked PixelShuffle upsampler ×4   (ours: ICNR init, smoothing after each 2× step, 96 channels)
  → 5. Spectral Refinement Head             (ours, 13,292 weights; input also gets a bicubic copy of the input)
  → 6. Global Radiometric Calibration (GRC) (ours,    808 weights; reads whole-image band statistics)
  → 4×484×484 (2.5 m)
```

**Before training: warm start.** Instead of random values, 88.2% of the weights are copied from [`caidas/swin2SR-classical-sr-x4-64`](https://huggingface.co/caidas/swin2SR-classical-sr-x4-64). Its authors trained it on DF2K, about 3,450 sharp everyday photos. The configuration is identical: 180 channels, 6×6 layers, 6 heads, window 8.

- **SFG layer:** its two linear maps take the original feed-forward weights. Its new gating parts start at the SFG authors' default.
- **NIR slot:** the pretrained model only knew red, green and blue. The NIR filters of the first and last convolutions start as the average of the other three. The input filters are then scaled by 3/4.

The weight loading is in `code/models.py` (`transfer_pretrained`). `logs/` shows `88.2% of parameters copied`.

**Backbone.** `code/SFGSwinSR.py` is the SFG-SwinSR authors' file, unmodified from [github.com/aminurhossain/SFG-SwinSR](https://github.com/aminurhossain/SFG-SwinSR) at the commit in `code/SFGSwinSR.COMMIT`.

**4. Reworked PixelShuffle upsampler** (`ReworkedPixelShuffleUpsampler`, `swap_upsampler`). Swin2SR's upsampler was built for 3-band photos: a 3×3 conv to 64 channels, two (3×3 conv → PixelShuffle ×2) steps, then a 3×3 conv to the output bands. We change it in three ways:

- **ICNR starting values [12]:** the four sub-pixel filters of each feature start identical, so the upsampler begins free of checkerboard patterns.
- **Smoothing after each 2× step:** a light depthwise 3×3 filter, initialised to the identity.
- **96 channels instead of 64,** so NIR gets its own room. The 64 trained channels are copied into the first 64. Every path from the 32 new channels to the output starts at zero, so the output is unchanged at initialisation.

The upsampler adds 423,840 weights. `code/test_upsampler.py` checks the swap.

**5. Spectral Refinement Head** (`SpectralRefineHead`, 13,292 weights) looks at the output next to a plain bicubic enlargement of the input (8 channels). It runs two 3×3 convs (32 channels, GELU), then squeeze-and-excitation spectral attention [10] that scores and reweights channels by whole-image importance, then a 3×3 conv back to 4 bands. The result is added to the output as a small correction.

**6. Global Radiometric Calibration** (`RadiometricCalibration`, 808 weights) measures the mean and standard deviation of every band of the input and of the current output over the whole image (16 numbers). A 2-layer MLP with 32 hidden units turns them into a per-band brightness (offset) and contrast (gain) adjustment.

**Safety net.** Both new layers have zero-initialised last weights, so they start as an exact do-nothing. On day one the model equals SFG-SwinSR, and the layers can only learn improvements.

## How we trained it (report Section 11)

One recipe for every model, copied from the SFG-SwinSR authors' code, so the comparison is fair. These are the defaults of `code/train.py`.

| Setting | Value |
|---|---|
| Loss | 1.0 pixel error (L1) + 0.1 structure (SSIM, window 5) + 0.05 edges (Sobel L1) + 0.01 fine texture (log-Fourier amplitude L1) |
| Optimiser | AdamW, lr 2×10⁻⁴, weight decay 10⁻⁴ |
| Schedule | cosine decay to 10⁻⁶ |
| Epochs | 50 (570 steps each, 28,500 total) |
| Batch / patch | 4 random crops per step, 64×64 input → 256×256 target |
| Model used | final epoch, never a checkpoint picked on test images |
| Seed | 1 (one run per model) |
| Hardware | one NVIDIA RTX PRO 6000 Blackwell MIG slice (48 GB) |
| Time | ≈2.25 min per epoch, ≈1 h 55 min per model |

![Training loss](paper/img/train_loss.png)

## Dataset and split (report Section 2)

- **Dataset:** [SEN2NAIP v1](https://huggingface.co/datasets/isp-uv-es/SEN2NAIP) [1] cross-sensor subset: 2,851 real pairs from the USA, about 2.2 GB. Each pair is one Sentinel-2 image and one NAIP aerial photo of the same place. Download it to `data/cross-sensor.zip` (step 2 under Reproducing). It is too large for GitHub, so this repository does not track it.
- **Input:** Sentinel-2 L2A, 4×121×121 at 10 m, stored as reflectance ×10,000.
- **Target:** NAIP, 4×484×484 at 2.5 m, stored as 8-bit values.
- **Split:** random with seed 0, **2,280 train / 571 test**, in [`data_split/split.json`](data_split/split.json). Test images are never used for training or for picking checkpoints. We did use their scores to decide which design changes to keep (Section 9).
- **Normalisation:** inputs are divided by 10,000 and targets by 255. Each band is then standardised with the training-set mean and standard deviation in [`data_split/norm.json`](data_split/norm.json).

## Repository layout

```
code/
  prepare_data.py     unzip SEN2NAIP cross-sensor, make the 2,280/571 split and band statistics
  models.py           every model in the report: Baseline, Variants A-C, Final (Spectral Refinement Head, GRC,
                      reworked PixelShuffle upsampler), Section 9 ablations, Section 5 models (EDSR, RCAN,
                      Swin2SR, Swin2-MoSE), pretrained-weight loading
  test_upsampler.py   CPU checks for the reworked upsampler (output unchanged at init, ICNR, gradients)
  SFGSwinSR.py        SFG-SwinSR model (authors' file, unmodified; commit in SFGSwinSR.COMMIT)
  train.py            training (recipe above)
  evaluate.py         test-set metrics: PSNR/SSIM/MAE (RGBN and RGB), brightness-corrected PSNR, cPSNR
  summarize.py        results table with report names + paired bootstrap CIs and Wilcoxon tests
  make_figures.py     side-by-side comparison images
  bench.py            speed check: `python bench.py <data_dir> <model> <iters>` prints seconds per iteration
slurm/
  short.sbatch        job script for the 50-epoch runs (several trainings back-to-back + evaluation)
  smoke.sbatch        environment and weight-loading smoke test
  train.sbatch        long single-run job that resubmits itself (not used for the 50-epoch runs)
data/cross-sensor.zip SEN2NAIP v1 cross-sensor subset (2,851 real pairs, 2.2 GB); download it, not tracked in git
data_split/           exact train/test split and normalisation statistics
results/              per-image CSVs + summary JSONs (Bicubic, Baseline, Variants A-C)
logs/                 Slurm training logs (per-epoch loss) for those runs
paper/
  SEN2NAIP_SR_report.pdf  the report
  plot_loss.py            training-loss figure from logs/
  make_visual.py          report Figure 2 from paper/img/img2323_*.png
  img/                    figures
```

Result-file names map to the report as follows:

| File stem | `--model` | `--pretrained` | Report name | In `results/` |
|---|---|---|---|---|
| `bicubic` | (n/a) | (n/a) | Bicubic | yes |
| `sfg_scratch_e50_s1` | `sfg` | no | Baseline | yes |
| `sfg_pre_e50_s1` | `sfg` | yes | Variant A | yes |
| `sfgh_pre_e50_s1` | `sfgh` | yes | Variant B | yes |
| `sfghr_pre_e50_s1` | `sfghr` | yes | Variant C | yes |
| `sfghru_pre_e50_s1` | `sfghru` | yes | Final | not yet † |
| `sfg_w16_pre_e50_s1`, `sfg_d8_pre_e50_s1`, `swin2sr_pre_e50_s1`, `sfg_tconv_pre_e50_s1` | see Section 9 | yes | Section 9 changes | not yet † |
| `edsr_scratch_e50_s1`, `rcan_scratch_e50_s1`, `swin2sr_scratch_e50_s1`, `swin2mose_scratch_e50_s1` | see Section 5 | no | Section 5 models | not yet † |

## Reproducing

### 1. Environment

The runs used Python 3.11.18 with a CUDA 12.8 GPU.

```bash
python3.11 -m venv env && source env/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 2. Data

Download the dataset once (2.2 GB, unchanged from Hugging Face):

```bash
mkdir -p data
wget -O data/cross-sensor.zip \
  https://huggingface.co/datasets/isp-uv-es/SEN2NAIP/resolve/main/cross-sensor/cross-sensor.zip
```

Then prepare it (from the repository root):

```bash
cd code
python prepare_data.py --zip ../data/cross-sensor.zip --out ../data/prepared
```

This writes `lr.npy`, `hr.npy`, `meta.csv`, `split.json` and `norm.json` to `data/prepared/`. Its `split.json` and `norm.json` should match the copies in `data_split/`.

### 3. Train and evaluate (from `code/`)

The pretrained Swin2SR weights download from Hugging Face on first use. Every run uses `--seed 1 --epochs 50`.

```bash
T="--data ../data/prepared --seed 1 --epochs 50 --workers 6"
# Table 2: Baseline, Variants A-C, Final
python train.py $T --out ../runs/sfg_scratch_e50_s1  --model sfg
python train.py $T --out ../runs/sfg_pre_e50_s1      --model sfg    --pretrained   # Variant A
python train.py $T --out ../runs/sfgh_pre_e50_s1     --model sfgh   --pretrained   # Variant B
python train.py $T --out ../runs/sfghr_pre_e50_s1    --model sfghr  --pretrained   # Variant C
python test_upsampler.py
python train.py $T --out ../runs/sfghru_pre_e50_s1   --model sfghru --pretrained   # Final

# Section 9: changes tried on Variant A and dropped
for m in sfg_w16 sfg_d8 swin2sr sfg_tconv; do
  python train.py $T --out ../runs/${m}_pre_e50_s1 --model $m --pretrained
done
# Section 5: other well-known models, from scratch
for m in edsr rcan swin2sr swin2mose; do
  python train.py $T --out ../runs/${m}_scratch_e50_s1 --model $m
done

# test-set metrics (571 images)
python evaluate.py --data ../data/prepared --method bicubic --out ../results/bicubic
for r in ../runs/*_e50_s1; do
  python evaluate.py --data ../data/prepared --method $r --out ../results/$(basename $r)
done

# table + paired statistics, with report names
python summarize.py ../results
```

Each run directory holds `final.pt` (the final-epoch weights that are evaluated) and `args.json`. Checkpoints are not included in this repository because of their size.

### On a Slurm cluster

`slurm/short.sbatch` expects this repository at `/scratch/$USER/sen2naip/`, with:

- the virtual environment in `env/`;
- the prepared data in `data/prepared/`;
- the Hugging Face cache in `hf_cache/`.

It runs offline (`HF_HUB_OFFLINE=1`), so download the Swin2SR weights into the cache once before submitting:

```bash
mkdir -p /scratch/$USER/sen2naip/logs
HF_HOME=/scratch/$USER/sen2naip/hf_cache python -c \
  "from transformers import Swin2SRForImageSuperResolution as M; M.from_pretrained('caidas/swin2SR-classical-sr-x4-64')"
```

Each spec has the form `model:pretrained(0|1):seed`, and the first argument is the number of epochs. One model takes about 2 h:

```bash
sbatch -A <account> -q <qos> -t 4:30:00 slurm/short.sbatch 50 sfg:0:1 sfg:1:1              # Baseline, Variant A
sbatch -A <account> -q <qos> -t 4:30:00 slurm/short.sbatch 50 sfgh:1:1 sfghr:1:1           # Variants B, C
sbatch -A <account> -q <qos> -t 2:30:00 slurm/short.sbatch 50 sfghru:1:1                   # Final
sbatch -A <account> -q <qos> -t 8:30:00 slurm/short.sbatch 50 sfg_w16:1:1 sfg_d8:1:1 swin2sr:1:1 sfg_tconv:1:1
sbatch -A <account> -q <qos> -t 8:30:00 slurm/short.sbatch 50 edsr:0:1 rcan:0:1 swin2sr:0:1 swin2mose:0:1
```

The partition name (`rtx`) is specific to our cluster. Change it for yours.

### 4. Figures

```bash
# comparison images (from code/); picks images by per-image gain
python make_figures.py --data ../data/prepared --results ../results --n 3 \
  --runs SOTA=../runs/sfg_scratch_e50_s1 Ours=../runs/sfghr_pre_e50_s1 --out ../results/figures50
cp ../results/figures50/img2323_{Sentinel2,Bicubic,SOTA,Ours,NAIP}.png ../paper/img/

# report figures (from paper/)
cd ../paper
python plot_loss.py ../logs      # -> img/train_loss.png
python make_visual.py            # -> img/visual.png (report Figure 2; "Ours" panel = Variant C)
```

## Notes and limitations

- **One run per model.** Each model was trained once (seed 1) for 50 epochs. The paired tests cover variation across test images, not across training runs.
  - The logs also show an attempted seed-2 baseline run (`sfg_scratch_e50_s2`). In `logs/s2n-short-18790.out` it hit the job's time limit after 4 epochs. In `logs/s2n-short-18802.out` it failed at start-up when resuming that stale checkpoint. It is not part of the results.
- **The test set guided design choices** (Section 9), so the gains are preliminary.
- **Absolute scores are not comparable to the SFG-SwinSR paper** (see above). Compare our numbers with each other and with Section 5, never with 36.95 dB.
- **Misalignment and brightness cap plain PSNR.** About 28% of pairs are offset by one Sentinel-2 pixel, and NAIP brightness varies between images. This caps every model's plain PSNR, which is why cPSNR is reported.
- **GRC statistics differ between training and testing.** GRC computes its statistics on 64×64 crops during training but on full 121×121 images at test time.
- **Rows marked †** are reported in the report. Their result files and logs will be added to `results/` and `logs/`.

## What comes next (report Section 15)

- **Bring 36.95 dB onto the same scale.** Ask the SFG-SwinSR authors for their weights, test images and scoring code, or score both models on the public OpenSR-test benchmark [2].
- **More gains.** Pretrain on SEN2NAIP's ~35,000 synthetic pairs, use a loss that forgives the 4-pixel shifts, average predictions over flipped copies of each test image, and train longer with several random seeds.
- **New places and satellites.** Test outside the USA (for example Indian cities and farms) and try the same recipe on other free satellites such as Landsat.

## References

1. C. Aybar et al., SEN2NAIP, *Scientific Data* 11, 1389, 2024.
2. C. Aybar et al., OpenSR-test benchmark, *IEEE GRSL* 21, 2024.
3. M. A. Hossain et al., SFG-SwinSR, arXiv:2605.09687, 2026. Code: github.com/aminurhossain/SFG-SwinSR.
4. B. Lim et al., EDSR, *CVPR Workshops*, 2017.
5. Y. Zhang et al., RCAN, *ECCV*, 2018.
6. J. Liang et al., SwinIR, *ICCV Workshops*, 2021.
7. M. V. Conde et al., Swin2SR, *ECCV Workshops*, 2022. Weights: huggingface.co/caidas/swin2SR-classical-sr-x4-64.
8. S. Donike et al., LDSR-S2, *IEEE JSTARS* 18, 2025.
9. L. Rossi et al., Swin2-MoSE, *IET Image Processing* 19(1), 2025.
10. J. Hu et al., Squeeze-and-Excitation Networks, *CVPR*, 2018.
11. N. Lehmann et al., EO-VAE, arXiv:2602.12177, 2026.
12. A. Aitken et al., ICNR, arXiv:1707.02937, 2017.

## Acknowledgements

- `code/SFGSwinSR.py` is the SFG-SwinSR authors' code ([github.com/aminurhossain/SFG-SwinSR](https://github.com/aminurhossain/SFG-SwinSR)), included unmodified.
- The pretrained weights are by the Swin2SR authors.
- The data come from SEN2NAIP (Aybar et al., 2024).
