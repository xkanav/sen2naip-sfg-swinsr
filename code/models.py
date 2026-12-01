"""Model builders: Swin2SR and SFG-SwinSR (RGBN, x4), from scratch or transferred
from the DF2K-pretrained Swin2SR x4 checkpoint (caidas/swin2SR-classical-sr-x4-64).

The pretrained checkpoint has exactly the SFG-SwinSR backbone config
(embed_dim 180, depths 6x6, heads 6, window 8, mlp_ratio 2.0, pixelshuffle),
so every attention / conv / upsampler weight transfers 1:1. Only:
  * first conv 3->4 input channels  (NIR filter = mean of RGB filters, all scaled by 3/4)
  * final conv 3->4 output channels (NIR row = mean of RGB rows)
  * SFG-FFN: fc1/fc2 take the old FFN's intermediate.dense/output.dense weights;
             sfg_blur / detail_branch / gate stay at the authors' init (new parameters).

Model names used in the report (Table 2) and their --model / --pretrained flags:
  Baseline   SFG-SwinSR, re-run as published            sfg
  Variant A  + warm start from photo weights            sfg    --pretrained
  Variant B  + Spectral Refinement Head                 sfgh   --pretrained
  Variant C  + Global Radiometric Calibration (GRC)     sfghr  --pretrained
  Final      + reworked PixelShuffle upsampler          sfghru --pretrained
Our additions on top of SFG-SwinSR (all start as an exact pass-through of the model above):
  * SpectralRefineHead            (sfgh)
  * RadiometricCalibration (GRC)  (sfghr = head + GRC)
  * ReworkedPixelShuffleUpsampler (sfgu = upsampler only, sfghru = head + GRC + upsampler = Final)

Changes tried on Variant A and dropped (report Section 9), all --pretrained:
  sfg_w16    bigger attention windows, 8x8 -> 16x16
  sfg_d8     deeper body, 6 -> 8 residual Swin blocks (the two new blocks start from random values)
  swin2sr    plain feed-forward layer instead of SFG (= pretrained Swin2SR x4 with an NIR slot)
  sfg_tconv  transposed convolution instead of PixelShuffle for the x4 enlarging step

Other well-known models (report Section 5), trained from scratch with the same recipe:
  edsr, rcan, swin2sr, swin2mose
"""
import types

import torch
import torch.nn as nn
from transformers import Swin2SRConfig, Swin2SRForImageSuperResolution

from SFGSwinSR import MAGSwin2SR, mag_swin2sr_layer_forward

PRETRAINED_ID = "caidas/swin2SR-classical-sr-x4-64"
BACKBONE = dict(window_size=8, depths=[6] * 6, num_heads=[6] * 6, embed_dim=180, mlp_ratio=2.0)
# Section 9 ablations: one change to the SFG-SwinSR backbone each (everything else as BACKBONE)
SFG_ABLATIONS = {
    "sfg_w16": dict(window_size=16),                   # bigger attention windows 8x8 -> 16x16
    "sfg_d8": dict(depths=[6] * 8, num_heads=[6] * 8),  # deeper body 6 -> 8 Swin blocks
}


class SpectralRefineHead(nn.Module):
    """NEW LAYER (our addition): spectral-attention refinement head on the HR output.
    input  = [model output (4 bands), bicubic-upsampled input (4 bands)]  -> 8 channels
    conv3x3 8->w, GELU, conv3x3 w->w, squeeze-excitation band/channel attention, conv3x3 w->4 (zero-init)
    output = model output + correction.   Zero-init => starts as the identity (cannot hurt the pretrained model)."""

    def __init__(self, bands=4, width=32, reduction=4):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(2 * bands, width, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width // reduction, 1), nn.GELU(),
                                nn.Conv2d(width // reduction, width, 1), nn.Sigmoid())
        self.out = nn.Conv2d(width, bands, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, sr, lr_up):
        f = self.body(torch.cat([sr, lr_up], 1))
        return sr + self.out(f * self.se(f))


class RadiometricCalibration(nn.Module):
    """NEW LAYER 2 (ours): Global Radiometric Calibration (GRC).
    Swin attention only sees 8x8 windows, so the network cannot judge a scene's overall brightness, yet NAIP's
    brightness/colour balance varies per image (~5 dB of PSNR). GRC reads whole-image statistics (per-band mean and std
    of the input and of the current output), a 2-layer MLP predicts a per-band gain and offset, applied to the output.
    Last layer zero-initialised => identity at start (cannot hurt). ~800 parameters."""

    def __init__(self, bands=4, hidden=32):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4 * bands, hidden), nn.GELU(), nn.Linear(hidden, 2 * bands))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)
        self.bands = bands

    def forward(self, sr, lr):
        stats = torch.cat([lr.mean((2, 3)), lr.std((2, 3)), sr.mean((2, 3)), sr.std((2, 3))], 1)
        gain, offset = self.mlp(stats).split(self.bands, 1)
        return sr * (1 + gain[..., None, None]) + offset[..., None, None]


def icnr_(weight, scale=2, init=nn.init.kaiming_normal_):
    """ICNR (Aitken et al. 2017): give the r*r sub-pixel filters of each output feature the SAME kernel,
    so right after PixelShuffle every r x r block is uniform -> no checkerboard at initialisation."""
    out_c, in_c, kh, kw = weight.shape
    sub = torch.empty(out_c // scale ** 2, in_c, kh, kw, device=weight.device, dtype=weight.dtype)
    init(sub)
    with torch.no_grad():
        weight.copy_(sub.repeat_interleave(scale ** 2, dim=0))  # PixelShuffle reads channels as c*r^2 + sub-pixel


class ReworkedPixelShuffleUpsampler(nn.Module):
    """NEW LAYER 3 (ours): drop-in replacement for transformers' PixelShuffleUpsampler (x4 = two x2 steps).
      1. width 64 -> 96 channels, so NIR is not squeezed into channels shared with RGB;
      2. ICNR init for every new conv weight (no checkerboard at start);
      3. a depthwise 3x3 smoothing conv after each PixelShuffle, initialised to identity (learns to smooth).
    widen_from(old) copies the old 64-channel weights into the first 64 channels and zeroes every path from
    the new channels to the output, so at step 0 the output equals the old upsampler exactly."""

    def __init__(self, embed_dim=180, out_channels=4, width=96, scale=4):
        super().__init__()
        self.n_steps = {2: 1, 4: 2, 8: 3}[scale]
        self.conv_before_upsample = nn.Conv2d(embed_dim, width, 3, 1, 1)
        self.activation = nn.LeakyReLU(inplace=True)
        self.ups = nn.ModuleList(nn.Conv2d(width, 4 * width, 3, 1, 1) for _ in range(self.n_steps))
        self.shuffle = nn.PixelShuffle(2)
        self.smooth = nn.ModuleList(nn.Conv2d(width, width, 3, 1, 1, groups=width) for _ in range(self.n_steps))
        self.final_convolution = nn.Conv2d(width, out_channels, 3, 1, 1)
        self.width = width
        for conv in self.ups:
            icnr_(conv.weight)
            nn.init.zeros_(conv.bias)
        for sm in self.smooth:  # identity kernel: centre 1, rest 0
            nn.init.zeros_(sm.weight); nn.init.zeros_(sm.bias)
            with torch.no_grad():
                sm.weight[:, 0, 1, 1] = 1.0

    def forward(self, x):
        x = self.activation(self.conv_before_upsample(x))
        for conv, sm in zip(self.ups, self.smooth):
            x = sm(self.shuffle(conv(x)))
        return self.final_convolution(x)

    @torch.no_grad()
    def widen_from(self, old):
        """old = transformers PixelShuffleUpsampler (conv_before_upsample, upsample.convolution_i, final_convolution)."""
        w0 = old.conv_before_upsample.out_channels  # 64
        assert self.width >= w0
        self.conv_before_upsample.weight[:w0] = old.conv_before_upsample.weight
        self.conv_before_upsample.bias[:w0] = old.conv_before_upsample.bias
        for i, conv in enumerate(self.ups):
            oc = getattr(old.upsample, f"convolution_{i}")          # (4*w0, w0, 3, 3)
            conv.weight[: 4 * w0, :w0] = oc.weight                    # old features from old features
            conv.weight[: 4 * w0, w0:] = 0                            # new features cannot disturb old ones
            conv.bias[: 4 * w0] = oc.bias                             # rows 4*w0: keep their ICNR init
        self.final_convolution.weight.zero_()
        self.final_convolution.weight[:, :w0] = old.final_convolution.weight
        self.final_convolution.bias.copy_(old.final_convolution.bias)
        return self


class TransposedConvUpsampler(nn.Module):
    """Section 9 ablation (dropped): the x4 enlarging step done by two stride-2 transposed convolutions
    (kernel 4, stride 2, padding 1) instead of conv + PixelShuffle. Same 64-channel layout as Swin2SR's upsampler;
    conv_before_upsample and final_convolution keep their pretrained weights, the transposed convs start random."""

    def __init__(self, embed_dim=180, out_channels=4, width=64, scale=4):
        super().__init__()
        n_steps = {2: 1, 4: 2, 8: 3}[scale]
        self.conv_before_upsample = nn.Conv2d(embed_dim, width, 3, 1, 1)
        self.activation = nn.LeakyReLU(inplace=True)
        self.ups = nn.ModuleList(nn.ConvTranspose2d(width, width, 4, 2, 1) for _ in range(n_steps))
        self.final_convolution = nn.Conv2d(width, out_channels, 3, 1, 1)

    def forward(self, x):
        x = self.activation(self.conv_before_upsample(x))
        for up in self.ups:
            x = up(x)
        return self.final_convolution(x)

    @torch.no_grad()
    def copy_ends_from(self, old):
        self.conv_before_upsample.load_state_dict(old.conv_before_upsample.state_dict())
        self.final_convolution.load_state_dict(old.final_convolution.state_dict())
        return self


def swap_upsampler(swin_sr_model, width=96, kind="reworked"):
    """swin_sr_model = Swin2SRForImageSuperResolution (for SFG: model.swin2sr). Call AFTER transfer_pretrained.
    kind="reworked": our ReworkedPixelShuffleUpsampler (Final model); kind="tconv": Section 9 transposed-conv ablation."""
    old = swin_sr_model.upsample
    for name in ("conv_before_upsample", "upsample", "final_convolution"):
        if not hasattr(old, name):
            raise RuntimeError(f"unexpected upsampler {type(old).__name__}: missing '{name}'")
    args = (old.conv_before_upsample.in_channels, old.final_convolution.out_channels)
    if kind == "tconv":
        new = TransposedConvUpsampler(*args, width=old.conv_before_upsample.out_channels,
                                      scale=swin_sr_model.config.upscale).copy_ends_from(old)
    else:
        new = ReworkedPixelShuffleUpsampler(*args, width=width, scale=swin_sr_model.config.upscale).widen_from(old)
    swin_sr_model.upsample = new.to(old.final_convolution.weight.device)
    added = sum(p.numel() for p in new.parameters()) - sum(p.numel() for p in old.parameters())
    print(f"[upsampler] {kind}: width {old.conv_before_upsample.out_channels} -> "
          f"{new.final_convolution.in_channels}, {added:+,} params")
    return swin_sr_model


# ---------------------------------------------------------------------------------------------------------------
# Other well-known models (report Section 5). Compact re-implementations, 4 bands in / 4 bands out, x4,
# trained from scratch with exactly the same recipe, data and scoring as every other model.
# ---------------------------------------------------------------------------------------------------------------
def _pixelshuffle_x4(feats, out_ch):
    layers = []
    for _ in range(2):
        layers += [nn.Conv2d(feats, 4 * feats, 3, 1, 1), nn.PixelShuffle(2)]
    return nn.Sequential(*layers, nn.Conv2d(feats, out_ch, 3, 1, 1))


class _ResBlock(nn.Module):
    def __init__(self, feats, res_scale=1.0):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(feats, feats, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(feats, feats, 3, 1, 1))
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.body(x) * self.res_scale


class EDSR(nn.Module):
    """EDSR (Lim et al., 2017), baseline configuration: 16 residual blocks, 64 features, no batch norm.
    Inputs are already z-scored per band, so the RGB mean-shift layers of the original are not needed."""

    def __init__(self, num_channels=4, feats=64, n_blocks=16, scale=4):
        super().__init__()
        self.head = nn.Conv2d(num_channels, feats, 3, 1, 1)
        self.body = nn.Sequential(*[_ResBlock(feats) for _ in range(n_blocks)], nn.Conv2d(feats, feats, 3, 1, 1))
        self.tail = _pixelshuffle_x4(feats, num_channels)

    def forward(self, pixel_values):
        x = self.head(pixel_values)
        return self.tail(self.body(x) + x)


class _ChannelAttention(nn.Module):
    def __init__(self, feats, reduction=16):
        super().__init__()
        self.att = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(feats, feats // reduction, 1), nn.ReLU(inplace=True),
                                 nn.Conv2d(feats // reduction, feats, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.att(x)


class _RCAB(nn.Module):
    def __init__(self, feats, reduction=16):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(feats, feats, 3, 1, 1), nn.ReLU(inplace=True),
                                  nn.Conv2d(feats, feats, 3, 1, 1), _ChannelAttention(feats, reduction))

    def forward(self, x):
        return x + self.body(x)


class _ResidualGroup(nn.Module):
    def __init__(self, feats, n_blocks, reduction=16):
        super().__init__()
        self.body = nn.Sequential(*[_RCAB(feats, reduction) for _ in range(n_blocks)], nn.Conv2d(feats, feats, 3, 1, 1))

    def forward(self, x):
        return x + self.body(x)


class RCAN(nn.Module):
    """RCAN (Zhang et al., 2018), standard configuration: 10 residual groups x 20 residual channel-attention blocks,
    64 features, channel-attention reduction 16."""

    def __init__(self, num_channels=4, feats=64, n_groups=10, n_blocks=20, reduction=16, scale=4):
        super().__init__()
        self.head = nn.Conv2d(num_channels, feats, 3, 1, 1)
        self.body = nn.Sequential(*[_ResidualGroup(feats, n_blocks, reduction) for _ in range(n_groups)],
                                  nn.Conv2d(feats, feats, 3, 1, 1))
        self.tail = _pixelshuffle_x4(feats, num_channels)

    def forward(self, pixel_values):
        x = self.head(pixel_values)
        return self.tail(self.body(x) + x)


class MoESmartMergerFFN(nn.Module):
    """Swin2-MoSE feed-forward (Rossi et al., 2025): a mixture of expert MLPs. A per-token router picks the top-k
    experts; the 'smart merger' combines their outputs with the renormalised router weights.
    Called as ffn(x, H, W) so it plugs into the authors' Swin2SR layer forward (SFGSwinSR.mag_swin2sr_layer_forward)."""

    def __init__(self, dim, mlp_ratio=2.0, n_experts=8, k=2):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.router = nn.Linear(dim, n_experts)
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
                                     for _ in range(n_experts))
        self.k = k

    def forward(self, x, H=None, W=None):
        B, N, C = x.shape
        flat = x.reshape(-1, C)
        top_w, top_i = self.router(flat).topk(self.k, dim=-1)
        top_w = top_w.softmax(-1)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            hit = (top_i == e)
            rows = hit.any(-1).nonzero(as_tuple=True)[0]
            if rows.numel():
                w = (top_w * hit).sum(-1, keepdim=True)[rows]
                out.index_add_(0, rows, w * expert(flat[rows]))
        return out.view(B, N, C)


def build_swin2mose(num_channels=4, scale=4, img_size=64, n_experts=8, k=2):
    """Swin2SR backbone with every feed-forward layer replaced by the MoE-SM layer above."""
    cfg = Swin2SRConfig(num_channels=num_channels, upscale=scale, img_size=img_size, **BACKBONE)
    model = Swin2SRForImageSuperResolution(cfg)
    n = 0
    for layer in model.modules():
        if layer.__class__.__name__ == "Swin2SRLayer":
            dim = layer.intermediate.dense.in_features
            layer.mag_ffn = MoESmartMergerFFN(dim, BACKBONE["mlp_ratio"], n_experts, k)  # name expected by the forward
            layer.intermediate, layer.output = nn.Identity(), nn.Identity()
            layer.forward = types.MethodType(mag_swin2sr_layer_forward, layer)
            n += 1
    print(f"[Swin2-MoSE] replaced the feed-forward in {n} layers with {n_experts}-expert top-{k} MoE")
    return model


class WithHead(nn.Module):
    def __init__(self, base, scale=4, calib=False):
        super().__init__()
        self.base, self.head, self.scale = base, SpectralRefineHead(), scale
        self.calib = RadiometricCalibration() if calib else None

    def forward(self, pixel_values):
        sr = self.base(pixel_values)
        sr = sr.reconstruction if hasattr(sr, "reconstruction") else sr
        lr_up = nn.functional.interpolate(pixel_values, size=sr.shape[-2:], mode="bicubic", align_corners=False)
        out = self.head(sr, lr_up)
        return self.calib(out, pixel_values) if self.calib is not None else out


MODELS = ["sfg", "sfgh", "sfghr", "sfgu", "sfghru",           # Baseline, Variants A-C, Final
          "sfg_w16", "sfg_d8", "swin2sr", "sfg_tconv",          # Section 9 (dropped changes)
          "edsr", "rcan", "swin2mose"]                          # Section 5 (other well-known models)


def build_model(name: str, pretrained: bool, num_channels: int = 4, scale: int = 4, img_size: int = 64):
    if name in ("sfgu", "sfghru"):  # + reworked upsampler (sfghru = Final model: head + GRC + upsampler)
        base = build_model("sfg", pretrained, num_channels, scale, img_size)  # pretrained weights load here first
        swap_upsampler(base.swin2sr)
        return base if name == "sfgu" else WithHead(base, scale, calib=True)
    if name in ("sfgh", "sfghr"):  # SFG-SwinSR + Spectral Refinement Head (+ Global Radiometric Calibration)
        base = build_model("sfg", pretrained, num_channels, scale, img_size)
        return WithHead(base, scale, calib=(name == "sfghr"))
    if name == "sfg_tconv":  # Section 9: transposed convolution instead of PixelShuffle
        base = build_model("sfg", pretrained, num_channels, scale, img_size)
        swap_upsampler(base.swin2sr, kind="tconv")
        return base
    if name in ("edsr", "rcan", "swin2mose"):
        if pretrained:
            raise ValueError(f"{name} is trained from scratch (no --pretrained)")
        if name == "edsr":
            return EDSR(num_channels, scale=scale)
        if name == "rcan":
            return RCAN(num_channels, scale=scale)
        return build_swin2mose(num_channels, scale, img_size)
    if name == "swin2sr":
        cfg = Swin2SRConfig(num_channels=num_channels, upscale=scale, img_size=img_size, **BACKBONE)
        model = Swin2SRForImageSuperResolution(cfg)
        inner, sfg = model, False
    elif name == "sfg" or name in SFG_ABLATIONS:
        bb = BACKBONE | SFG_ABLATIONS.get(name, {})
        model = MAGSwin2SR(upscale=scale, img_size=img_size, num_channels=num_channels,
                           sfg_kernel_size=5, drop=0.0, gate_reduction=8, **bb)
        model.pad_multiple = bb["window_size"]
        inner, sfg = model.swin2sr, True
    else:
        raise ValueError(name)
    if pretrained:
        transfer_pretrained(inner, sfg=sfg)
    return model


def forward(model, x, window=8, scale=4):
    # transformers' Swin2SR mis-sizes inputs that are not window multiples (121x121 test images),
    # so reflect-pad to a multiple of the window here and crop the output back.
    window = getattr(model, "pad_multiple", window)
    h, w = x.shape[-2:]
    ph, pw = (-h) % window, (-w) % window
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
    out = model(pixel_values=x)
    out = out.reconstruction if hasattr(out, "reconstruction") else out
    return out[..., : h * scale, : w * scale]


@torch.no_grad()
def transfer_pretrained(target, sfg: bool):
    src = Swin2SRForImageSuperResolution.from_pretrained(PRETRAINED_ID).state_dict()
    tgt = target.state_dict()
    copied, inflated, new = [], [], []

    def src_key_for(k):
        if sfg and ".mag_ffn.fc1." in k:
            return k.replace(".mag_ffn.fc1.", ".intermediate.dense.")
        if sfg and ".mag_ffn.fc2." in k:
            return k.replace(".mag_ffn.fc2.", ".output.dense.")
        return k

    for k, v in tgt.items():
        sk = src_key_for(k)
        if sk not in src:
            new.append(k)
            continue
        s = src[sk]
        if s.shape == v.shape:
            tgt[k] = s.clone()
            copied.append(k)
        elif v.ndim == 4 and s.ndim == 4 and s.shape[0] == v.shape[0] and s.shape[1] == 3 and v.shape[1] == 4:
            w = torch.cat([s, s.mean(1, keepdim=True)], 1) * 0.75  # input conv RGB -> RGBN
            tgt[k] = w
            inflated.append(k)
        elif v.ndim == 4 and s.ndim == 4 and s.shape[1] == v.shape[1] and s.shape[0] == 3 and v.shape[0] == 4:
            tgt[k] = torch.cat([s, s.mean(0, keepdim=True)], 0)  # output conv RGB -> RGBN
            inflated.append(k)
        elif v.ndim == 1 and s.shape[0] == 3 and v.shape[0] == 4:
            tgt[k] = torch.cat([s, s.mean(0, keepdim=True)], 0)
            inflated.append(k)
        else:
            new.append(k)
            print(f"[transfer] shape mismatch kept at init: {k} tgt {tuple(v.shape)} src {tuple(s.shape)}")
    target.load_state_dict(tgt)
    n_copied = sum(tgt[k].numel() for k in copied)
    n_total = sum(v.numel() for v in tgt.values())
    print(f"[transfer] copied {len(copied)} tensors, inflated {len(inflated)} ({inflated}), "
          f"left at init {len(new)} | {n_copied / n_total:.1%} of parameters copied")
    unused = [k for k in src if k not in {src_key_for(k2) for k2 in tgt}]
    if unused:
        print(f"[transfer] {len(unused)} source tensors unused, e.g. {unused[:5]}")
