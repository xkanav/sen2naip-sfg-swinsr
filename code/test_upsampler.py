"""Checks for the reworked PixelShuffle upsampler (CPU, a few seconds):
  1. swapping it into a Swin2SR model leaves the output unchanged at initialisation;
  2. ICNR: right after the first PixelShuffle, every 2x2 block is uniform;
  3. the new channels start learning after one optimiser step.
usage (from code/):  python test_upsampler.py"""
import torch
from transformers import Swin2SRConfig, Swin2SRForImageSuperResolution

from models import ReworkedPixelShuffleUpsampler, swap_upsampler

torch.manual_seed(0)
cfg = Swin2SRConfig(num_channels=4, upscale=4, img_size=16, window_size=8, depths=[1], num_heads=[2], embed_dim=60)
model = Swin2SRForImageSuperResolution(cfg).eval()
x = torch.rand(2, 4, 16, 16)
with torch.no_grad():
    ref = model(pixel_values=x).reconstruction
swap_upsampler(model)
with torch.no_grad():
    out = model(pixel_values=x).reconstruction
diff = (out - ref).abs().max().item()
print(f"1. output shape {tuple(out.shape)}, max |change| after swap: {diff:.2e}")
assert diff < 1e-5

m = ReworkedPixelShuffleUpsampler()
y = m.shuffle(m.ups[0](torch.randn(1, 96, 8, 8)))
uniform = torch.allclose(y[..., 0::2, 0::2], y[..., 1::2, 1::2])
print(f"2. ICNR 2x2 blocks uniform: {uniform}")
assert uniform

ups = model.upsample
opt = torch.optim.SGD(ups.parameters(), lr=0.1)
feats = torch.randn(2, 60, 16, 16)
ups(feats).mean().backward(); opt.step(); opt.zero_grad()
ups(feats).mean().backward()
learns = ups.ups[0].weight.grad[4 * 64:].abs().sum().item() > 0
print(f"3. new channels receive gradient after one step: {learns}")
assert learns
print("all upsampler checks passed")
