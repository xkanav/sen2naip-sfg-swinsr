"""Throughput probe: time N training iterations (after warm-up) for one model on the current GPU."""
import sys, time, json, os, torch
from torch.utils.data import DataLoader
from train import CropDataset, DetailGuidedSRLoss, Norm
from models import build_model, forward
data, name, warm, n = sys.argv[1], sys.argv[2], 30, int(sys.argv[3]) if len(sys.argv) > 3 else 150
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
dev = torch.device("cuda")
split = json.load(open(os.path.join(data, "split.json")))
dl = DataLoader(CropDataset(data, split["train"]), batch_size=4, shuffle=True, num_workers=2, drop_last=True)
m = build_model(name, pretrained=False).to(dev); opt = torch.optim.AdamW(m.parameters(), 2e-4)
crit, norm = DetailGuidedSRLoss().to(dev), Norm(data, dev)
i = 0
while i < warm + n:
    for lr, hr in dl:
        if i == warm: torch.cuda.synchronize(); t = time.time()
        loss = crit(norm.to_hr(forward(m, lr.to(dev)).float()), hr.to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); i += 1
        if i >= warm + n: break
torch.cuda.synchronize(); print(f"BENCH {name} {(time.time() - t) / n:.3f} s/iter", flush=True)
