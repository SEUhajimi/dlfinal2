"""Measure seconds per epoch (45k images, batch 128, augmentation, bf16) for each width, on random data."""
import sys
import time

import torch
import torch.nn.functional as F

from dd.data import augment
from dd.models import make_model, n_params

arch = sys.argv[1] if len(sys.argv) > 1 else "resnet18"
ks = [int(k) for k in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 4, 8, 16, 32, 64]
torch.backends.cudnn.benchmark = True
x_all = torch.randn(4096, 3, 32, 32, device="cuda")
y_all = torch.randint(0, 10, (4096,), device="cuda")
for k in ks:
    m = make_model(arch, k).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(m.parameters(), 1e-4)
    def step():
        idx = torch.randint(0, 4096, (128,), device="cuda")
        x = augment(x_all[idx]).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m(x).float(), y_all[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    for _ in range(20): step()
    torch.cuda.synchronize(); t = time.time(); n = 100
    for _ in range(n): step()
    torch.cuda.synchronize()
    per_epoch = (time.time() - t) / n * 352
    print(f"{arch} k={k:3d}  params={n_params(m)/1e6:7.3f}M  {per_epoch:6.2f} s/epoch", flush=True)
