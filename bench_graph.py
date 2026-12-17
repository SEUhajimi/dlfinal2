"""Same as bench.py but captures a whole training step (fwd+bwd+Adam) in a CUDA graph."""
import sys
import time

import torch
import torch.nn.functional as F

from dd.data import augment
from dd.models import make_model

arch = sys.argv[1]
ks = [int(k) for k in sys.argv[2].split(",")]
torch.backends.cudnn.benchmark = True
x_all = torch.randn(4096, 3, 32, 32, device="cuda")
y_all = torch.randint(0, 10, (4096,), device="cuda")
for k in ks:
    m = make_model(arch, k).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(m.parameters(), 1e-4, capturable=True)
    sx = torch.zeros(128, 3, 32, 32, device="cuda")
    sy = torch.zeros(128, dtype=torch.long, device="cuda")

    def step():
        x = augment(sx).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m(x).float(), sy)
        opt.zero_grad(set_to_none=False)
        loss.backward()
        opt.step()
        return loss

    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(5): step()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_loss = step()
    def run():
        idx = torch.randint(0, 4096, (128,), device="cuda")
        sx.copy_(x_all[idx]); sy.copy_(y_all[idx]); graph.replay()
    for _ in range(10): run()
    torch.cuda.synchronize(); t = time.time(); n = 200
    for _ in range(n): run()
    torch.cuda.synchronize()
    print(f"{arch} k={k:3d}  graph {((time.time() - t) / n * 352):6.2f} s/epoch  loss {static_loss.item():.3f}", flush=True)
