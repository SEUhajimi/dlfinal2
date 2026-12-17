"""Linear probes for every run and checkpoint of an experiment (see dd/probe.py).

  python run_probes.py <exp> [--only final,best]      ->  runs/<exp>/probe/<run name>.json
Checkpoints: "init" (random init), "ep<E>" (saved during training), "best" (best validation accuracy).
Already-probed checkpoints are skipped, so this can be re-run while training is still going.
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch

from dd.data import make_data
from dd.probe import probe_checkpoint

p = argparse.ArgumentParser()
p.add_argument("exp")
p.add_argument("--only", default="", help="comma list of checkpoint kinds: init,final,best,all-epochs")
a = p.parse_args()
only = set(a.only.split(",")) if a.only else {"init", "final", "best", "all-epochs"}

root = Path("runs") / a.exp
(root / "probe").mkdir(exist_ok=True)
for jf in sorted(root.glob("*.json")):
    run = json.loads(jf.read_text())
    cfg, name = run["config"], jf.name[:-5]
    out = root / "probe" / f"{name}.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    ck = root / "ckpt" / name
    eps = sorted(int(m.group(1)) for f in ck.glob("ep*.pt") if (m := re.match(r"ep(\d+)\.pt", f.name)))
    todo = []
    if "init" in only: todo.append(("init", None))
    if "best" in only and (ck / "best.pt").exists(): todo.append(("best", ck / "best.pt"))
    for e in eps:
        if "all-epochs" in only or ("final" in only and e == cfg["epochs"]):
            todo.append((f"ep{e}", ck / f"ep{e}.pt"))
    todo = [t for t in todo if t[0] not in res]
    if not todo:
        continue
    d = make_data(n_train=cfg["n_train"], noise=cfg["noise"], seed=cfg["data_seed"])
    for key, path in todo:
        t = time.time()
        state = torch.load(path, map_location="cuda") if path else None
        res[key] = probe_checkpoint(cfg, state, data=d)
        r = res[key]
        print(f"{name} {key:>7}: head {r['head_err']:.3f}  probe {[round(e, 3) for e in r['probe_err']]}  "
              f"seen {r['probe_seen_err']:.3f}  ({time.time() - t:.0f}s)", flush=True)
        out.write_text(json.dumps(res, indent=1))
