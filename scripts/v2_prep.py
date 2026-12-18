"""Pilot v2 prep (CPU, editor-train worlds only; no test/confirm data touched).

Per domain and edit site (query token, codebook template T2), from the v1 edtrain cache:
  * unlabeled loop statistics (per-dim mean / std) over fit worlds 0-191 (all items, no labels)
  * class-mean oracle delta  mean_w [h(succ c) - h(c)]  per source class c (fit worlds)
  * reader B (source-standardised ridge OVR; alpha on validation worlds 192-239)
Output: cache/pilot_v2/prep_{domain}.pt
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.load import SITES  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.probes.ridge import RidgeOVR, stats  # noqa: E402
from looplens.v2.core import EDIT_SITES  # noqa: E402

torch.set_num_threads(16)
C4 = ROOT / "cache/stage4"
OUT = ROOT / "cache/pilot_v2"
OUT.mkdir(parents=True, exist_ok=True)

for d in sys.argv[1:] or ["weekday", "month", "symbol", "integer"]:
    meta = json.loads((C4 / f"edtrain_{d}_items.json").read_text())["items"]
    S = np.load(C4 / f"edtrain_{d}_states.npy", mmap_mode="r")
    wid = np.array([int(m["world_id"].split("-")[-1]) for m in meta])
    cls = CLASSES[d]
    y = np.array([cls.index(m["query"]) for m in meta])
    key = {(m["world_id"], m["query"]): i for i, m in enumerate(meta)}
    partner = np.array([key[(m["world_id"], m["target"])] for m in meta])
    valid = np.array([meta[i]["qpos"] == meta[partner[i]]["qpos"] for i in range(len(meta))])
    fit, val = np.where(wid < 192)[0], np.where(wid >= 192)[0]
    out = {"stats": {}, "class_mean_delta": {}, "readers_std": {}, "n_fit_items": int(len(fit))}
    for s in EDIT_SITES:
        si = SITES.index(s)
        X = np.asarray(S[si, :, 0], np.float64)
        mu, sd = stats(X[fit])
        out["stats"][s] = {"mu": mu, "sd": sd, "rms": float(np.sqrt((X[fit] ** 2).sum(1).mean()))}
        cm = np.zeros((len(cls), X.shape[1]))
        for c in range(len(cls)):
            ii = fit[(y[fit] == c) & valid[fit]]
            cm[c] = (X[partner[ii]] - X[ii]).mean(0)
        out["class_mean_delta"][s] = cm
        m = RidgeOVR((X[fit] - mu) / sd, y[fit], len(cls)).select((X[val] - mu) / sd, y[val])
        out["readers_std"][s] = {"W": m.W.numpy(), "xm": m.xm.numpy(), "ym": m.ym.numpy(), "alpha": m.alpha,
                                 "val_acc": m.val_acc}
        print(d, s, "reader_std val", round(m.val_acc, 4), flush=True)
    torch.save(out, OUT / f"prep_{d}.pt")
