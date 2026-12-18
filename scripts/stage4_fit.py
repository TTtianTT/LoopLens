"""Stage 4c (CPU): fit in-format editors and readers on editor-train worlds.

* world split: edtrain worlds 0-191 fit, 192-239 validation (lambda / alpha selection)
* readers: ridge OVR decoding the QUERY class at each of 21 sites, at the query token and final token
* editors at 8 edit sites: ridge-RRR on (h_query=c, h_query=succ(c)) pairs from the same world,
  ranks {0(mean delta), 2, 4, N-2, N-1, 16, 32}; shuffled-target editor (rank N-1)
* Stage-1 editors (generic sentences, P1, rank N-1) at the same sites, for a context-transfer check
No test-world data is touched.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.load import SITES, DomainData  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.editors.rrr import fit_select  # noqa: E402
from looplens.probes.ridge import RidgeOVR  # noqa: E402

torch.set_num_threads(16)
EDIT_SITES = ["it1_post", "it2_post", "it3_post", "it4_post", "it1_L12", "it2_L12", "it3_L12", "it4_L12"]
DOMAINS = sys.argv[1:] or ["weekday", "month"]
C4 = ROOT / "cache/stage4"


def ed_dict(e):
    return {"left": e.left, "right": e.right, "mx": e.mx, "my": e.my, "rank": e.rank, "lam_rel": e.lam_rel}


def main():
    for d in DOMAINS:
        C = len(CLASSES[d])
        ranks = sorted({0, 2, 4, C - 2, C - 1, 16, 32})
        meta = json.loads((C4 / f"edtrain_{d}_items.json").read_text())["items"]
        S = np.load(C4 / f"edtrain_{d}_states.npy", mmap_mode="r")
        wid = np.array([int(m["world_id"].split("-")[-1]) for m in meta])
        y = np.array([CLASSES[d].index(m["query"]) for m in meta])
        key = {(m["world_id"], m["query"]): i for i, m in enumerate(meta)}
        partner = np.array([key[(m["world_id"], m["target"])] for m in meta])
        valid = np.array([meta[i]["qpos"] == meta[partner[i]]["qpos"] for i in range(len(meta))])
        fit_idx = np.where((wid < 192) & valid)[0]
        val_idx = np.where((wid >= 192) & valid)[0]
        out = {"domain": d, "ranks": ranks, "readers": {}, "editors": {}, "shuffled": {}, "stage1": {},
               "fit_report": {"n_fit_pairs": int(len(fit_idx)), "n_val_pairs": int(len(val_idx)),
                              "n_excluded_pairs": int((~valid).sum())}}
        allfit = np.where(wid < 192)[0]
        allval = np.where(wid >= 192)[0]
        for si, s in enumerate(SITES):
            for k, pk in enumerate(["qpos", "last"]):
                Xf = np.asarray(S[si, allfit, k], np.float64)
                Xv = np.asarray(S[si, allval, k], np.float64)
                m = RidgeOVR(Xf, y[allfit], C).select(Xv, y[allval])
                out["readers"][(s, pk)] = {"W": m.W.numpy(), "xm": m.xm.numpy(), "ym": m.ym.numpy(),
                                           "alpha": m.alpha, "val_acc": m.val_acc}
        rng = np.random.default_rng(4242)
        for s in EDIT_SITES:
            si = SITES.index(s)
            Xs = np.asarray(S[si, fit_idx, 0], np.float64)
            Xt = np.asarray(S[si, partner[fit_idx], 0], np.float64)
            Vs = np.asarray(S[si, val_idx, 0], np.float64)
            Vt = np.asarray(S[si, partner[val_idx], 0], np.float64)
            eds, vmse = fit_select(Xs, Xt, Vs, Vt, ranks)
            out["editors"][s] = {r: ed_dict(e) for r, e in eds.items()}
            out["fit_report"][s] = {"val_mse": vmse, "delta_norm": float(np.linalg.norm(Xt - Xs, axis=1).mean()),
                                    "state_norm": float(np.linalg.norm(Xs, axis=1).mean())}
            # shuffled targets: random other class of the same world
            sh = []
            for i in fit_idx:
                w = meta[i]["world_id"]
                c2 = rng.choice([c for c in CLASSES[d] if c != meta[i]["query"]])
                sh.append(key[(w, c2)])
            Xsh = np.asarray(S[si, np.array(sh), 0], np.float64)
            out["shuffled"][s] = ed_dict(fit_select(Xs, Xsh, Vs, Vt, [C - 1])[0][C - 1])
            print(d, s, {r: round(v, 4) for r, v in vmse.items()}, flush=True)
        # Stage-1 (generic sentence) editors at the same sites, P1, rank N-1
        dd = DomainData(d)
        tr, va = dd.idx("explicit", "train"), dd.idx("explicit", "val")
        for s in EDIT_SITES:
            eds, _ = fit_select(dd.X(s, tr, 0), dd.X(s, dd.pair_index(tr), 0), dd.X(s, va, 0),
                                dd.X(s, dd.pair_index(va), 0), [C - 1])
            out["stage1"][s] = ed_dict(eds[C - 1])
        torch.save(out, C4 / f"fit_{d}.pt")
        rep = {"readers_val_acc": {f"{s}|{pk}": v["val_acc"] for (s, pk), v in out["readers"].items()},
               **out["fit_report"]}
        (ROOT / f"results/pilot_v1/stage4/fit_report_{d}.json").write_text(json.dumps(rep, indent=1))
        print(d, "saved", flush=True)


if __name__ == "__main__":
    main()
