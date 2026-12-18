"""Pilot v5 Stage 31: intrinsic dimension of the functional subspace (Ouro-1.4B, post, T2, query token).

  v5_s31.py smoke|explore|confirm

(a) class count: worlds with a contiguous block of N classes (offset = world index mod |domain|; only the N - 1 pairs
    whose successor is in the block are edited): month N in {2 4 6 7 10 12}, weekday N in {2 4 6 7}. Per N: B6 path and
    B1 clean bases on 30 / 150 training worlds of the same N (namespace edtraindim), F3 / F4 (s) and F3 (t) rank sweeps
    on 300 test worlds of the same N (namespace <confirm>dim). B6_fix750: path basis from exactly 750 gradient rows for
    every N (N = 2: all 150 training worlds; N >= 4: random 750 of the 30-world rows) - separates class count from the
    gradient-row budget. Class-subset worlds are deduplicated (looplens.v5.data.unique_ks; manifest dim_ks).
(b) training-world saturation (month, standard worlds): B6 on W in {2 5 10 20 30 60} worlds, B1 on {5 10 20 30 60 150};
    numerical rank (1e-3, 1e-6 relative singular value) and energy ranks; F3 at rank 48 and at the free rank.
(c) output candidates (month): B6 with margins restricted to K in {1 2 4 8 11} random other table codes per state,
    gradient rows fixed at 6600 (= 120 items x 5 points x 11 margins); F3 rank sweep.
(d) joint dimension: equal-row weekday + month B6 mixture, F3 rank sweep on both domains.
Pairs L1 -> L3 and L3 -> L1.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from v5_common import OUT, ROOT, TAUS, Ctx5, env, load_model, pair_inputs, post, save_json  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.v3.controls import seed_for  # noqa: E402
from looplens.v5 import bases as BB  # noqa: E402
from looplens.v5.data import unique_ks  # noqa: E402
from looplens.v5.runner import Runner5  # noqa: E402

PAIRS = [(1, 3), (3, 1)]
NS_CLASSES = {"month": [2, 4, 6, 7, 10, 12], "weekday": [2, 4, 6, 7]}
W_B6 = [2, 5, 10, 20, 30, 60]
W_B1 = [5, 10, 20, 30, 60, 150]
KS = [1, 2, 4, 8, 11]
ROWS_K = 6600
FIX_ROWS = 750


def block(d, N):
    C = CLASSES[d]
    if N == len(C):
        return None
    return lambda k: [C[(k + m) % len(C)] for m in range(N)]


def b6_rows(tr, d, j, worlds):
    return np.stack([tr.grad_rows("sem", tau, worlds, j, (tr.ns, d, "v5-s31", j))[0] for tau in TAUS], 1)


GEO = []


def sweep(R, te, bases, ns, tag, pairs=PAIRS, conds=("F3s", "F4s", "F3t"), ranks=BB.RANKS):
    for (i, j) in pairs:
        P = pair_inputs(te, i, j)
        idx, H, t, s = P["idx"], P["H"], P["t"], P["s"]
        meta = lambda cond, inp, basis="-", rank="-": {"stage": 31, "exp": tag, "cond": cond, "input": inp, "basis": basis,  # noqa: E731
                                                      "rank": str(rank), "src": i, "tgt": j, "site": post(j)}
        R.add(meta("A", "t"), idx, H, t, t)
        R.add(meta("C", "s"), idx, H, s, t)
        for name, b in bases[j].items():
            nr = int(b.get("num_rank_1e-6", BB.KMAX))
            rl = [r for r in ranks if r == "free" or r <= nr]
            if ranks is BB.RANKS:
                rl = rl + ["free"]
            for rank in rl:
                U = b["U"][:(b["k_free"] if rank == "free" else rank)]
                ps, pt = BB.proj(s, U), BB.proj(t, U)
                GEO.append({"exp": tag, "domain": te.d, "basis": name, "rank": str(rank), "dim": len(U), "src": i, "tgt": j,
                            "frac_s_in": float(np.mean((ps ** 2).sum(1) / (s ** 2).sum(1))),
                            "frac_t_in": float(np.mean((pt ** 2).sum(1) / (t ** 2).sum(1))),
                            "cos_sin_tin": float(np.mean((ps * pt).sum(1) / np.maximum(np.linalg.norm(ps, axis=1) * np.linalg.norm(pt, axis=1), 1e-300)))})
                if "F3s" in conds:
                    R.add(meta("F3", "s", name, rank), idx, H, ps, t)
                if "F4s" in conds:
                    R.add(meta("F4", "s", name, rank), idx, H, s - ps, t)
                if "F3t" in conds:
                    R.add(meta("F3", "t", name, rank), idx, H, pt, t)


def main():
    mode = sys.argv[1]
    t0 = time.time()
    cfg = None
    if mode == "smoke":
        ns, ks = "confirm4", range(3)
    elif mode == "explore":
        ns, ks = "confirm4", range(32)
    else:
        from looplens.v3.freeze import verify
        cfg = json.loads((ROOT / "configs/pilot_v5_confirm.json").read_text())
        verify(cfg)
        ns, ks = cfg["namespace"], range(cfg["n_worlds"])
    ad = load_model("o14")
    sites = [post(1), post(3)]
    meta_rows, info = [], {"mode": mode, "contexts": {}}

    def rec(exp, d, N, j, name, b, **kw):
        meta_rows.append({"exp": exp, "domain": d, "N": N, "loop": j, "basis": name,
                          **{k: v for k, v in b.items() if k not in ("U", "sv")}, **kw})

    # ---------------- (a) class count
    for d, Ns in NS_CLASSES.items():
        for N in Ns:
            cls = block(d, N)
            if cls is None:
                trk, tek = range(150), ks
            else:   # deduplicated class-subset worlds; test worlds disjoint from training worlds (manifest dim_ks)
                trk, trs = unique_ks(d, "edtraindim", 150, cls)
                tek, _ = unique_ks(d, ns + "dim", len(ks), cls, exclude=trs)
            tr = Ctx5(ad, d, "edtrain" if cls is None else "edtraindim", trk, sites, classes=cls)
            bases = {}
            for j in (1, 3):
                G6 = b6_rows(tr, d, j, list(trk)[:30])
                G1 = tr.grad_rows("sem", 0.0, list(trk), j, (tr.ns, d, "v5-s31", j))[0]
                rows6 = G6.reshape(-1, G6.shape[-1])
                if N == 2:     # 150 worlds x 1 pair x 5 points x 1 margin = 750 rows
                    rows_fix = b6_rows(tr, d, j, list(trk)).reshape(-1, G6.shape[-1])
                else:          # equal gradient-row budget across N: 750 random rows of the 30-world path rows
                    rows_fix = rows6[np.random.default_rng(seed_for("v5-s31", "fix750", d, N, j)).choice(len(rows6), FIX_ROWS, replace=False)]
                bases[j] = {"B6": BB.pooled_basis(rows6), "B1": BB.pooled_basis(G1.reshape(-1, G1.shape[-1])),
                            "B6_fix750": BB.pooled_basis(rows_fix)}
                for name, b in bases[j].items():
                    rec("classes", d, N, j, name, b, n_items=int(len(G1) if name == "B1" else len(G6)))
            del tr
            te = Ctx5(ad, d, ns if cls is None else ns + "dim", tek, sites, classes=cls)
            info["contexts"][f"{d}|N{N}"] = te.summary()
            R = Runner5(te.eng, te.items, te.clean, OUT, f"{mode}_{ns}_s31_classes_{d}_N{N}", te.vocab)
            sweep(R, te, bases, ns, f"classes_N{N}")
            R.save()
            del te, R
            torch.cuda.empty_cache()
            print(f"  (a) {d} N={N} ({time.time() - t0:.0f}s)", flush=True)
    # ---------------- (b) saturation, (c) candidates, (d) joint
    trs = {d: Ctx5(ad, d, "edtrain", range(150), sites) for d in ("month", "weekday")}
    tr = trs["month"]
    bb, bk, bj = {1: {}, 3: {}}, {1: {}, 3: {}}, {1: {}, 3: {}}
    for j in (1, 3):
        G6 = b6_rows(tr, "month", j, range(110))      # [n, 5, 11, d], items of worlds 0-109
        wi = tr.world[tr.items_in(range(110))]
        for W in W_B6:
            b = BB.pooled_basis(G6[wi < W].reshape(-1, G6.shape[-1]))
            bb[j][f"B6_W{W}"] = b
            rec("saturation", "month", 12, j, f"B6_W{W}", b, n_worlds=W)
        for W in W_B1:
            G1 = tr.grad_rows("sem", 0.0, range(W), j, (tr.ns, "month", "v5-s31", j))[0]
            b = BB.pooled_basis(G1.reshape(-1, G1.shape[-1]))
            bb[j][f"B1_W{W}"] = b
            rec("saturation", "month", 12, j, f"B1_W{W}", b, n_worlds=W)
        for K in KS:
            rng = np.random.default_rng(seed_for("v5-s31", "K", K, j))
            n_it = int(round(ROWS_K / (5 * K)))
            sub = np.sort(rng.choice(len(G6), n_it, replace=False))
            rows = np.concatenate([G6[r][:, np.sort(rng.choice(11, K, replace=False))].reshape(-1, G6.shape[-1]) for r in sub])
            b = BB.pooled_basis(rows)
            bk[j][f"B6_K{K}"] = b
            rec("candidates", "month", 12, j, f"B6_K{K}", b, n_items=n_it)
        rows = []
        for d in ("weekday", "month"):
            Gd = b6_rows(trs[d], d, j, range(30))
            K = Gd.shape[2]
            rng = np.random.default_rng(seed_for("v5-s31", "joint", d, j))
            sub = rng.choice(len(Gd), int(round(6300 / 2 / (5 * K))), replace=False)
            rows.append(Gd[sub].reshape(-1, Gd.shape[-1]))
        b = BB.pooled_basis(np.concatenate(rows))
        bj[j]["B6_joint"] = b
        rec("joint", "weekday+month", 0, j, "B6_joint", b)
    del trs, tr
    torch.cuda.empty_cache()
    for d in ("month", "weekday"):
        te = Ctx5(ad, d, ns, ks, sites)
        info["contexts"][f"{d}|std"] = te.summary()
        R = Runner5(te.eng, te.items, te.clean, OUT, f"{mode}_{ns}_s31_std_{d}", te.vocab)
        if d == "month":
            sweep(R, te, bb, ns, "saturation", conds=("F3s", "F3t"), ranks=[48, "free"])
            sweep(R, te, bk, ns, "candidates", conds=("F3s", "F3t"))
        sweep(R, te, bj, ns, "joint", conds=("F3s", "F4s", "F3t"))
        R.save()
        del te, R
        torch.cuda.empty_cache()
        print(f"  (b-d) {d} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(meta_rows).to_csv(OUT / f"{mode}_{ns}_s31_bases.csv", index=False)
    pd.DataFrame(GEO).to_csv(OUT / f"{mode}_{ns}_s31_geometry.csv", index=False)
    info.update(sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, env=env(ad),
                config_sha256=(cfg or {}).get("sha256_of_content"))
    save_json(OUT / f"{mode}_{ns}_s31_info.json", info)
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
