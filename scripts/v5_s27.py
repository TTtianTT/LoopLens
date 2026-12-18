"""Pilot v5 Stage 27: does the functional subspace transfer across domain, template, loop, output-code vocabulary and class?
(Ouro-1.4B, post site, query token; no target-domain labels / deltas / editors / test statistics are used to build or
refit any basis - every basis is built on edtrain worlds of its *training* condition.)

  v5_s27.py smoke|explore|confirm [PARTS]      PARTS: comma list of dom,tpl,code,loco (default all)

Bases (target loop j in {1, 3}; rank 48 primary, plus the v4 free rank and F3 at 16 / 96 for the natural bases):
  B6nat[d]     full-path basis, edtrain worlds 0-29, all items, 5 path points (Stage 26 B6, natural row count)
  B6rows[d]    B6 rows subsampled to an equal gradient-row budget across domains (6300 rows = weekday's B6 budget)
  B6states[d]  B6 rows subsampled to an equal number of path states (1050 = 210 items x 5 points)
  B1nat[d]     pooled clean Jacobian (150 worlds)        B10[d] delta PCA (150 worlds)        B11 random
  mixed        equal-row mixture of all included domains (6300 rows)       lodo[d] mixture of the other domains
  T1/T3        B6nat on edtrain rendered with template T1 / T3 (weekday, month)
  words        B6nat on edtrain with the disjoint 'words' output-code vocabulary (weekday, month)
  loco[d, c]   B6nat without class c (no path from or to c, no margin of c's code): *weak* class holdout - the class
               and its code still appear in every training prompt's codebook rows
Interventions on s = C: F3 F4 F6 F1x F2x; on t: F3; non-oracle: N5 = a P_R(E_i(h_i)) (S3, target domain's own frozen
v1 editor) and N4 (unprojected reference).
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from v5_common import (CACHE, OUT, ROOT, TAUS, Ctx5, build_bases, env, load_model, pair_inputs, post,  # noqa: E402
                       r1_control, save_json)
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.v2.core import editor_delta  # noqa: E402
from looplens.v3.controls import norms, seed_for  # noqa: E402
from looplens.v5 import bases as BB  # noqa: E402
from looplens.v5.runner import Runner5  # noqa: E402

LOOPS = (1, 3)
PAIRS = [(1, 3), (3, 1)]
RANK = 48
ROW_BUDGET = 6300      # = 30 worlds x 7 items x 5 points x 6 margins (weekday B6)
STATE_BUDGET = 210     # items (x 5 points = 1050 path states)
FULL_S, FULL_T = ["F3", "F4", "F6", "F1x", "F2x"], ["F3"]
LITE_S = ["F3", "F4"]


def fp(U):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(U[:RANK], dtype=np.float32).tobytes()).hexdigest()[:16]


def path_rows(tr, d, j, worlds=range(30)):
    """Per-item B6 gradient rows [n, 5, K, dim] (edtrain worlds 0-29) + item metadata."""
    idx = tr.items_in(worlds)
    G = np.stack([tr.grad_rows("sem", tau, worlds, j, (tr.ns, d, "v5-s26", j))[0] for tau in TAUS], 1)
    return idx, G


def subsample_basis(G, n_items, rng):
    sub = np.sort(rng.choice(len(G), min(n_items, len(G)), replace=False))
    return BB.pooled_basis(G[sub].reshape(-1, G.shape[-1])), len(sub)


def build_all(ad, doms, parts, mode):
    B, meta, store = {}, [], {}
    t0 = time.time()

    def put(key, b, **kw):
        B[key] = b
        meta.append({"key": "|".join(map(str, key)), "fingerprint": fp(b["U"]), **{k: v for k, v in b.items() if k not in ("U", "sv")}, **kw})

    for d in doms:
        tr = Ctx5(ad, d, "edtrain", range(150), [post(1), post(3)])
        meta.append({"key": f"ctx|{d}", **tr.summary()})
        fit = torch.load(ROOT / f"cache/stage4/fit_{d}.pt", weights_only=False)
        N = len(CLASSES[d])
        for j in LOOPS:
            bb = build_bases(tr, d, j, "v5-s26", lam_rel=fit["editors"][post(j)][N - 1]["lam_rel"], cfgs=("G",),
                             families=["B6_path", "B1_clean"], nonfam=("B10_deltapca",))
            put((d, j, "B6nat"), bb["B6_path|G"])
            put((d, j, "B1nat"), bb["B1_clean|G"])
            put((d, j, "B10"), bb["B10_deltapca|G"])
            idx, G = path_rows(tr, d, j)
            K = G.shape[2]
            rng = np.random.default_rng(seed_for("v5-s27", d, j, "eq"))
            b, n = subsample_basis(G, int(round(ROW_BUDGET / (5 * K))), rng)
            put((d, j, "B6rows"), b, n_items=n)
            b, n = subsample_basis(G, STATE_BUDGET, rng)
            put((d, j, "B6states"), b, n_items=n)
            store[(d, j)] = (idx, G, [tr.items[i] for i in idx])
        del tr
        torch.cuda.empty_cache()
        print(f"  bases {d}: {time.time() - t0:.0f}s", flush=True)
    for j in LOOPS:
        put((None, j, "B11"), BB.random_basis(ad.d, BB.KMAX, np.random.default_rng(seed_for("v5-s27", j, "B11"))))
        for excl in [None] + list(doms):
            use = [d for d in doms if d != excl]
            rows = []
            for d in use:
                idx, G, _ = store[(d, j)]
                K = G.shape[2]
                rng = np.random.default_rng(seed_for("v5-s27", "mix", str(excl), d, j))
                sub = rng.choice(len(G), min(len(G), int(round(ROW_BUDGET / len(use) / (5 * K)))), replace=False)
                rows.append(G[sub].reshape(-1, G.shape[-1]))
            put((excl if excl else "all", j, "mixed" if excl is None else "lodo"), BB.pooled_basis(np.concatenate(rows)),
                domains=",".join(use))
    if "loco" in parts:
        for d in [x for x in ("weekday", "month") if x in doms]:
            for j in LOOPS:
                idx, G, its = store[(d, j)]
                codemap = {(it["k"], it["query"]): it["code"] for it in its}
                for c in CLASSES[d]:
                    keep = np.array([it["query"] != c and it["target"] != c for it in its])
                    rows = []
                    for r in np.where(keep)[0]:
                        it = its[r]
                        oth = [x for x in it["table"] if x != it["code"]]      # same order as Ctx5.oth
                        m = np.array([x != codemap[(it["k"], c)] for x in oth])  # drop the margin of class c's code
                        rows.append(G[r][:, m].reshape(-1, G.shape[-1]))
                    put((d, j, "loco", c), BB.pooled_basis(np.concatenate(rows)), n_items=int(keep.sum()))
    if "tpl" in parts or "code" in parts:
        for d in ("weekday", "month"):
            variants = ([("T1", "letters"), ("T3", "letters")] if "tpl" in parts else []) + ([("T2", "words")] if "code" in parts else [])
            for tpl, cs in variants:
                tr = Ctx5(ad, d, "edtrain", range(30), [post(1), post(3)], template=tpl, codeset=cs)
                meta.append({"key": f"ctx|{d}|{tpl}|{cs}", **tr.summary()})
                for j in LOOPS:
                    idx, G = path_rows(tr, d, j)
                    put((d, j, f"B6nat_{tpl}_{cs}"), BB.pooled_basis(G.reshape(-1, G.shape[-1])))
                del tr
                torch.cuda.empty_cache()
    print(f"  all bases: {len(B)} in {time.time() - t0:.0f}s", flush=True)
    return B, meta


def geometry(B, doms):
    rows = []
    keys = [k for k in B if len(k) == 3]
    for j in LOOPS:
        kk = [k for k in keys if k[1] == j]
        for a in range(len(kk)):
            for b in range(a + 1, len(kk)):
                A, Bm = B[kk[a]]["U"][:RANK], B[kk[b]]["U"][:RANK]
                rows.append({"loop": j, "a": "|".join(map(str, kk[a])), "b": "|".join(map(str, kk[b])), **BB.overlap_stats(A, Bm)})
    for d in doms:
        rows.append({"loop": "1vs3", "a": f"{d}|1|B6nat", "b": f"{d}|3|B6nat", **BB.overlap_stats(B[(d, 1, "B6nat")]["U"][:RANK],
                                                                                         B[(d, 3, "B6nat")]["U"][:RANK])})
    return pd.DataFrame(rows)


def evaluate(R, te, d, pairs, basis_list, ns, part):
    fit = torch.load(ROOT / f"cache/stage4/fit_{d}.pt", weights_only=False) if d is not None else None
    N = len(CLASSES[te.d])
    geo = []
    for (i, j) in pairs:
        P = pair_inputs(te, i, j)
        idx, H, t, s, q1, q2 = P["idx"], P["H"], P["t"], P["s"], P["q1"], P["q2"]
        Hi = te.S[post(i)][idx]
        n4 = (norms(H) / norms(Hi))[:, None] * editor_delta(fit["editors"][post(i)][N - 1], Hi)
        meta = lambda cond, inp, key="-", rank="-": {"stage": 27, "part": part, "cond": cond, "input": inp, "basis": key,  # noqa: E731
                                                     "rank": str(rank), "src": i, "tgt": j, "site": post(j)}
        R.add(meta("A", "t"), idx, H, t, t)
        R.add(meta("C", "s"), idx, H, s, t)
        R.add(meta("N4", "pred"), idx, H, n4, t)
        R.add(meta("R1", "s"), idx, H, r1_control(P, np.random.default_rng(seed_for(ns, te.d, part, i, j, "R1"))), t)
        for key, b, full, extra_ranks, rows_sel in basis_list(j):
            sel = np.arange(len(idx)) if rows_sel is None else rows_sel(idx)
            if len(sel) == 0:
                continue
            for rank in [RANK] + extra_ranks:
                rr = b["k_free"] if rank == "free" else rank
                U = b["U"][:rr]
                rng = np.random.default_rng(seed_for(ns, te.d, part, i, j, key, str(rank)))
                which = FULL_S if (full and rank == RANK) else LITE_S if rank == RANK else ["F3"]
                Fs = BB.interventions_global(s[sel], U, q1[sel], q2[sel], rng, which)
                for c, D in Fs.items():
                    R.add(meta(c, "s", key, rank), idx[sel], H[sel], D, t[sel])
                if rank == RANK:
                    R.add(meta("F3", "t", key, rank), idx[sel], H[sel], BB.proj(t[sel], U), t[sel])
                    R.add(meta("N5", "pred", key, rank), idx[sel], H[sel], BB.proj(n4[sel], U), t[sel])
                    g = BB.geometry_global(s[sel], t[sel], U, q1[sel], q2[sel], need_rprime=False)
                    pn = BB.proj(n4[sel], U)
                    geo.append(pd.DataFrame({"item": idx[sel], "src": i, "tgt": j, "basis": key, "part": part,
                                             "frac_pred_in": (pn ** 2).sum(1) / (n4[sel] ** 2).sum(1),
                                             **{k: v.astype(np.float32) for k, v in g.items()}}))
    return geo


def main():
    mode = sys.argv[1]
    parts = sys.argv[2].split(",") if len(sys.argv) > 2 else ["dom", "tpl", "code", "loco"]
    t0 = time.time()
    cfg = None
    doms = ["weekday", "month", "symbol", "integer"]
    if mode == "smoke":
        ns, ks = "confirm4", range(3)
    elif mode == "explore":
        ns, ks = "confirm4", range(48)
    else:
        from looplens.v3.freeze import verify
        cfg = json.loads((ROOT / "configs/pilot_v5_confirm.json").read_text())
        verify(cfg)
        ns, ks = cfg["namespace"], range(cfg["n_worlds"])
        doms = cfg["stage27"]["domains"]
    ad = load_model("o14")
    B, meta = build_all(ad, doms, parts, mode)
    tag0 = f"{mode}_{ns}_s27"
    pd.DataFrame(meta).to_csv(OUT / f"{tag0}_bases.csv", index=False)
    geometry(B, doms).to_csv(OUT / f"{tag0}_basis_geometry.csv", index=False)
    np.savez_compressed(CACHE / f"{tag0}_bases.npz", **{"|".join(map(str, k)): v["U"][:RANK].astype(np.float32) for k, v in B.items()})
    info = {"mode": mode, "parts": parts, "domains": doms, "contexts": {}}
    sites = [post(1), post(2), post(3)]
    if "dom" in parts:
        for dt in doms:
            te = Ctx5(ad, dt, ns, ks, sites)
            info["contexts"][f"{dt}|T2|letters"] = te.summary()
            R = Runner5(te.eng, te.items, te.clean, OUT, f"{tag0}dom_{dt}", te.vocab)

            def blist(j, dt=dt):
                out = []
                for d in doms:
                    out.append((f"{d}|B6nat", B[(d, j, "B6nat")], True, ["free", 16, 96], None))
                    out.append((f"{d}|B6rows", B[(d, j, "B6rows")], True, [], None))
                    out.append((f"{d}|B6states", B[(d, j, "B6states")], False, [], None))
                    out.append((f"{d}|B1nat", B[(d, j, "B1nat")], False, [], None))
                    out.append((f"{d}|B10", B[(d, j, "B10")], False, [], None))
                out.append(("mixed", B[("all", j, "mixed")], True, [], None))
                out.append((f"lodo-{dt}", B[(dt, j, "lodo")], True, [], None))
                out.append(("B11", B[(None, j, "B11")], True, [], None))
                out.append((f"{dt}|B6nat|loop{4 - j}", B[(dt, 4 - j, "B6nat")], True, [], None))   # cross-loop
                for v in ("T1_letters", "T3_letters", "T2_words"):
                    if (dt, j, f"B6nat_{v}") in B:
                        out.append((f"{dt}|B6nat_{v}", B[(dt, j, f"B6nat_{v}")], True, [], None))
                return out
            geo = evaluate(R, te, dt, PAIRS, blist, ns, "dom")
            if "loco" in parts and dt in ("weekday", "month"):
                def blist_loco(j, dt=dt, te=te):
                    out = []
                    for c in CLASSES[dt]:
                        sel = lambda idx, c=c: np.where([te.items[i]["query"] == c or te.items[i]["target"] == c for i in idx])[0]  # noqa: E731
                        out.append((f"{dt}|loco|{c}", B[(dt, j, "loco", c)], True, [], sel))
                    return out
                geo += evaluate(R, te, dt, PAIRS, blist_loco, ns, "loco")
            R.save()
            pd.concat(geo, ignore_index=True).to_parquet(OUT / f"{tag0}dom_{dt}_geometry.parquet", compression="zstd")
            del te, R
            torch.cuda.empty_cache()
            print(f"  dom {dt} done ({time.time() - t0:.0f}s)", flush=True)
    for part, variants in (("tpl", [("T1", "letters"), ("T3", "letters")]), ("code", [("T2", "words")])):
        if part not in parts:
            continue
        for dt in ("weekday", "month"):
            for tpl, cs in variants:
                te = Ctx5(ad, dt, ns, ks, sites, template=tpl, codeset=cs)
                info["contexts"][f"{dt}|{tpl}|{cs}"] = te.summary()
                R = Runner5(te.eng, te.items, te.clean, OUT, f"{tag0}{part}_{dt}_{tpl}_{cs}", te.vocab)

                def blist(j, dt=dt):
                    out = [(f"{dt}|B6nat", B[(dt, j, "B6nat")], True, [], None), ("B11", B[(None, j, "B11")], True, [], None)]
                    for v in ("T1_letters", "T3_letters", "T2_words"):
                        if (dt, j, f"B6nat_{v}") in B:
                            out.append((f"{dt}|B6nat_{v}", B[(dt, j, f"B6nat_{v}")], True, [], None))
                    return out
                geo = evaluate(R, te, dt, PAIRS, blist, ns, part)
                R.save()
                pd.concat(geo, ignore_index=True).to_parquet(OUT / f"{tag0}{part}_{dt}_{tpl}_{cs}_geometry.parquet", compression="zstd")
                del te, R
                torch.cuda.empty_cache()
                print(f"  {part} {dt} {tpl} {cs} done ({time.time() - t0:.0f}s)", flush=True)
    info.update(sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, env=env(ad),
                config_sha256=(cfg or {}).get("sha256_of_content"))
    save_json(OUT / f"{tag0}_info.json", info)
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
