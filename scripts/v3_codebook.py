"""Pilot v3 codebook GPU runs on Ouro-1.4B (T2 template, query-token edits).

  v3_codebook.py smoke   DOMAIN          # 4 test worlds: identity/target-patch checks + batch-size throughput
  v3_codebook.py explore DOMAIN [N]      # test 0..N-1 (default 60): Stage 14 (post, L12), 16, 17
  v3_codebook.py val     DOMAIN          # edtrain 192-239: Stage 16 scalars (selection of the primary unlabeled scalar)
  v3_codebook.py surface DOMAIN [N]      # test 0..N-1 (default 32): Stage 15 norm-angle grid (post)
  v3_codebook.py confirm DOMAIN          # confirm3 0-299: Stage 14, 16, 17 with the frozen config

All interventions replace h_j at the query token of loop j's site by h_j + delta (delta built in float64).
Per run we store causal scores, the injected-delta geometry relative to the target oracle delta d_j, and the
BF16 deviation of the actually injected delta. Random directions are seeded per (namespace, domain, site, pair,
condition) and indexed by k.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.v2.core import (EDIT_SITES, GROUPS, build_world_items, code_token_ids, editor_delta,  # noqa: E402
                              run_arrays, score_codebook, worlds_hash)
from looplens.v3.controls import (EPS, check, cos, cov_dirs, iso_dirs, matched, norms, orth_unit,  # noqa: E402
                                  seed_for, subspace_dirs, unit)

T = "T2"
OUT = ROOT / "results/pilot_v3/runs"
CACHE = ROOT / "cache/pilot_v3"
S14_PAIRS = [(1, 3), (3, 1), (2, 3)]
S16_PRIMARY = [(1, 3), (1, 2), (2, 3)]
S16_OFFLINE = [(3, 1), (2, 1), (3, 2)]
S15_ALPHA = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
S15_COS = [round(0.1 * k, 1) for k in range(11)]
N_D, N_E, N_E_CORE, N_J, N_K, N_SURF = 4, 8, 32, 8, 8, 4
K_MIN = 4


def site(group, t):
    return GROUPS[group][t - 1]


class Runner:
    """Accumulates blocks (same site, item subset, delta) and runs them in chunks."""

    def __init__(self, ad, items, cid, clean_logits, tag, chunk=48000, bs=1024):
        self.ad, self.items, self.cid, self.clean = ad, items, cid, clean_logits
        self.tag, self.chunk, self.bs = tag, chunk, bs
        self.blocks, self.checks, self.pending, self.recs = [], [], [], []
        self.npend = 0
        self.n_runs = 0
        self.t_inf = 0.0

    def add(self, meta, idx, Hj, delta, dj, k=0, chk=None):
        bid = len(self.blocks)
        self.blocks.append({**meta, "block": bid, "k": k, "n": len(idx)})
        if chk is not None:
            self.checks.append({**meta, "k": k, **chk})
        nj = norms(dj)
        geo = {"rel_norm": norms(delta) / nj, "cos_u": cos(delta, dj)}
        self.pending.append((bid, idx, Hj, delta, site(meta["group"], meta["tgt"]), geo))
        self.npend += len(idx)
        if self.npend >= self.chunk:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        P = self.pending
        idx = np.concatenate([p[1] for p in P])
        H32 = np.concatenate([p[2] for p in P]).astype(np.float32)
        D64 = np.concatenate([p[3] for p in P])
        V = (np.concatenate([p[2] for p in P]) + D64).astype(np.float32)
        sites = np.concatenate([[p[4]] * len(p[1]) for p in P])
        t0 = time.time()
        lg, _ = run_arrays(self.ad, self.items, idx, sites, values=V, code_ids=self.cid, batch_size=self.bs)
        self.t_inf += time.time() - t0
        # BF16 deviation of the injected delta (on GPU)
        dev = self.ad.device
        rat, cb = [], []
        for s0 in range(0, len(idx), 8192):
            v = torch.from_numpy(V[s0:s0 + 8192]).to(dev)
            h = torch.from_numpy(H32[s0:s0 + 8192]).to(dev)
            want = torch.from_numpy(D64[s0:s0 + 8192]).to(dev)
            eff = (v.to(torch.bfloat16).float() - h).double()
            rat.append((eff.norm(dim=1) / want.norm(dim=1)).cpu().numpy())
            cb.append(torch.nn.functional.cosine_similarity(eff, want, dim=1).cpu().numpy())
        sc = score_codebook(self.items, idx, lg, self.clean)
        rec = {"block": np.concatenate([[p[0]] * len(p[1]) for p in P]).astype(np.int32), "item": idx.astype(np.int32),
               "success": sc["success"], "retain_source": sc["retain_source"], "unrelated": sc["unrelated"],
               "eligible": sc["eligible"], "margin_change": sc["margin_change"].astype(np.float32),
               "target_prob_change": sc["target_prob_change"].astype(np.float32),
               "rel_norm": np.concatenate([p[5]["rel_norm"] for p in P]).astype(np.float32),
               "cos_u": np.concatenate([p[5]["cos_u"] for p in P]).astype(np.float32),
               "bf16_norm_ratio": np.concatenate(rat).astype(np.float32), "bf16_cos": np.concatenate(cb).astype(np.float32)}
        self.recs.append(pd.DataFrame(rec))
        self.n_runs += len(idx)
        self.pending, self.npend = [], 0
        print(f"  flushed {len(idx)} runs (total {self.n_runs}, {len(idx) / (time.time() - t0):.0f} runs/s)", flush=True)

    def save(self, name):
        self.flush()
        OUT.mkdir(parents=True, exist_ok=True)
        if self.recs:
            pd.concat(self.recs, ignore_index=True).to_parquet(OUT / f"{name}_runs.parquet", compression="zstd")
        pd.DataFrame(self.blocks).to_parquet(OUT / f"{name}_blocks.parquet")
        pd.DataFrame(self.checks).to_csv(OUT / f"{name}_checks.csv", index=False)


# ----------------------------------------------------------------------------- shared context per (group, pair)
class Ctx:
    def __init__(self, d, items, S, ns):
        self.d, self.items, self.S, self.ns = d, items, S, ns
        valid = np.array([i for i, it in enumerate(items) if it["valid_pair"]])
        self.part_all = np.array([it["partner"] for it in items])
        key = {(it["world_id"], it["query"]): i for i, it in enumerate(items)}
        cls = CLASSES[d]
        ks = sorted({it["k"] for it in items})
        knext = {k: ks[(n + 1) % len(ks)] for n, k in enumerate(ks)}
        wname = {it["k"]: it["world_id"] for it in items}
        rng = np.random.default_rng(seed_for(ns, d, "alt"))
        alt = []
        for i in valid:
            c = items[i]["query"]
            ch = [x for x in cls if x not in (c, items[i]["target"])]
            alt.append(key[(items[i]["world_id"], ch[rng.integers(len(ch))])])
        self.alt = np.array(alt)
        self.ww = np.array([key[(wname[knext[items[i]["k"]]], items[i]["query"])] for i in valid])
        self.wwp = self.part_all[self.ww]
        self.valid = valid
        self.part = self.part_all[valid]

    def H(self, group, t, cf=False):
        return self.S[site(group, t)][self.part if cf else self.valid]


def stage14(R, cx, group, prep, ns, pairs=S14_PAIRS):
    d = cx.d
    for (i, j) in pairs:
        si = site(group, i)
        Hi, Hip, Hj, Hjp = cx.H(group, i), cx.H(group, i, True), cx.H(group, j), cx.H(group, j, True)
        di, dj = Hip - Hi, Hjp - Hj
        ok = (norms(di) > EPS) & (norms(dj) > EPS)
        idx = cx.valid[ok]
        di, dj, Hj = di[ok], dj[ok], Hj[ok]
        u, nj, c = unit(dj), norms(dj), cos(di, dj)
        meta = lambda cond: {"stage": 14, "cond": cond, "src": i, "tgt": j, "group": group}  # noqa: E731
        C = nj[:, None] * unit(di)
        G = (nj * c)[:, None] * u
        Hf = 2 * G - C
        R.add(meta("A_target"), idx, Hj, dj, dj, chk=check(dj, dj, nj, np.ones(len(nj))))
        R.add(meta("B_src_oracle"), idx, Hj, di, dj, chk=check(di, dj, norms(di), c))
        R.add(meta("C_nm_src_oracle"), idx, Hj, C, dj, chk=check(C, dj, nj, c))
        R.add(meta("G_projection"), idx, Hj, G, dj, chk=check(G, dj, nj * np.abs(c), np.sign(c)))
        R.add(meta("H_flip_perp"), idx, Hj, Hf, dj, chk=check(Hf, dj, nj, c))
        for cond, dd in (("F", cx.S[si][cx.alt[ok]] - Hi[ok]), ("I", cx.S[si][cx.wwp[ok]] - cx.S[si][cx.ww[ok]])):
            nm = nj[:, None] * unit(dd)
            R.add(meta(f"{cond}_{'wrong_class' if cond == 'F' else 'other_world'}_nm"), idx, Hj, nm, dj,
                  chk=check(nm, dj, nj, cos(dd, dj)))
            v, _ = orth_unit(dd, u)
            cm = matched(dj, c, v)
            R.add(meta(f"{cond}_{'wrong_class' if cond == 'F' else 'other_world'}_cm"), idx, Hj, cm, dj,
                  chk=check(cm, dj, nj, c, v))
        rng = np.random.default_rng(seed_for(ns, d, group, i, j, "D"))
        for k in range(N_D):
            dd = nj[:, None] * unit(iso_dirs(len(idx), dj.shape[1], rng))
            R.add(meta("D_random_nm"), idx, Hj, dd, dj, k, chk=check(dd, dj, nj, cos(dd, dj)))
        ke = N_E_CORE if (d in ("weekday", "month") and group == "post" and (i, j) == (1, 3)) else N_E
        rng = np.random.default_rng(seed_for(ns, d, group, i, j, "E"))
        for k in range(ke):
            v, _ = orth_unit(iso_dirs(len(idx), dj.shape[1], rng), u)
            dd = matched(dj, c, v)
            R.add(meta("E_cos_random" if k < N_E else "E_cos_random_extra"), idx, Hj, dd, dj, k, chk=check(dd, dj, nj, c, v))
        Zc = prep["sites"][si]["Zc"].astype(np.float64)
        rng = np.random.default_rng(seed_for(ns, d, group, i, j, "J"))
        for k in range(N_J):
            v, _ = orth_unit(cov_dirs(len(idx), Zc, rng), u)
            dd = matched(dj, c, v)
            R.add(meta("J_cov_random"), idx, Hj, dd, dj, k, chk=check(dd, dj, nj, c, v))
        P, kk = prep["sites"][si]["P"], prep["sites"][si]["k"]
        if kk >= K_MIN:
            rng = np.random.default_rng(seed_for(ns, d, group, i, j, "K"))
            for k in range(N_K):
                v, frac = orth_unit(subspace_dirs(len(idx), P, rng), u)
                dd = matched(dj, c, v)
                ch = check(dd, dj, nj, c, v)
                ch["min_perp_frac"] = float(frac.min())
                R.add(meta("K_subspace_random"), idx, Hj, dd, dj, k, chk=ch)


def stage16(R, cx, group, fit, prep, scal, wiki, cfg2, pairs_primary=S16_PRIMARY, pairs_offline=S16_OFFLINE):
    d = cx.d
    r = len(CLASSES[d]) - 1
    kap = prep["scalars"]["kappa"]
    for j in sorted({p[1] for p in pairs_primary + pairs_offline}):
        sj = site(group, j)
        Hj, Hjp = cx.H(group, j), cx.H(group, j, True)
        dj = Hjp - Hj
        dn = editor_delta(fit["editors"][sj][r], Hj)
        a1 = cfg2["alpha"][f"{d}|{group}|{j}|{j}|C12p_scalar_pred"]
        meta = lambda cond, a: {"stage": 16, "cond": cond, "src": j, "tgt": j, "group": group, "alpha": a}  # noqa: E731
        R.add(meta("N0_native", 1.0), cx.valid, Hj, dn, dj)
        R.add(meta("N1_native_valscalar", a1), cx.valid, Hj, a1 * dn, dj)
        R.add(meta("N2_native_kappa", kap[sj]), cx.valid, Hj, kap[sj] * dn, dj)
        kls = prep["scalars"]["kappa_ls"][sj]
        R.add(meta("N2ls_native_lsslope", kls), cx.valid, Hj, kls * dn, dj)
    for (i, j) in pairs_primary + pairs_offline:
        primary = (i, j) in pairs_primary
        si, sj = site(group, i), site(group, j)
        Hi, Hj, Hjp = cx.H(group, i), cx.H(group, j), cx.H(group, j, True)
        dj = Hjp - Hj
        Ei = fit["editors"][si][r]
        dp = editor_delta(Ei, Hi)
        key = f"{group}|{i}|{j}"
        w = wiki["sites"]
        sc = {"S0_unit": 1.0, "S1_wiki_rms": scal["wikitext"][key]["S1"], "S2_wiki_crms": scal["wikitext"][key]["S2"],
              "S3_example_norm": norms(Hj) / norms(Hi),
              "S4_example_cnorm": norms(Hj - w[sj]["mu"]) / norms(Hi - w[si]["mu"]),
              "S5_wiki_median": scal["wikitext"][key]["S5"], "S5t_task_median": prep["scalars"]["S5t"][key],
              "S6_editor_ratio": prep["scalars"]["S6"][key],
              "S7_valscalar": cfg2["alpha"][f"{d}|{group}|{i}|{j}|C12p_scalar_pred"],
              "S8_oracle_norm": norms(dj) / norms(dp)}
        keep = list(sc) if primary else ["S0_unit", "S1_wiki_rms", "S2_wiki_crms", "S3_example_norm", "S7_valscalar",
                                         "S8_oracle_norm"]
        if primary:
            for b in ("S1_wiki_rms", "S2_wiki_crms", "S3_example_norm", "S4_example_cnorm", "S5_wiki_median"):
                sc[b.split("_")[0] + "k" + "_" + "_".join(b.split("_")[1:])] = sc[b] * kap[si]
            keep = list(sc)
        for name in keep:
            a = sc[name]
            arr = np.broadcast_to(np.asarray(a, np.float64), (len(Hj),))
            R.add({"stage": 16, "cond": name, "src": i, "tgt": j, "group": group,
                   "alpha": float(np.median(arr))}, cx.valid, Hj, arr[:, None] * dp, dj)
        R.add({"stage": 16, "cond": "C2_direct", "src": i, "tgt": j, "group": group, "alpha": np.nan}, cx.valid, Hj,
              editor_delta(Ei, Hj), dj)
        if primary:
            dn = editor_delta(fit["editors"][sj][r], Hj)
            R.add({"stage": 16, "cond": "C6_nm_to_native", "src": i, "tgt": j, "group": group, "alpha": np.nan},
                  cx.valid, Hj, dp * (norms(dn) / norms(dp))[:, None], dj)


def apply_spec(spec, H, t):
    if "W" in spec:
        return H @ spec["W"] + spec["b"]
    if "Vin" in spec:  # shared bases + per-loop core
        return ((H - spec["mx"][t]) @ spec["Vin"]) @ spec["D"][t] @ spec["Uout"].T + spec["my"][t]
    if spec.get("norm"):
        st = spec["stats"][t]
        return editor_delta(spec, (H - st["mu"]) / st["rms"]) * st["rms"]
    return editor_delta(spec, H)


def stage17(R, cx, group, specs):
    for (g, method, t), spec in specs["specs"].items():
        if g != group:
            continue
        Hj, Hjp = cx.H(group, t), cx.H(group, t, True)
        R.add({"stage": 17, "cond": method, "src": 0, "tgt": t, "group": group}, cx.valid, Hj, apply_spec(spec, Hj, t),
              Hjp - Hj)


def stage15(R, cx, prep, ns):
    d, group = cx.d, "post"
    for j in (3, 1):
        Hj, Hjp = cx.H(group, j), cx.H(group, j, True)
        dj = Hjp - Hj
        u = unit(dj)
        rng = np.random.default_rng(seed_for(ns, d, group, j, "surface-iso"))
        vs = [orth_unit(iso_dirs(len(dj), dj.shape[1], rng), u)[0] for _ in range(N_SURF)]
        for a in S15_ALPHA:
            R.add({"stage": 15, "cond": "c1", "vtype": "any", "src": 0, "tgt": j, "group": group, "alpha": a, "cgrid": 1.0},
                  cx.valid, Hj, a * dj, dj)
            for c in S15_COS[:-1]:
                for k, v in enumerate(vs):
                    R.add({"stage": 15, "cond": "iso", "vtype": "iso", "src": 0, "tgt": j, "group": group, "alpha": a,
                           "cgrid": c}, cx.valid, Hj, matched(dj, c, v, a), dj, k)
    for (i, j) in S14_PAIRS:
        si = site(group, i)
        Hi, Hip, Hj, Hjp = cx.H(group, i), cx.H(group, i, True), cx.H(group, j), cx.H(group, j, True)
        di, dj = Hip - Hi, Hjp - Hj
        u = unit(dj)
        vsem, frac = orth_unit(di, u)
        ok = frac >= 0.05
        rng = np.random.default_rng(seed_for(ns, d, group, i, j, "surface-cov"))
        Zc = prep["sites"][si]["Zc"].astype(np.float64)
        vc = [orth_unit(cov_dirs(len(dj), Zc, rng), u)[0] for _ in range(N_SURF)]
        for a in S15_ALPHA:
            for c in S15_COS[:-1]:
                m = {"stage": 15, "src": i, "tgt": j, "group": group, "alpha": a, "cgrid": c}
                R.add({**m, "cond": "sem", "vtype": "sem"}, cx.valid[ok], Hj[ok], matched(dj[ok], c, vsem[ok], a), dj[ok])
                for k, v in enumerate(vc):
                    R.add({**m, "cond": "cov", "vtype": "cov"}, cx.valid, Hj, matched(dj, c, v, a), dj, k)


# ----------------------------------------------------------------------------- main
def load_clean(ad, items, cid, ns, d, tag):
    from looplens.v2.core import run_arrays as ra
    for p in (ROOT / f"cache/pilot_v2/clean_{tag}.npz", CACHE / f"clean_{tag}.npz"):
        if p.exists():
            z = np.load(p)
            if len(z["logits"]) == len(items):
                return z["logits"], {s: z[s].astype(np.float64) for s in EDIT_SITES}, str(p)
    n = len(items)
    lg, caps = ra(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=EDIT_SITES,
                  capture_pos=np.array([[it["qpos"]] for it in items]))
    p = CACHE / f"clean_{tag}.npz"
    np.savez(p, logits=lg, **{s: caps[s][:, 0] for s in EDIT_SITES})
    return lg, {s: caps[s][:, 0].astype(np.float64) for s in EDIT_SITES}, str(p)


def main():
    from looplens.models.ouro_adapter import OuroAdapter, environment_record
    mode, d = sys.argv[1], sys.argv[2]
    t0 = time.time()
    ns, ks = {"smoke": ("test", range(4)), "explore": ("test", range(int(sys.argv[3]) if len(sys.argv) > 3 else 60)),
              "val": ("edtrain", range(192, 240)),
              "surface": ("test", range(int(sys.argv[3]) if len(sys.argv) > 3 else 32)),
              "confirm": ("confirm3", range(300))}[mode]
    cfg3 = None
    if mode == "confirm":
        from looplens.v3.freeze import verify
        cfg3 = json.loads((ROOT / "configs/pilot_v3_confirm.json").read_text())
        verify(cfg3)  # content hash + frozen artifacts/code unchanged since the freeze commit
        sel = json.loads((ROOT / "results/pilot_v3/stage16/primary_selection.json").read_text())["primary_unlabeled_scalar"]
        assert cfg3["stage16"]["primary_scalar"] == sel and d in cfg3["codebook"]["domains"]
    CACHE.mkdir(parents=True, exist_ok=True)
    ad = OuroAdapter()
    cid = code_token_ids(ad.tok)
    items, worlds = build_world_items(ad.tok, d, T, ns, list(ks))
    tag = {"test": f"test_{d}", "edtrain": f"edtrain_{d}", "confirm3": f"confirm3_{d}"}[ns]
    if ns == "test" and len(ks) < 300:  # v2 clean cache covers test 0-299 in order: slice it
        z = np.load(ROOT / f"cache/pilot_v2/clean_test_{d}.npz")
        full, _ = build_world_items(ad.tok, d, T, "test", range(300))
        n = len(items)
        assert [it["ids"] for it in full[:n]] == [it["ids"] for it in items]
        clean_logits, S, src = z["logits"][:n], {s: z[s][:n].astype(np.float64) for s in EDIT_SITES}, "v2 test cache (sliced)"
    else:
        clean_logits, S, src = load_clean(ad, items, cid, ns, d, tag)
    if mode != "smoke":
        # verify the cached clean logits on a sample of items (recompute)
        sm = np.arange(0, len(items), max(1, len(items) // 64))
        lg, _ = run_arrays(ad, items, sm, [""] * len(sm), code_ids=cid)
        cache_dev = float(np.abs(lg - clean_logits[sm]).max())
        print("max |recomputed - cached clean logit| on", len(sm), "items:", cache_dev, flush=True)
        assert cache_dev < 0.5 and (lg.argmax(1) == clean_logits[sm].argmax(1)).all()
    clean = score_codebook(items, np.arange(len(items)), clean_logits, clean_logits)
    info = {"cache_max_logit_dev": locals().get("cache_dev"), "mode": mode, "domain": d, "namespace": ns, "n_worlds": len(ks), "n_items": len(items),
            "n_valid": int(sum(it["valid_pair"] for it in items)), "clean_acc": float(clean["retain_source"].mean()),
            "eligible": float(clean["eligible"].mean()), "worlds_hash": worlds_hash(worlds), "clean_source": src}
    print(info, flush=True)
    fit = torch.load(ROOT / f"cache/stage4/fit_{d}.pt", weights_only=False)
    prep = torch.load(CACHE / f"prep_{d}.pt", weights_only=False)
    wiki = torch.load(CACHE / "wikitext_stats.pt", weights_only=False)
    scal = json.loads((ROOT / "results/pilot_v3/prep/scalars.json").read_text())
    cfg2 = json.loads((ROOT / "configs/pilot_v2_stage8.json").read_text())
    specs_path = CACHE / f"stage17/specs_{d}.pt"
    specs = torch.load(specs_path, weights_only=False) if specs_path.exists() else None
    cx = Ctx(d, items, S, ns)
    name = f"{mode}_{ns}_{d}"
    pd.DataFrame([{"item": i, "world": it["world_id"], "k": it["k"], "query": it["query"], "valid_pair": it["valid_pair"],
                   "eligible": bool(clean["eligible"][i])} for i, it in enumerate(items)]).to_parquet(
        OUT.mkdir(parents=True, exist_ok=True) or OUT / f"{name}_items.parquet")
    if mode == "smoke":
        R = Runner(ad, items, cid, clean_logits, name)
        Hj = cx.H("post", 3)
        R.add({"stage": 0, "cond": "identity", "src": 3, "tgt": 3, "group": "post"}, cx.valid, Hj, 0 * Hj + 1e-30,
              cx.H("post", 3, True) - Hj)
        stage14(R, cx, "post", prep, ns, pairs=[(1, 3)])
        R.flush()
        df = pd.concat(R.recs).merge(pd.DataFrame(R.blocks), on="block")
        print(df.groupby("cond").success.mean().round(3).to_string())
        # throughput by batch size on a fixed set of runs
        idx = np.concatenate([cx.valid] * 40)
        V = np.concatenate([Hj] * 40).astype(np.float32)
        thr = {}
        for bs in (512, 1024, 2048):
            torch.cuda.synchronize()
            ts = time.time()
            run_arrays(ad, items, idx, ["it3_post"] * len(idx), values=V, code_ids=cid, batch_size=bs)
            torch.cuda.synchronize()
            thr[bs] = len(idx) / (time.time() - ts)
        info["throughput_runs_per_s"] = thr
        print("throughput", thr, flush=True)
        R.save(name)
    else:
        R = Runner(ad, items, cid, clean_logits, name)
        if mode == "surface":
            stage15(R, cx, prep, ns)
        else:
            for group in ("post", "L12"):
                if mode in ("explore", "confirm"):
                    stage14(R, cx, group, prep, ns)
                stage16(R, cx, group, fit, prep, scal, wiki, cfg2)
                if mode in ("explore", "confirm") and specs is not None:
                    stage17(R, cx, group, specs)
                print(group, "queued", len(R.blocks), "blocks", f"{time.time() - t0:.0f}s", flush=True)
        R.save(name)
    info.update(n_runs=R.n_runs, inference_sec=R.t_inf, sec=time.time() - t0,
                peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, env=environment_record(ad),
                config_sha256=(cfg3 or {}).get("sha256_of_content"),
                stage17_specs=str(specs_path) if specs is not None else None)
    (OUT / f"{name}_info.json").write_text(json.dumps(info, indent=1, default=str))
    print("done", round(info["sec"]), "s", R.n_runs, "runs", flush=True)


if __name__ == "__main__":
    main()
