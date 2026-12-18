"""Pilot v4 codebook GPU runs on Ouro-1.4B (T2 template, query-token edits): Stages 20, 21, 22.

  v4_codebook.py smoke   DOMAIN                 # confirm3 0-3: identity / target checks, throughput, all stages (few pairs)
  v4_codebook.py explore DOMAIN [N] [STAGES]    # confirm3 0..N-1 (default 64; v3 confirmation worlds = v4 exploration)
  v4_codebook.py confirm DOMAIN [STAGES]        # confirm4 0-299 with the frozen config (verified at start)
  v4_codebook.py prep    DOMAIN                 # confirm4 clean logits + states (before the freeze; no interventions)

STAGES: comma list of s20,s21,s22 (default all that apply to the domain; symbol: s20 post only).
All deltas are built in float64 and injected as replace(h + delta) at the query token. Random directions are seeded
per (namespace, domain, site group, pair, condition) via the v3 seed scheme and indexed by k.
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
sys.path.insert(0, str(ROOT / "scripts"))
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.v2.core import EDIT_SITES, GROUPS, build_world_items, code_token_ids, run_arrays, score_codebook, worlds_hash  # noqa: E402
from looplens.v3.controls import EPS, cos, cov_dirs, iso_dirs, matched, norms, orth_unit, seed_for, subspace_dirs, unit  # noqa: E402
from looplens.v4.design import graph_split, s21_schedule, s22_cases  # noqa: E402
from looplens.v4.radial import (double_matched, draw_in_cap, matching_summary, perp_S, span_basis, split_S,  # noqa: E402
                                subspace_cap_S)
from looplens.v4.runner import Runner4  # noqa: E402

T = "T2"
OUT = ROOT / "results/pilot_v4/runs"
CACHE = ROOT / "cache/pilot_v4"
PAIRS = [(1, 3), (3, 1), (2, 3)]
S22_LOOPS = [3, 1]
N_DIR, N_CORE = 8, 32
K_MIN_CAP = 4
STAGE4_SITES = ["emb"] + [f"it{t}_{s}" for t in (1, 2, 3, 4) for s in ("L06", "L12", "L18", "L24", "post")]
COND_FULL = ["A", "C", "E", "H", "J", "K", "R1", "R2", "R3", "R4", "R5", "R6"]
COND_SYMBOL = ["A", "C", "E", "H", "R1", "R4", "R5"]


def site(group, t):
    return GROUPS[group][t - 1]


def ctx_class():
    from v3_codebook import Ctx  # frozen v3 helper (valid items, partners)
    return Ctx


# ----------------------------------------------------------------------------- donor pool (edtrain 0-191, Stage 4 cache)
class Donors:
    def __init__(self, d, n_worlds=192):
        self.S = np.load(ROOT / f"cache/stage4/edtrain_{d}_states.npy", mmap_mode="r")
        meta = json.loads((ROOT / f"cache/stage4/edtrain_{d}_items.json").read_text())["items"]
        done = json.loads((ROOT / f"cache/stage4/edtrain_{d}_states.done.json").read_text())
        assert done["sites"] == STAGE4_SITES and done["N"] == len(meta)
        self.key = {(int(m["world_id"].rsplit("-", 1)[1]), m["query"]): r for r, m in enumerate(meta)}
        assert all(m["world_id"].startswith(f"edtrain-{d}-") for m in meta)
        self.n_worlds = n_worlds
        self._cache = {}

    def states(self, s):
        if s not in self._cache:
            self._cache[s] = np.asarray(self.S[STAGE4_SITES.index(s), :, 0, :], dtype=np.float64)
        return self._cache[s]

    def h(self, s, w, X):
        w = np.asarray(w)
        assert (w < self.n_worlds).all(), "donor worlds must be edtrain 0-191"
        rows = np.array([self.key[(int(a), b)] for a, b in zip(w, X)])
        return self.states(s)[rows]

    def delta(self, s, w, X, Y):
        return self.h(s, w, Y) - self.h(s, w, X)


def same_prompt_shape(items, a, b):
    A, B = items[a], items[b]
    return A["qpos"] == B["qpos"] and len(A["ids"]) == len(B["ids"]) and A["ids"][:A["qpos"]] == B["ids"][:B["qpos"]]


# ----------------------------------------------------------------------------- Stage 20
def stage20(R, cx, group, prep, ns, pairs, conds, explore):
    d = cx.d
    for (i, j) in pairs:
        si, sj = site(group, i), site(group, j)
        Hi, Hip, Hj, Hjp = cx.H(group, i), cx.H(group, i, True), cx.H(group, j), cx.H(group, j, True)
        di, t = Hip - Hi, Hjp - Hj
        _, _, sin = span_basis(Hj, t)
        ok = (norms(di) > EPS) & (norms(t) > EPS) & (sin > 1e-6)
        idx, di, t, Hj = cx.valid[ok], di[ok], t[ok], Hj[ok]
        n, dim = len(idx), t.shape[1]
        q1, q2, sin = span_basis(Hj, t)
        u, nt, c = unit(t), norms(t), cos(di, t)
        s = nt[:, None] * unit(di)
        p, r = split_S(s, q1, q2)
        rn = norms(r)
        core = explore and d in ("weekday", "month") and group == "post" and (i, j) == (1, 3)
        nd = N_CORE if core else N_DIR
        meta = lambda cond: {"stage": 20, "cond": cond, "src": i, "tgt": j, "group": group, "site": sj}  # noqa: E731
        base = {"n": n, "n_excluded": int((~ok).sum()), "min_sin_ht": float(sin.min())}

        def add(cond, delta, k=0, extra=None):
            R.add(meta(cond), idx, Hj, delta, t, k, chk={**base, **matching_summary(Hj, t, s, delta), **(extra or {})})

        add("A_target", t)
        add("C_nm_src", s)
        if "H" in conds:
            add("H_flip_perp", 2 * (nt * c)[:, None] * u - s)
        if "R4" in conds:
            add("R4_reflect", p - r)
        if "R5" in conds:
            add("R5_proj", p)
        rng = np.random.default_rng(seed_for(ns, d, group, i, j, "E"))
        for k in range(nd):
            v, _ = orth_unit(iso_dirs(n, dim, rng), u)
            E = matched(t, c, v)
            add("E_cos_random", E, k)
            if "R6" in conds and k < N_DIR:
                x = Hj + E
                add("R6_E_rescaled", x * (norms(Hj + s) / norms(x))[:, None] - Hj, k)
        rng = np.random.default_rng(seed_for(ns, d, group, i, j, "R1"))
        for k in range(nd):
            add("R1_iso_dm", double_matched(p, rn, iso_dirs(n, dim, rng), q1, q2), k)
        Zc = prep["sites"][si]["Zc"].astype(np.float64)
        if "J" in conds or "R2" in conds:
            rng = np.random.default_rng(seed_for(ns, d, group, i, j, "J"))
            rng2 = np.random.default_rng(seed_for(ns, d, group, i, j, "R2"))
            for k in range(N_DIR):
                if "J" in conds:
                    v, _ = orth_unit(cov_dirs(n, Zc, rng), u)
                    add("J_cov_random", matched(t, c, v), k)
                if "R2" in conds:
                    add("R2_cov_dm", double_matched(p, rn, cov_dirs(n, Zc, rng2), q1, q2), k)
        P = prep["sites"][si]["P"].astype(np.float64)
        kk = P.shape[1]
        if "K" in conds and kk >= 4:
            rng = np.random.default_rng(seed_for(ns, d, group, i, j, "K"))
            for k in range(N_DIR):
                v, frac = orth_unit(subspace_dirs(n, P, rng), u)
                add("K_subspace_random", matched(t, c, v), k, {"min_perp_frac": float(frac.min())})
        if "R3" in conds:
            Vn, rk = subspace_cap_S(P, q1, q2)
            kc = kk - rk
            info = {"k_U": kk, "rank_QtU": rk, "k_cap": kc}
            if kc >= K_MIN_CAP:
                rng = np.random.default_rng(seed_for(ns, d, group, i, j, "R3"))
                for k in range(N_DIR):
                    v = draw_in_cap(P, Vn, rng)
                    leak = float(np.abs(np.stack([(v * q1).sum(1), (v * q2).sum(1)])).max())
                    inU = float(np.abs(norms(v - (v @ P) @ P.T)).max())
                    add("R3_sub_dm", p + rn[:, None] * v, k, {**info, "max_v_in_S": leak, "max_v_outside_U": inU})
            else:
                R.checks.append({**meta("R3_sub_dm"), **base, **info, "status": "INCONCLUSIVE"})
        print(f"  s20 {d} {group} L{i}->L{j}: n={n}, queued {len(R.blocks)} blocks", flush=True)


# ----------------------------------------------------------------------------- Stage 21
def s21_cases(items, d):
    key = {(it["world_id"], it["query"]): n for n, it in enumerate(items)}
    worlds = sorted({(it["k"], it["world_id"]) for it in items})
    rows = []
    for k, wid in worlds:
        for c in s21_schedule(d, wid, k):
            a, b = key[(wid, c["A"])], key[(wid, c["B"])]
            rows.append({**c, "world": wid, "k": k, "item_a": a, "item_b": b, "code_A": items[a]["code"],
                         "code_B": items[b]["code"], "code_C": items[key[(wid, c["C"])]]["code"],
                         "code_D": items[key[(wid, c["D"])]]["code"], "valid": same_prompt_shape(items, a, b)})
    df = pd.DataFrame(rows)
    df.insert(0, "case", np.arange(len(df)))
    return df


def stage21(R, items, S, don, ns, d, cases, pairs, n_g=(2, 4, 4)):
    V = cases[cases.valid]
    a, b, cid = V.item_a.values, V.item_b.values, V.case.values
    dw = V.donor_world.values
    tcode = V.code_B.values
    for (i, j) in pairs:
        si, sj = f"it{i}_post", f"it{j}_post"
        Hj, t, d7 = S[sj][a], S[sj][b] - S[sj][a], S[si][b] - S[si][a]
        _, _, sin = span_basis(Hj, t)
        ok = (norms(t) > EPS) & (norms(d7) > EPS) & (sin > 1e-6)
        aa, bb, cc, Hj, t, d7, w, tc = a[ok], b[ok], cid[ok], Hj[ok], t[ok], d7[ok], dw[ok], tcode[ok]
        Vo = V[ok]
        n, dim = len(aa), t.shape[1]
        q1, q2, _ = span_basis(Hj, t)
        u, nt = unit(t), norms(t)
        s = nt[:, None] * unit(d7)
        cC = cos(s, t)
        p, r = split_S(s, q1, q2)
        rn = norms(r)
        A_, B_, C_, D_ = Vo.A.values, Vo.B.values, Vo.C.values, Vo.D.values
        donors = {"D1_AB": don.delta(si, w, A_, B_), "D2_AC": don.delta(si, w, A_, C_), "D3_CB": don.delta(si, w, C_, B_),
                  "D4_CD": don.delta(si, w, C_, D_), "D5_BA": don.delta(si, w, B_, A_)}
        meta = lambda cond, dn, g: {"stage": 21, "cond": cond, "donor": dn, "mgroup": g, "src": i, "tgt": j,  # noqa: E731
                                    "group": "post", "site": sj}
        kw = dict(tcode=tc, icf=bb, case=cc, keep_logits=True)
        base = {"n": n, "n_excluded": int((~ok).sum())}
        R.add(meta("A_target", "A", "-"), aa, Hj, t, t, chk=base, **kw)
        R.add(meta("D7_recipient", "D7", "-"), aa, Hj, s, t, chk=base, **kw)

        def groups(dd):
            g1 = nt[:, None] * unit(dd)
            v, _ = orth_unit(dd, u)
            g2 = matched(t, cC, v)
            g3 = p + rn[:, None] * unit(perp_S(dd, q1, q2))
            return {"G1": g1, "G2": g2, "G3": g3}

        for dn, dd in donors.items():
            for g, delta in groups(dd).items():
                R.add(meta(f"{dn}|{g}", dn, g), aa, Hj, delta, t, chk={**base, **matching_summary(Hj, t, s, delta)}, **kw)
        for g, nk in zip(("G1", "G2", "G3"), n_g):
            rng = np.random.default_rng(seed_for(ns, d, "s21", i, j, "D6", g))
            for k in range(nk):
                delta = groups(iso_dirs(n, dim, rng))[g]
                R.add(meta(f"D6_random|{g}", "D6", g), aa, Hj, delta, t, k, chk={**base, **matching_summary(Hj, t, s, delta)}, **kw)
        print(f"  s21 {d} L{i}->L{j}: n={n}, queued {len(R.blocks)} blocks", flush=True)


# ----------------------------------------------------------------------------- Stage 22
def s22_prepare(don, d, split, loops):
    """Prototypes (even / odd edtrain worlds), least-squares potentials (one edge per training world), training
    norm-ratio statistics. All from edtrain 0-191 and training edges only."""
    cls = CLASSES[d]
    train = [tuple(e) for e in split["train"]]
    W = np.arange(don.n_worlds)
    obs = [train[w % len(train)] for w in W]
    M = np.zeros((len(W), len(cls)))
    for r, (X, Y) in enumerate(obs):
        M[r, cls.index(X)] -= 1
        M[r, cls.index(Y)] += 1
    out = {"proto_even": {}, "proto_odd": {}, "phi": {}, "obs": obs}
    for t in loops:
        s = f"it{t}_post"
        for par, name in ((0, "proto_even"), (1, "proto_odd")):
            ws = W[W % 2 == par]
            out[name][t] = {X: don.h(s, ws, [X] * len(ws)).mean(0) for X in cls}
        Dobs = don.delta(s, W, [e[0] for e in obs], [e[1] for e in obs])
        phi, *_ = np.linalg.lstsq(M, Dobs, rcond=None)
        out["phi"][t] = {X: phi[n] for n, X in enumerate(cls)}
    out["ratio"] = {}
    for (i, j) in PAIRS:
        di = don.delta(f"it{i}_post", W, [e[0] for e in obs], [e[1] for e in obs])
        dj = don.delta(f"it{j}_post", W, [e[0] for e in obs], [e[1] for e in obs])
        out["ratio"][(i, j)] = float(np.median(norms(dj) / norms(di)))
    return out


def s22_case_table(items, d, split):
    key = {(it["world_id"], it["query"]): n for n, it in enumerate(items)}
    worlds = sorted({(it["k"], it["world_id"]) for it in items})
    rows = []
    for k, wid in worlds:
        for c in s22_cases(d, wid, k, split):
            a, b = key[(wid, c["A"])], key[(wid, c["B"])]
            rows.append({**{x: y for x, y in c.items() if x != "rnd"}, "rnd": json.dumps(c["rnd"]), "world": wid, "k": k,
                         "item_a": a, "item_b": b, "code_B": items[b]["code"], "valid": same_prompt_shape(items, a, b)})
    df = pd.DataFrame(rows)
    df.insert(0, "case", np.arange(len(df)))
    return df


def stage22(R, items, S, don, d, cases, split, prep22, loops=S22_LOOPS, pairs=PAIRS):
    train = {tuple(e) for e in split["train"]}
    test = {tuple(e) for e in split["test"]}
    V = cases[cases.valid].reset_index(drop=True)
    a, b, cid, tc = V.item_a.values, V.item_b.values, V.case.values, V.code_B.values
    A_, B_, C_, Cp = V.A.values, V.B.values, V.C.values, V.Cprime.values
    rnd = [json.loads(x) for x in V.rnd.values]
    assert all((x, y) in test for x, y in zip(A_, B_))
    for x, y, z, zp in zip(A_, B_, C_, Cp):
        assert (x, z) in train and (z, y) in train and (zp, y) in train and zp not in (x, y, z)
    for x, y, c1, c2 in zip(A_, B_, V.C3a.values, V.C3b.values):
        assert (x, c1) in train and (c1, c2) in train and (c2, y) in train
    for rr in rnd:
        for e1, e2, _, _ in rr:
            assert tuple(e1) in train and tuple(e2) in train

    def edge(s, w, X, Y):
        return don.delta(s, w, X, Y)

    def comps(s, t_):
        """All composed deltas at site s (loop t_)."""
        out = {"T2_same_edge": edge(s, V.w2.values, A_, B_),
               "T3_two_edge": edge(s, V.w1a.values, A_, C_) + edge(s, V.w1b.values, C_, B_),
               "T4_three_edge": edge(s, V.w3a.values, A_, V.C3a.values) + edge(s, V.w3b.values, V.C3a.values, V.C3b.values)
               + edge(s, V.w3c.values, V.C3b.values, B_),
               "T5_prototype": np.stack([prep22["proto_odd"][t_][y] - prep22["proto_even"][t_][x] for x, y in zip(A_, B_)]),
               "T7_inconsistent": edge(s, V.w1a.values, A_, C_) + edge(s, V.w1b.values, Cp, B_),
               "T8_potentials": np.stack([prep22["phi"][t_][y] - prep22["phi"][t_][x] for x, y in zip(A_, B_)])}
        for q in range(2):
            e1 = [rr[q][0] for rr in rnd]
            e2 = [rr[q][1] for rr in rnd]
            out[f"T6_random_edges#{q}"] = (edge(s, [rr[q][2] for rr in rnd], [e[0] for e in e1], [e[1] for e in e1])
                                          + edge(s, [rr[q][3] for rr in rnd], [e[0] for e in e2], [e[1] for e in e2]))
        return out

    for j in loops:
        sj = f"it{j}_post"
        Hj, t = S[sj][a], S[sj][b] - S[sj][a]
        nt = norms(t)
        meta = lambda cond, var: {"stage": 22, "cond": cond, "variant": var, "src": j, "tgt": j, "group": "post", "site": sj}  # noqa: E731
        kw = dict(tcode=tc, icf=b, case=cid, keep_logits=True)
        R.add(meta("T1_target", "raw"), a, Hj, t, t, **kw)
        cp = comps(f"it{j}_post", j)
        n3 = norms(cp["T3_two_edge"])
        for name, dd in cp.items():
            cond, k = (name.split("#")[0], int(name.split("#")[1])) if "#" in name else (name, 0)
            raw = dd if not cond.startswith("T6") else n3[:, None] * unit(dd)
            R.add(meta(cond, "raw"), a, Hj, raw, t, k, chk={"n": len(a), "max_norm_ratio": float((norms(raw) / nt).max())}, **kw)
            R.add(meta(cond, "nm"), a, Hj, nt[:, None] * unit(dd), t, k, **kw)
        print(f"  s22 {d} within L{j}: n={len(a)}, queued {len(R.blocks)} blocks", flush=True)
    for (i, j) in pairs:
        si, sj = f"it{i}_post", f"it{j}_post"
        Hi, Hj, t = S[si][a], S[sj][a], S[sj][b] - S[sj][a]
        nt = norms(t)
        cp = comps(si, i)
        meta = lambda cond, var: {"stage": 22, "cond": cond, "variant": var, "src": i, "tgt": j, "group": "post", "site": sj}  # noqa: E731
        kw = dict(tcode=tc, icf=b, case=cid, keep_logits=True)
        rho = prep22["ratio"][(i, j)]
        for cond in ("T3_two_edge", "T2_same_edge"):
            dd = cp[cond]
            R.add(meta(f"X{cond}", "train_scale"), a, Hj, rho * dd, t, chk={"rho": rho}, **kw)
            R.add(meta(f"X{cond}", "oracle_nm"), a, Hj, nt[:, None] * unit(dd), t, **kw)
            if cond == "T3_two_edge":
                R.add(meta(f"X{cond}", "raw"), a, Hj, dd, t, **kw)
                R.add(meta(f"X{cond}", "s3_scale"), a, Hj, (norms(Hj) / norms(Hi))[:, None] * dd, t, **kw)
        print(f"  s22 {d} cross L{i}->L{j}: queued {len(R.blocks)} blocks", flush=True)


# ----------------------------------------------------------------------------- main
def load_items_clean(ad, cid, d, ns, ks):
    items, worlds = build_world_items(ad.tok, d, T, ns, list(ks))
    if ns == "confirm3":
        z = np.load(ROOT / f"cache/pilot_v3/clean_confirm3_{d}.npz")
        n = len(items)
        assert len(z["logits"]) == 300 * len(CLASSES[d]) and n <= len(z["logits"])
        full, _ = build_world_items(ad.tok, d, T, ns, range(300))
        assert [it["ids"] for it in full[:n]] == [it["ids"] for it in items]
        return items, worlds, z["logits"][:n], {s: z[s][:n].astype(np.float64) for s in EDIT_SITES}, "v3 confirm3 cache (sliced)"
    p = CACHE / f"clean_{ns}_{d}.npz"
    z = np.load(p)
    n = len(items)
    assert len(z["logits"]) == 300 * len(CLASSES[d]) and n <= len(z["logits"]) and list(ks) == list(range(len(ks)))
    return items, worlds, z["logits"][:n], {s: z[s][:n].astype(np.float64) for s in EDIT_SITES}, str(p)


def main():
    from looplens.models.ouro_adapter import OuroAdapter, environment_record
    mode, d = sys.argv[1], sys.argv[2]
    rest = sys.argv[3:]
    t0 = time.time()
    if mode == "explore":
        nw = int(rest[0]) if rest and rest[0].isdigit() else 64
        rest = rest[1:] if rest and rest[0].isdigit() else rest
        ns, ks = "confirm3", range(nw)
    elif mode == "smoke":
        ns, ks = "confirm3", range(4)
    else:
        ns, ks = "confirm4", range(300)
    stages = rest[0].split(",") if rest else (["s20"] if d == "symbol" else ["s20", "s21", "s22"])
    cfg = None
    if mode == "confirm":
        from looplens.v3.freeze import verify
        cfg = json.loads((ROOT / "configs/pilot_v4_confirm.json").read_text())
        verify(cfg)
        assert d in cfg["stage20"]["domains"]
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ad = OuroAdapter()
    cid = code_token_ids(ad.tok)
    if mode == "prep":
        items, worlds = build_world_items(ad.tok, d, T, ns, list(ks))
        n = len(items)
        lg, caps = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=EDIT_SITES,
                              capture_pos=np.array([[it["qpos"]] for it in items]), batch_size=512)
        np.savez(CACHE / f"clean_{ns}_{d}.npz", logits=lg, **{s: caps[s][:, 0] for s in EDIT_SITES})
        sc = score_codebook(items, np.arange(n), lg, lg)
        info = {"domain": d, "namespace": ns, "n_items": n, "n_valid": int(sum(it["valid_pair"] for it in items)),
                "clean_acc": float(sc["retain_source"].mean()), "eligible": float(sc["eligible"].mean()),
                "worlds_hash": worlds_hash(worlds), "sec": time.time() - t0, "env": environment_record(ad)}
        (CACHE / f"clean_{ns}_{d}_info.json").write_text(json.dumps(info, indent=1, default=str))
        print(info, flush=True)
        return
    items, worlds, clean_logits, S, src = load_items_clean(ad, cid, d, ns, ks)
    sm = np.arange(0, len(items), max(1, len(items) // 64))
    lg, _ = run_arrays(ad, items, sm, [""] * len(sm), code_ids=cid)
    cache_dev = float(np.abs(lg - clean_logits[sm]).max())
    assert cache_dev < 0.5 and (lg.argmax(1) == clean_logits[sm].argmax(1)).all(), cache_dev
    clean = score_codebook(items, np.arange(len(items)), clean_logits, clean_logits)
    info = {"cache_max_logit_dev": cache_dev, "mode": mode, "domain": d, "namespace": ns, "n_worlds": len(ks),
            "n_items": len(items), "n_valid": int(sum(it["valid_pair"] for it in items)),
            "clean_acc": float(clean["retain_source"].mean()), "eligible": float(clean["eligible"].mean()),
            "worlds_hash": worlds_hash(worlds), "clean_source": src, "stages": stages}
    print(info, flush=True)
    prep = torch.load(ROOT / f"cache/pilot_v3/prep_{d}.pt", weights_only=False)
    Ctx = ctx_class()
    cx = Ctx(d, items, S, ns)
    tag = f"{mode}_{ns}_{d}"
    pd.DataFrame([{"item": i, "world": it["world_id"], "k": it["k"], "query": it["query"], "code": it["code"],
                   "valid_pair": it["valid_pair"], "eligible": bool(clean["eligible"][i]),
                   "clean_ok": bool(clean["retain_source"][i])} for i, it in enumerate(items)]).to_parquet(OUT / f"{tag}_items.parquet")
    pairs = PAIRS if mode != "smoke" else [(1, 3)]
    info["stage_info"] = {}
    if "s20" in stages:
        R = Runner4(ad, items, cid, clean_logits, OUT, f"{tag}_s20")
        if mode == "smoke":
            Hj = cx.H("post", 3)
            R.add({"stage": 0, "cond": "identity", "src": 3, "tgt": 3, "group": "post", "site": "it3_post"}, cx.valid, Hj,
                  0 * Hj, cx.H("post", 3, True) - Hj)
        groups = ["post"] if d == "symbol" else ["post", "L12"]
        for g in groups:
            stage20(R, cx, g, prep, ns, pairs, COND_SYMBOL if d == "symbol" else COND_FULL, mode != "confirm")
        R.save()
        info["stage_info"]["s20"] = {"n_runs": R.n_runs, "inference_sec": R.t_inf}
    if "s21" in stages or "s22" in stages:
        don = Donors(d)
    if "s21" in stages:
        cases = s21_cases(items, d)
        cases.to_parquet(OUT / f"{tag}_s21_cases.parquet")
        R = Runner4(ad, items, cid, clean_logits, OUT, f"{tag}_s21")
        stage21(R, items, S, don, ns, d, cases, pairs)
        R.save()
        info["stage_info"]["s21"] = {"n_runs": R.n_runs, "inference_sec": R.t_inf, "n_cases": len(cases),
                                     "n_valid_cases": int(cases.valid.sum())}
    if "s22" in stages:
        split = graph_split(d)
        (OUT / f"s22_split_{d}.json").write_text(json.dumps(split, indent=1))
        prep22 = s22_prepare(don, d, split, loops=[1, 2, 3])
        cases = s22_case_table(items, d, split)
        cases.to_parquet(OUT / f"{tag}_s22_cases.parquet")
        R = Runner4(ad, items, cid, clean_logits, OUT, f"{tag}_s22")
        stage22(R, items, S, don, d, cases, split, prep22, loops=S22_LOOPS if mode != "smoke" else [3], pairs=pairs)
        R.save()
        info["stage_info"]["s22"] = {"n_runs": R.n_runs, "inference_sec": R.t_inf, "n_cases": len(cases),
                                     "n_valid_cases": int(cases.valid.sum()),
                                     "ratio": {f"{i}->{j}": v for (i, j), v in prep22["ratio"].items()}}
    if mode == "smoke":
        idx = np.concatenate([cx.valid] * 40)
        V = np.concatenate([cx.H("post", 3)] * 40).astype(np.float32)
        thr = {}
        for bs in (1024, 2048):
            torch.cuda.synchronize()
            ts = time.time()
            run_arrays(ad, items, idx, ["it3_post"] * len(idx), values=V, code_ids=cid, batch_size=bs)
            torch.cuda.synchronize()
            thr[bs] = len(idx) / (time.time() - ts)
        info["throughput_runs_per_s"] = thr
        print("throughput", thr, flush=True)
    info.update(sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, env=environment_record(ad),
                config_sha256=(cfg or {}).get("sha256_of_content"))
    (OUT / f"{tag}_{'-'.join(stages)}_info.json").write_text(json.dumps(info, indent=1, default=str))
    print("done", round(info["sec"]), "s", flush=True)


if __name__ == "__main__":
    main()
