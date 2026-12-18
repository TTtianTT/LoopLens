"""Pilot v3 Stage 18: context-dependent entity binding on Ouro-1.4B (post-norm sites).

  v3_binding.py calib        (GPU) bcalib 0-99: clean accuracy for B1/B2 x N in {2,3,4}; choose (template, N) by the
                             pre-registered capability rule; patch screening on the chosen config: (a) single
                             position, (b) query+suffix multi-position, (c) persistent same-position patch at loops j..3,
                             (d) full post-binding span; btrain 0-239 states (src/cf/wrong) at query..last positions.
  v3_binding.py fit          (CPU) readers (answer decoding at query entity / suffix positions) and ridge-RRR editors
                             (rank N-1) at every query..last position and loops 1-3; selection report.
  v3_binding.py run NS N [CFG] (GPU) transfer conditions at the mediator in CFG (default the frozen
                             configs/pilot_v3_confirm.json; exploration uses configs/pilot_v3_binding_explore.json).
Loop-4 post-norm is the readout state and is never patched.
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
from looplens.models.loop_hooks import Capture, Intervention, parse_site  # noqa: E402
from looplens.v2.core import editor_delta, fast_forward  # noqa: E402
from looplens.v3.binding import ATTRS, LEXICAL, attr_token_ids, make_world, pos_of, world_items  # noqa: E402
from looplens.v3.controls import cos, iso_dirs, matched, norms, orth_unit, seed_for, unit  # noqa: E402

OUT = ROOT / "results/pilot_v3/stage18"
CACHE = ROOT / "cache/pilot_v3/stage18"
POST = ["it1_post", "it2_post", "it3_post", "it4_post"]
LOOPS = (1, 2, 3)


def build(tok, template, n, ns, ks):
    items = []
    for k in ks:
        w = make_world(template, n, ns, k)
        for it in world_items(w, tok):
            it["k"] = k
            items.append(it)
    return items


def forward(ad, ids_list, aid, ivs_fn=None, cap_sites=(), cap_pos=None, bs=256):
    """Batched forward over equal-length prompts. ivs_fn(rows_global) -> list of Intervention for a batch.
    Returns attribute logits [R, len(aid)] and captures {site: [R, K, d]}."""
    R = len(ids_list)
    out = np.zeros((R, len(aid)), np.float32)
    caps = {s: None for s in cap_sites}
    a = torch.tensor(aid, device=ad.device)
    for b0 in range(0, R, bs):
        rows = np.arange(b0, min(R, b0 + bs))
        batch = ad.collate([ids_list[i] for i in rows])
        ivs = ivs_fn(rows) if ivs_fn else []
        cap = Capture([parse_site(s) for s in cap_sites], torch.as_tensor(cap_pos[rows])) if cap_sites else None
        lg = fast_forward(ad, batch, ivs, cap)
        out[rows] = lg[:, a].cpu().numpy()
        if cap is not None:
            for s in cap_sites:
                v = cap.out[s].numpy()
                if caps[s] is None:
                    caps[s] = np.zeros((R,) + v.shape[1:], np.float32)
                caps[s][rows] = v
    return out, caps


def replace_iv(site, rows_local, pos, values):
    return Intervention(parse_site(site), torch.as_tensor(rows_local), torch.as_tensor(pos), "replace",
                        value=torch.as_tensor(values, dtype=torch.float32))


def score(items, lg, lg_src_clean, n, target_key="target"):
    at = items[0]["attrs"]
    ti = np.array([at.index(it[target_key]) for it in items])
    si = np.array([at.index(it["answer"]) for it in items])
    L = lg[:, :n]
    L0 = lg_src_clean[:, :n]
    ar = np.arange(len(items))
    pred = L.argmax(1)
    return {"success": pred == ti, "retain_source": pred == si,
            "margin_change": (L[ar, ti] - L[ar, si]) - (L0[ar, ti] - L0[ar, si])}


# ----------------------------------------------------------------------------- calibration
def calib():
    from looplens.models.ouro_adapter import OuroAdapter, environment_record
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    ad = OuroAdapter()
    acc = []
    for tp in ("B1", "B2"):
        aid = attr_token_ids(ad.tok, tp)
        for n in (2, 3, 4):
            items = build(ad.tok, tp, n, "bcalib", range(100))
            ls, _ = forward(ad, [it["ids"] for it in items], aid)
            lc, _ = forward(ad, [it["ids_cf"] for it in items], aid)
            at = items[0]["attrs"]
            a_s = ls[:, :n].argmax(1) == np.array([at.index(it["answer"]) for it in items])
            a_c = lc[:, :n].argmax(1) == np.array([at.index(it["target"]) for it in items])
            acc.append({"template": tp, "n": n, "n_items": len(items), "clean_acc": float(a_s.mean()),
                        "cf_acc": float(a_c.mean()), "eligible": float((a_s & a_c).mean()), "chance": 1 / n})
            print(acc[-1], flush=True)
    A = pd.DataFrame(acc)
    A.to_csv(OUT / "calibration_accuracy.csv", index=False)
    ok = A[(A.clean_acc >= 0.85) & (A.cf_acc >= 0.85)]
    info = {"accuracy": acc}
    if ok.empty:
        info["choice"] = None
        info["status"] = "INCONCLUSIVE: no template/N with clean and counterfactual accuracy >= 0.85"
        (OUT / "calib_info.json").write_text(json.dumps(info, indent=1))
        print(info["status"])
        return
    nmax = ok.n.max()
    best = ok[ok.n == nmax].assign(m=lambda x: np.minimum(x.clean_acc, x.cf_acc)).sort_values("m", ascending=False).iloc[0]
    tp, n = best.template, int(best.n)
    info["choice"] = {"template": tp, "n": n, "rule": "largest N with clean and cf acc >= 0.85; tie -> higher min(acc)"}
    print("choice", info["choice"], flush=True)
    aid = attr_token_ids(ad.tok, tp)
    items = build(ad.tok, tp, n, "bcalib", range(100))
    L = len(items[0]["ids"])
    qpos = items[0]["qpos"]
    assert all(it["qpos"] == qpos and len(it["ids"]) == L for it in items)
    d0 = min(min(it["diff_pos"]) for it in items)
    allpos = np.tile(np.arange(L), (len(items), 1))
    ls, Cs = forward(ad, [it["ids"] for it in items], aid, cap_sites=POST[:3], cap_pos=allpos)
    lc, Cc = forward(ad, [it["ids_cf"] for it in items], aid, cap_sites=POST[:3], cap_pos=allpos)
    at = items[0]["attrs"]
    elig = (ls[:, :n].argmax(1) == np.array([at.index(it["answer"]) for it in items])) & \
           (lc[:, :n].argmax(1) == np.array([at.index(it["target"]) for it in items]))
    rows = []

    def patch(name, scope, j, spec):
        """spec: list of (loop t, positions array). Oracle: replace src states by cf states."""
        def ivs(r):
            out = []
            for t, P in spec:
                rl = np.repeat(np.arange(len(r)), len(P))
                pp = np.tile(P, len(r))
                vals = Cc[POST[t - 1]][np.repeat(r, len(P)), pp]
                out.append(replace_iv(POST[t - 1], rl, pp, vals))
            return out
        lg, _ = forward(ad, [it["ids"] for it in items], aid, ivs_fn=ivs)
        sc = score(items, lg, ls, n)
        rows.append({"name": name, "scope": scope, "loop": j, "positions": [int(p) for _, P in spec for p in P][:12],
                     "success": float(sc["success"].mean()), "success_eligible": float(sc["success"][elig].mean()),
                     "retain_source": float(sc["retain_source"].mean()), "n": len(items), "n_eligible": int(elig.sum())})

    suffix = list(range(qpos + 1, L))
    for j in LOOPS:
        patch("query_entity", "a_single", j, [(j, np.array([qpos]))])
        for p in suffix:
            patch(f"suffix_{p - qpos:+d}" if p != L - 1 else "final", "a_single", j, [(j, np.array([p]))])
        patch("query+suffix", "b_multi", j, [(j, np.arange(qpos, L))])
        for nm, p in (("query_entity", qpos), ("final", L - 1)):
            patch(f"persistent_{nm}", "c_persistent", j, [(t, np.array([p])) for t in range(j, 4)])
        patch("post_binding_span", "d_full", j, [(j, np.arange(d0, L))])
        print("patched loop", j, f"{time.time() - t0:.0f}s", flush=True)
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "patch_screen.csv", index=False)
    print(P.to_string(), flush=True)
    # mediator rule
    single = P[P.scope == "a_single"]
    valid = single[single.success_eligible >= 0.8]
    cnt = valid.groupby("name").loop.nunique()
    mins = single.groupby("name").success_eligible.min()
    cands = cnt[cnt >= 2]
    if len(cands):
        top = sorted(cands.index, key=lambda nm: (-cands[nm], -mins[nm]))[0]
        med = {"type": "single", "name": top, "loops": sorted(valid[valid.name == top].loop.tolist())}
    else:
        mv = P[(P.scope == "b_multi") & (P.success_eligible >= 0.8)]
        med = ({"type": "multi (NON-LOCAL)", "name": "query+suffix", "loops": sorted(mv.loop.tolist())}
               if mv.loop.nunique() >= 2 else None)
    info.update(mediator=med, L=L, qpos=qpos, first_diff=d0, eligible=float(elig.mean()),
                rule="single position valid (>=80% eligible) at most loops among 1-3, >=2 loops; else multi; else INCONCLUSIVE")
    print("mediator", med, flush=True)
    # btrain states (src / cf / wrong) at positions qpos..L-1, loops 1-4 post, for readers / editors
    tr = build(ad.tok, tp, n, "btrain", range(240))
    pos = np.tile(np.arange(qpos, L), (len(tr), 1))
    store = {}
    for kind in ("ids", "ids_cf") + (("ids_wrong",) if n >= 3 else ()):
        lg, C = forward(ad, [it[kind] for it in tr], aid, cap_sites=POST, cap_pos=pos)
        store[kind] = {s: C[s].astype(np.float32) for s in POST}
        store[kind + "_logits"] = lg
    # calibration-set states at the same positions (for reader evaluation and exploration)
    store["calib"] = {s: Cs[s][:, qpos:L] for s in POST[:3]}
    store["calib_cf"] = {s: Cc[s][:, qpos:L] for s in POST[:3]}
    torch.save({"template": tp, "n": n, "qpos": qpos, "L": L, "train_meta": [{k: it[k] for k in ("world_id", "q", "answer",
               "target", "k") + (("wrong",) if n >= 3 else ())} for it in tr], "calib_meta": [{k: it[k] for k in
               ("world_id", "q", "answer", "target", "k")} for it in items], "store": store}, CACHE / "binding_states.pt")
    info.update(sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, env=environment_record(ad))
    (OUT / "calib_info.json").write_text(json.dumps(info, indent=1, default=str))
    print("done", round(info["sec"]), flush=True)


# ----------------------------------------------------------------------------- binding-region screen (amendment)
def screen2():
    """Binding-region diagnostic on the chosen config (plan Stage 18 amendment) + state extraction at its positions."""
    from looplens.models.ouro_adapter import OuroAdapter, environment_record
    t0 = time.time()
    ci = json.loads((OUT / "calib_info.json").read_text())
    tp, n = ci["choice"]["template"], ci["choice"]["n"]
    ad = OuroAdapter()
    aid = attr_token_ids(ad.tok, tp)
    items = build(ad.tok, tp, n, "bcalib", range(100))
    L = len(items[0]["ids"])
    allpos = np.tile(np.arange(L), (len(items), 1))
    ls, Cs = forward(ad, [it["ids"] for it in items], aid, cap_sites=POST[:3], cap_pos=allpos)
    lc, Cc = forward(ad, [it["ids_cf"] for it in items], aid, cap_sites=POST[:3], cap_pos=allpos)
    at = items[0]["attrs"]
    elig = (ls[:, :n].argmax(1) == np.array([at.index(it["answer"]) for it in items])) & \
           (lc[:, :n].argmax(1) == np.array([at.index(it["target"]) for it in items]))
    PK = {k: np.array([[pos_of(it, k)] for it in items]) for k in ("q_attr", "h_attr", "q_attr_next", "h_attr_next")}
    d0 = min(min(it["diff_pos"]) for it in items)
    span_nl = np.array([[p for p in range(d0, L) if p not in it["diff_pos"]] for it in items])
    rows = []

    def patch(name, scope, lexical, j, spec):
        def ivs(r):
            out = []
            for t, PM in spec:
                m = PM.shape[1]
                rl = np.repeat(np.arange(len(r)), m)
                pp = PM[r].ravel()
                out.append(replace_iv(POST[t - 1], rl, pp, Cc[POST[t - 1]][np.repeat(r, m), pp]))
            return out
        lg, _ = forward(ad, [it["ids"] for it in items], aid, ivs_fn=ivs)
        sc = score(items, lg, ls, n)
        rows.append({"name": name, "scope": scope, "lexical": lexical, "loop": j, "success": float(sc["success"].mean()),
                     "success_eligible": float(sc["success"][elig].mean()), "retain_source": float(sc["retain_source"].mean()),
                     "n": len(items), "n_eligible": int(elig.sum())})

    for j in LOOPS:
        for k in ("q_attr", "h_attr", "q_attr_next", "h_attr_next"):
            patch(k, "single", LEXICAL[k], j, [(j, PK[k])])
        patch("attr_pair", "multi", True, j, [(j, np.concatenate([PK["q_attr"], PK["h_attr"]], 1))])
        patch("attr_next_pair", "multi", False, j, [(j, np.concatenate([PK["q_attr_next"], PK["h_attr_next"]], 1))])
        patch("span_minus_attrs", "multi", False, j, [(j, span_nl)])
        patch("persistent_q_attr_next", "persistent", False, j, [(t, PK["q_attr_next"]) for t in range(j, 4)])
        patch("persistent_attr_pair", "persistent", True, j,
              [(t, np.concatenate([PK["q_attr"], PK["h_attr"]], 1)) for t in range(j, 4)])
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "patch_screen_binding_region.csv", index=False)
    print(P.to_string(), flush=True)
    nl = P[(~P.lexical) & (P.scope == "single") & (P.success_eligible >= 0.8)]
    cnt = nl.groupby("name").loop.nunique()
    mins = P[(~P.lexical) & (P.scope == "single")].groupby("name").success_eligible.min()
    cands = cnt[cnt >= 2]
    if len(cands):
        top = sorted(cands.index, key=lambda nm: (-cands[nm], -mins[nm]))[0]
        med = {"type": "single non-lexical (binding-site, post-hoc exploratory)", "kind": top,
               "loops": sorted(nl[nl.name == top].loop.tolist())}
    else:
        mv = P[(~P.lexical) & (P.scope == "multi") & (P.success_eligible >= 0.8)]
        g = mv.groupby("name").loop.nunique()
        med = ({"type": "multi non-lexical (NON-LOCAL)", "kind": g.idxmax(), "loops": sorted(mv[mv.name == g.idxmax()].loop.tolist())}
               if len(g) and g.max() >= 2 else None)
    print("binding-region mediator", med, flush=True)
    # states at the binding-region positions: btrain (src / cf / wrong) and calib, loops 1-4
    tr = build(ad.tok, tp, n, "btrain", range(240))
    kinds = ("q_attr", "h_attr", "q_attr_next", "h_attr_next", "qpos", "final")
    pos = np.array([[pos_of(it, k) for k in kinds] for it in tr])
    store = {}
    for kind in ("ids", "ids_cf") + (("ids_wrong",) if n >= 3 else ()):
        lg, C = forward(ad, [it[kind] for it in tr], aid, cap_sites=POST, cap_pos=pos)
        store[kind] = {s: C[s].astype(np.float32) for s in POST}
    cpos = np.array([[pos_of(it, k) for k in kinds] for it in items])
    ar = np.arange(len(items))[:, None]
    store["calib"] = {s: Cs[s][ar, cpos] for s in POST[:3]}
    store["calib_cf"] = {s: Cc[s][ar, cpos] for s in POST[:3]}
    torch.save({"template": tp, "n": n, "kinds": kinds, "train_meta": [{k: it[k] for k in ("world_id", "q", "answer",
               "target", "k") + (("wrong",) if n >= 3 else ())} for it in tr], "calib_meta": [{k: it[k] for k in
               ("world_id", "q", "answer", "target", "k")} for it in items], "store": store}, CACHE / "binding_states_region.pt")
    info = {"mediator": med, "sec": time.time() - t0, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
            "env": environment_record(ad)}
    (OUT / "screen2_info.json").write_text(json.dumps(info, indent=1, default=str))


# ----------------------------------------------------------------------------- CPU fit
def fit():
    from looplens.editors.rrr import fit_select
    from looplens.probes.ridge import RidgeOVR
    torch.set_num_threads(16)
    z = torch.load(CACHE / "binding_states.pt", weights_only=False)
    n, qpos, L = z["n"], z["qpos"], z["L"]
    meta = z["train_meta"]
    at = ATTRS[z["template"]][:n]
    wid = np.array([m["k"] for m in meta])
    ya = np.array([at.index(m["answer"]) for m in meta])
    yt = np.array([at.index(m["target"]) for m in meta])
    cy = np.array([at.index(m["answer"]) for m in z["calib_meta"]])
    cyt = np.array([at.index(m["target"]) for m in z["calib_meta"]])
    tr, va = wid < 192, wid >= 192
    S, Sc = z["store"]["ids"], z["store"]["ids_cf"]
    rd, eds, rows = {}, {}, []
    for pi, p in enumerate(range(qpos, L)):
        for t in (1, 2, 3, 4):
            s = POST[t - 1]
            X = np.concatenate([S[s][:, pi], Sc[s][:, pi]]).astype(np.float64)
            y = np.concatenate([ya, yt])
            m2 = np.concatenate([tr, tr]); v2 = np.concatenate([va, va])
            m = RidgeOVR(X[m2], y[m2], n).select(X[v2], y[v2])
            rd[(p, t)] = {"W": m.W.numpy(), "xm": m.xm.numpy(), "ym": m.ym.numpy()}
        for t in (1, 2, 3):
            s = POST[t - 1]
            Xs, Xt = S[s][:, pi].astype(np.float64), Sc[s][:, pi].astype(np.float64)
            e, vm = fit_select(Xs[tr], Xt[tr], Xs[va], Xt[va], [n - 1])
            e = e[n - 1]
            eds[(p, t)] = {"left": e.left, "right": e.right, "mx": e.mx, "my": e.my, "rank": n - 1, "lam_rel": e.lam_rel}
    # reader decoding on calibration src prompts: in-loop and cross-loop
    from looplens.v2.core import reader_predict
    for pi, p in enumerate(range(qpos, L)):
        for ti in (1, 2, 3):
            for tj in (1, 2, 3):
                pr = reader_predict(rd[(p, ti)], z["store"]["calib"][POST[tj - 1]][:, pi])
                prc = reader_predict(rd[(p, ti)], z["store"]["calib_cf"][POST[tj - 1]][:, pi])
                rows.append({"pos_offset": p - qpos, "is_final": p == L - 1, "reader_loop": ti, "state_loop": tj,
                             "acc_src": float((pr == cy).mean()), "acc_cf": float((prc == cyt).mean())})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "reader_decoding.csv", index=False)
    print(R[R.reader_loop == R.state_loop].pivot_table(index="pos_offset", columns="state_loop", values="acc_src").round(3))
    torch.save({"readers": rd, "editors": eds, "n": n, "qpos": qpos, "L": L, "template": z["template"]},
               CACHE / "binding_fit.pt")
    print("saved fit")


def fit_region():
    """Readers and editors at the binding-region position kinds (loops 1-3), from binding_states_region.pt."""
    from looplens.editors.rrr import fit_select
    from looplens.probes.ridge import RidgeOVR
    from looplens.v2.core import reader_predict
    torch.set_num_threads(16)
    z = torch.load(CACHE / "binding_states_region.pt", weights_only=False)
    n, kinds, meta = z["n"], z["kinds"], z["train_meta"]
    at = ATTRS[z["template"]][:n]
    wid = np.array([m["k"] for m in meta])
    ya = np.array([at.index(m["answer"]) for m in meta])
    yt = np.array([at.index(m["target"]) for m in meta])
    cy = np.array([at.index(m["answer"]) for m in z["calib_meta"]])
    cyt = np.array([at.index(m["target"]) for m in z["calib_meta"]])
    tr, va = wid < 192, wid >= 192
    S, Sc = z["store"]["ids"], z["store"]["ids_cf"]
    eds, rd, rows = {}, {}, []
    for ki, kd in enumerate(kinds):
        for t in (1, 2, 3):
            s = POST[t - 1]
            Xs, Xt = S[s][:, ki].astype(np.float64), Sc[s][:, ki].astype(np.float64)
            e, _ = fit_select(Xs[tr], Xt[tr], Xs[va], Xt[va], [n - 1])
            e = e[n - 1]
            eds[(kd, t)] = {"left": e.left, "right": e.right, "mx": e.mx, "my": e.my, "rank": n - 1, "lam_rel": e.lam_rel}
            X = np.concatenate([Xs, Xt]); y = np.concatenate([ya, yt])
            m = RidgeOVR(X[np.r_[tr, tr]], y[np.r_[tr, tr]], n).select(X[np.r_[va, va]], y[np.r_[va, va]])
            rd[(kd, t)] = {"W": m.W.numpy(), "xm": m.xm.numpy(), "ym": m.ym.numpy()}
        for ti in (1, 2, 3):
            for tj in (1, 2, 3):
                pr = reader_predict(rd[(kd, ti)], z["store"]["calib"][POST[tj - 1]][:, ki])
                prc = reader_predict(rd[(kd, ti)], z["store"]["calib_cf"][POST[tj - 1]][:, ki])
                rows.append({"kind": kd, "lexical": LEXICAL[kd], "reader_loop": ti, "state_loop": tj,
                             "acc_src": float((pr == cy).mean()), "acc_cf": float((prc == cyt).mean())})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "reader_decoding_region.csv", index=False)
    print(R.pivot_table(index=["kind", "reader_loop"], columns="state_loop", values="acc_src").round(3).to_string())
    torch.save({"editors": eds, "readers": rd, "n": n, "template": z["template"]}, CACHE / "binding_fit_region.pt")


# ----------------------------------------------------------------------------- transfer runs
def run(ns, nw, cfg_path="configs/pilot_v3_confirm.json"):
    from looplens.models.ouro_adapter import OuroAdapter, environment_record
    t0 = time.time()
    full = json.loads((ROOT / cfg_path).read_text())
    if ns != "bcalib":  # confirmation: only from the frozen config, verified
        from looplens.v3.freeze import verify
        assert "sha256_of_content" in full, "confirmation runs require the frozen config"
        verify(full)
    cfg = full["binding"]
    F = torch.load(CACHE / "binding_fit_region.pt", weights_only=False)
    tp, n, kind = cfg["template"], cfg["n"], cfg["position_kind"]
    pairs = [tuple(x) for x in cfg["pairs"]]
    ad = OuroAdapter()
    aid = attr_token_ids(ad.tok, tp)
    items = build(ad.tok, tp, n, ns, range(nw))
    pvec = np.array([pos_of(it, kind) for it in items])
    capp = pvec[:, None]
    loops = sorted({x for pr in pairs for x in pr})
    st = {}
    lg_s, C = forward(ad, [it["ids"] for it in items], aid, cap_sites=[POST[t - 1] for t in loops], cap_pos=capp)
    st["src"] = {t: C[POST[t - 1]][:, 0].astype(np.float64) for t in loops}
    lg_c, C = forward(ad, [it["ids_cf"] for it in items], aid, cap_sites=[POST[t - 1] for t in loops], cap_pos=capp)
    st["cf"] = {t: C[POST[t - 1]][:, 0].astype(np.float64) for t in loops}
    if n >= 3:
        _, C = forward(ad, [it["ids_wrong"] for it in items], aid, cap_sites=[POST[t - 1] for t in loops], cap_pos=capp)
        st["wrong"] = {t: C[POST[t - 1]][:, 0].astype(np.float64) for t in loops}
    at = items[0]["attrs"]
    elig = (lg_s[:, :n].argmax(1) == np.array([at.index(it["answer"]) for it in items])) & \
           (lg_c[:, :n].argmax(1) == np.array([at.index(it["target"]) for it in items]))
    blocks = []
    for (i, j) in pairs:
        Hi, Hj, Hip, Hjp = st["src"][i], st["src"][j], st["cf"][i], st["cf"][j]
        di, dj = Hip - Hi, Hjp - Hj
        u, nj, c = unit(dj), norms(dj), cos(di, dj)
        Ei, Ej = F["editors"][(kind, i)], F["editors"][(kind, j)]
        add = lambda cond, dl, k=0: blocks.append((cond, i, j, k, Hj + dl, dl, dj))  # noqa: E731
        add("N0_native", editor_delta(Ej, Hj))
        add("C2_direct", editor_delta(Ei, Hj))
        add("C3_pred_transplant", editor_delta(Ei, Hi))
        add("C4_src_oracle", di)
        add("C7_nm_src_oracle", nj[:, None] * unit(di))
        add("C5_target_patch", dj)
        rng = np.random.default_rng(seed_for(ns, tp, n, kind, i, j, "E"))
        for k in range(8):
            v, _ = orth_unit(iso_dirs(len(dj), dj.shape[1], rng), u)
            add("E_cos_random", matched(dj, c, v), k)
        rng = np.random.default_rng(seed_for(ns, tp, n, kind, i, j, "D"))
        for k in range(2):
            add("D_random_nm", nj[:, None] * unit(iso_dirs(len(dj), dj.shape[1], rng)), k)
        if n >= 3:
            dw = st["wrong"][i] - Hi
            add("F_wrong_attr_nm", nj[:, None] * unit(dw))
    recs = []
    for cond, i, j, k, V, dl, dj in blocks:
        def ivs(r, V=V, j=j):
            return [replace_iv(POST[j - 1], np.arange(len(r)), pvec[r], V[r].astype(np.float32))]
        lg, _ = forward(ad, [it["ids"] for it in items], aid, ivs_fn=ivs)
        sc = score(items, lg, lg_s, n)
        sw = score(items, lg, lg_s, n, "wrong")["success"] if n >= 3 else np.zeros(len(items), bool)
        recs.append(pd.DataFrame({"world": [it["world_id"] for it in items], "item": np.arange(len(items)), "cond": cond,
                                  "src": i, "tgt": j, "k": k, "success": sc["success"], "retain_source": sc["retain_source"],
                                  "wrong_hit": sw, "margin_change": sc["margin_change"], "eligible": elig,
                                  "rel_norm": norms(dl) / norms(dj), "cos_u": cos(dl, dj)}))
    df = pd.concat(recs, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / f"runs_{ns}.parquet")
    print(df.groupby(["cond", "src", "tgt"]).success.mean().unstack(["src", "tgt"]).round(3).to_string())
    info = {"ns": ns, "n_worlds": nw, "n_items": len(items), "eligible": float(elig.mean()), "n_runs": len(df),
            "config": cfg, "sec": time.time() - t0, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
            "env": environment_record(ad)}
    (OUT / f"run_info_{ns}.json").write_text(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "calib":
        calib()
    elif m == "screen2":
        screen2()
    elif m == "fit":
        fit()
        fit_region()
    else:
        run(sys.argv[2], int(sys.argv[3]), *sys.argv[4:5])
