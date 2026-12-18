"""Pilot v2 Stage 9: lexical controls (neutral suffix = task A, implicit lookup = task B).

  v2_stage9_lexical.py calib DOMAIN   (GPU) clean accuracy on calibration worlds, single-position oracle patch at
                                      candidate positions, pre-specified position choice, then edtrain extraction
  v2_stage9_lexical.py fit DOMAIN     (CPU) readers + ridge-RRR editors (rank N-1) per task/position/site
  v2_stage9_lexical.py test DOMAIN    (GPU) causal test on 300 test worlds: C0 C1 C2 C3 C4 C5 C8 at the X token and
                                      at the chosen neutral position; multi-position suffix patch diagnostic;
                                      clean states for cross-loop reader transfer
Position rule (fixed in PILOT_V2_PLAN.md before running): among neutral candidates (not the X token), the one with
the highest it2_post single-position oracle patch success on calibration worlds 0-39; it qualifies only if >= 0.5,
otherwise single-position results there are INCONCLUSIVE.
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
from looplens.models.loop_hooks import Intervention, parse_site  # noqa: E402
from looplens.v2.core import (EDIT_SITES, GROUPS, apply_editor, code_token_ids, editor_delta, fast_forward,  # noqa: E402
                              reader_predict, rownorm, run_arrays, score_codebook)
from looplens.v2.lexical import build_items, build_items_C, build_items_degraded  # noqa: E402
from looplens.data.codebook import CODES  # noqa: E402

OUT = ROOT / "results/pilot_v2/stage9"
CACHE = ROOT / "cache/pilot_v2/stage9"
SITES6 = ["it1_post", "it2_post", "it3_post", "it1_L12", "it2_L12", "it3_L12"]
TASKS = ("A", "B")


def posmap(it, name):
    if name == "X":
        return it["qpos"]
    if name == "last":
        return it["last"]
    return it["qpos"] + int(name[1:])


def candidates(task):
    return {"A": ["X", "n1", "n2", "n3", "last"], "B": ["X", "n1", "n2", "last"], "C": ["X", "n1", "last"]}[task]


def vocab_ids(tok, d, task):
    """Scoring vocabulary: codebook codes (tasks A, B) or the domain's class words (task C)."""
    if task == "C":
        return list(CLASSES[d]), code_token_ids(tok, list(CLASSES[d]))
    return CODES, code_token_ids(tok)


def calibC(d):
    """Task C (no-codebook implicit computation): clean accuracy on calibration 'worlds' (lead-in contexts 0-99),
    single-position oracle patches at X / n1 / last, position rule as for A/B, then edtrain extraction."""
    from looplens.models.ouro_adapter import OuroAdapter
    t0 = time.time()
    ad = OuroAdapter()
    voc, cid = vocab_ids(ad.tok, d, "C")
    res = json.loads((OUT / f"calib_{d}.json").read_text())
    items = build_items_C(ad.tok, d, "calib", range(100))
    n = len(items)
    cl, _ = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid)
    sc = score_codebook(items, np.arange(n), cl, cl, vocab=voc)
    df = pd.DataFrame({"op": [it["op"] for it in items], "ph": [it["ph"] for it in items], "ok": sc["retain_source"]})
    tc = {"n_items": n, "n_valid_pairs": int(sum(it["valid_pair"] for it in items)), "clean_acc": float(sc["retain_source"].mean()),
          "clean_acc_by_op_ph": {f"{a}|{b}": float(v) for (a, b), v in df.groupby(["op", "ph"]).ok.mean().items()},
          "eligible": float(sc["eligible"].mean()), "chance": 1 / len(voc),
          "note": "fallback task (no codebook): Task B as specified failed calibration; deviation logged"}
    print(d, "C", json.dumps(tc), flush=True)
    sub = [i for i, it in enumerate(items) if it["valid_pair"] and it["k"] < 40]
    cands = candidates("C")
    cp = np.array([[posmap(it, c) for c in cands] for it in items])
    _, caps = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=SITES6, capture_pos=cp)
    recs = []
    for ci, c in enumerate(cands):
        idx = np.repeat(sub, len(SITES6))
        sites = np.tile(SITES6, len(sub))
        V = np.stack([caps[s][items[i]["partner"], ci] for i, s in zip(idx, sites)])
        lg, _ = run_arrays(ad, items, idx, sites, values=V, pos=np.array([cp[i, ci] for i in idx]), code_ids=cid)
        s2 = score_codebook(items, idx, lg, cl, vocab=voc)
        for s in SITES6:
            m = sites == s
            recs.append(dict(domain=d, task="C", position=c, site=s, patch_success=float(s2["success"][m].mean()),
                             patch_success_eligible=float(s2["success"][m & s2["eligible"]].mean()), n=int(m.sum())))
    R = pd.DataFrame(recs)
    R.to_csv(OUT / f"calib_patch_C_{d}.csv", index=False)
    print(R.pivot_table(index="position", columns="site", values="patch_success").round(3).to_string(), flush=True)
    neutral = R[(R.site == "it2_post") & (R.position != "X")].sort_values("patch_success", ascending=False)
    tc.update(selected_position=neutral.position.iloc[0], selected_it2post_patch=float(neutral.patch_success.iloc[0]),
              qualifies=bool(neutral.patch_success.iloc[0] >= 0.5), capable=bool(tc["eligible"] >= 0.6))
    res["tasks"]["C"] = tc
    (OUT / f"calib_{d}.json").write_text(json.dumps(res, indent=1))
    if tc["capable"]:
        extract(ad, d, ["C"], res)
    print("done", time.time() - t0)


def labels(d, items, pos_name, which):
    """class index decoded at a position: at X the mentioned class (query), elsewhere the answer class."""
    cl = CLASSES[d]
    if pos_name == "X":
        return np.array([cl.index(it["query"] if which == "src" else it["target_query"]) for it in items])
    return np.array([cl.index(it["answer_class"] if which == "src" else it["target"]) for it in items])


def multipos_runs(ad, items, idx, site, src_states, cid, batch_size=256):
    """Replace ALL suffix positions (X+1 .. last) at `site` with the partner's states (diagnostic)."""
    out = np.zeros((len(idx), len(cid)), np.float32)
    cidt = torch.tensor(cid, device=ad.device)
    for b0 in range(0, len(idx), batch_size):
        bi = idx[b0:b0 + batch_size]
        batch = ad.collate([items[i]["ids"] for i in bi])
        rows, pos, vals = [], [], []
        for r, i in enumerate(bi):
            for p, v in src_states[i]:
                rows.append(r); pos.append(p); vals.append(v)
        iv = Intervention(parse_site(site), torch.tensor(rows), torch.tensor(pos), "replace",
                          value=torch.as_tensor(np.stack(vals), dtype=torch.float32))
        out[b0:b0 + len(bi)] = fast_forward(ad, batch, [iv])[:, cidt].cpu().numpy()
    return out


def task_items(tok, d, task, ns, ks, mode):
    """mode: 'edtrain' or 'test'. Task B uses the degraded table if calibration required it."""
    if task == "C":
        return build_items_C(tok, d, ns, ks, per_world=3 if mode == "edtrain" else 1)
    js = json.loads((OUT / f"calib_{d}.json").read_text())
    nway = js["tasks"].get("B", {}).get("n_way_used", len(CLASSES[d]))
    if task == "B" and nway < len(CLASSES[d]):
        return build_items_degraded(tok, d, ns, ks, nway, per_world=3 if mode == "edtrain" else 1)
    if task == "B":
        return build_items(tok, d, task, ns, ks, combos_per_item=3 if mode == "edtrain" else 1)
    return build_items(tok, d, task, ns, ks)


def calibB(d):
    """Task B degradation (pre-specified: 7-way clean acc < 0.6 -> 4-way, then 2-way; forward ops +1/+2 only so that
    the mentioned class never belongs to the reduced table). Then oracle-patch position check and edtrain extraction."""
    from looplens.models.ouro_adapter import OuroAdapter
    t0 = time.time()
    ad = OuroAdapter()
    cid = code_token_ids(ad.tok)
    res = json.loads((OUT / f"calib_{d}.json").read_text())
    tb = res["tasks"]["B"]
    tb["original_7way_failed"] = tb["clean_acc"] < 0.6
    tb["degradation_trials"] = {}
    chosen = None
    for nway in (4, 2):
        items = build_items_degraded(ad.tok, d, "calib", range(100), nway)
        n = len(items)
        cl, _ = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid)
        sc = score_codebook(items, np.arange(n), cl, cl)
        src = np.array([it["role"] == "src" for it in items])
        tb["degradation_trials"][nway] = {"clean_acc_src": float(sc["retain_source"][src].mean()),
                                          "clean_acc_cf": float(sc["retain_source"][~src].mean()),
                                          "eligible": float(sc["eligible"][src].mean()), "chance": 1.0 / nway}
        print(d, "B", nway, tb["degradation_trials"][nway], flush=True)
        if chosen is None and tb["degradation_trials"][nway]["eligible"] >= 0.6:
            chosen = (nway, items, cl)
    if chosen is None:
        tb["n_way_used"] = None
        tb["decision"] = "INCONCLUSIVE: clean accuracy < 0.6 even at 2-way"
        (OUT / f"calib_{d}.json").write_text(json.dumps(res, indent=1))
        return
    nway, items, cl = chosen
    tb["n_way_used"] = nway
    n = len(items)
    sub = [i for i, it in enumerate(items) if it["valid_pair"] and it["k"] < 40]
    cands = candidates("B")
    cp = np.array([[posmap(it, c) for c in cands] for it in items])
    _, caps = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=SITES6, capture_pos=cp)
    recs = []
    for ci, c in enumerate(cands):
        idx = np.repeat(sub, len(SITES6))
        sites = np.tile(SITES6, len(sub))
        V = np.stack([caps[s][items[i]["partner"], ci] for i, s in zip(idx, sites)])
        lg, _ = run_arrays(ad, items, idx, sites, values=V, pos=np.array([cp[i, ci] for i in idx]), code_ids=cid)
        s2 = score_codebook(items, idx, lg, cl)
        for s in SITES6:
            m = sites == s
            recs.append(dict(domain=d, task="B", n_way=nway, position=c, site=s, patch_success=float(s2["success"][m].mean()),
                             patch_success_eligible=float(s2["success"][m & s2["eligible"]].mean()), n=int(m.sum())))
    R = pd.DataFrame(recs)
    R.to_csv(OUT / f"calib_patch_B{nway}_{d}.csv", index=False)
    print(R.pivot_table(index="position", columns="site", values="patch_success").round(3).to_string(), flush=True)
    neutral = R[(R.site == "it2_post") & (R.position != "X")].sort_values("patch_success", ascending=False)
    tb.update(selected_position=neutral.position.iloc[0], selected_it2post_patch=float(neutral.patch_success.iloc[0]),
              qualifies=bool(neutral.patch_success.iloc[0] >= 0.5))
    (OUT / f"calib_{d}.json").write_text(json.dumps(res, indent=1))
    extract(ad, d, ["B"], res)
    print("done", time.time() - t0)


def extract(ad, d, tasks, res):
    cid = code_token_ids(ad.tok)
    CACHE.mkdir(parents=True, exist_ok=True)
    E = ad.core.embed_tokens.weight
    for task in tasks:
        sel = res["tasks"][task]["selected_position"]
        pnames = ["X", sel, "last"] if sel != "last" else ["X", "last"]
        items = task_items(ad.tok, d, task, "edtrain", range(240), "edtrain")
        n = len(items)
        cp = np.array([[posmap(it, p) for p in pnames] for it in items])
        _, caps = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=EDIT_SITES, capture_pos=cp)
        emb = np.stack([E[torch.tensor([it["ids"][p] for p in cp[k]], device=E.device)].float().cpu().numpy()
                        for k, it in enumerate(items)])
        np.savez(CACHE / f"edtrain_{task}_{d}.npz", emb=emb, **caps)
        meta = [{k: it[k] for k in ("world_id", "k", "query", "answer_class", "target", "op", "ph", "combo", "code",
                                    "target_code", "partner", "valid_pair", "qpos", "last")} for it in items]
        (CACHE / f"edtrain_{task}_{d}.json").write_text(json.dumps({"positions": pnames, "items": meta}))
        print("extracted", task, n, flush=True)


def calib(d):
    from looplens.models.ouro_adapter import OuroAdapter
    t0 = time.time()
    ad = OuroAdapter()
    cid = code_token_ids(ad.tok)
    res = {"domain": d, "tasks": {}}
    recs = []
    for task in TASKS:
        items = build_items(ad.tok, d, task, "calib", range(100))
        n = len(items)
        cl, _ = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid)
        sc = score_codebook(items, np.arange(n), cl, cl)
        df = pd.DataFrame({"op": [it["op"] for it in items], "ph": [it["ph"] for it in items], "ok": sc["retain_source"]})
        acc = df.groupby(["op", "ph"]).ok.mean()
        tinfo = {"n_items": n, "n_valid_pairs": int(sum(it["valid_pair"] for it in items)),
                 "clean_acc": float(sc["retain_source"].mean()), "clean_acc_by_op_ph": {f"{a}|{b}": float(v) for (a, b), v in acc.items()},
                 "eligible": float(sc["eligible"].mean())}
        # single-position oracle patches on worlds 0-39
        sub = [i for i, it in enumerate(items) if it["valid_pair"] and it["k"] < 40]
        cands = candidates(task)
        caps_pos = np.array([[posmap(it, c) for c in cands] for it in items])
        _, caps = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=SITES6, capture_pos=caps_pos)
        for ci, c in enumerate(cands):
            idx = np.repeat(sub, len(SITES6))
            sites = np.tile(SITES6, len(sub))
            V = np.stack([caps[s][items[i]["partner"], ci] for i, s in zip(idx, sites)])
            pos = np.array([caps_pos[i, ci] for i in idx])
            lg, _ = run_arrays(ad, items, idx, sites, values=V, pos=pos, code_ids=cid)
            s2 = score_codebook(items, idx, lg, cl)
            for s in SITES6:
                m = sites == s
                recs.append(dict(domain=d, task=task, position=c, site=s, patch_success=float(s2["success"][m].mean()),
                                 n=int(m.sum())))
        # multi-position suffix patch diagnostic (all positions after X), post sites
        for s in ("it1_post", "it2_post", "it3_post"):
            mp = {}
            _, capm = None, None
            # capture partner states at every suffix position (variable length -> per item loop over offsets)
            maxoff = max(it["last"] - it["qpos"] for it in items)
            cp = np.array([[min(it["qpos"] + o, it["last"]) for o in range(1, maxoff + 1)] for it in items])
            _, cs = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=[s], capture_pos=cp)
            for i in sub:
                j = items[i]["partner"]
                L = items[i]["last"] - items[i]["qpos"]
                mp[i] = [(items[i]["qpos"] + o, cs[s][j, o - 1]) for o in range(1, L + 1)]
            lg = multipos_runs(ad, items, np.array(sub), s, mp, cid)
            s2 = score_codebook(items, np.array(sub), lg, cl)
            recs.append(dict(domain=d, task=task, position="suffix_all", site=s, patch_success=float(s2["success"].mean()),
                             n=len(sub)))
        R = pd.DataFrame([r for r in recs if r["task"] == task])
        neutral = R[(R.site == "it2_post") & ~R.position.isin(["X", "suffix_all"])].sort_values("patch_success", ascending=False)
        best = neutral.iloc[0]
        tinfo.update(selected_position=best.position, selected_it2post_patch=float(best.patch_success),
                     qualifies=bool(best.patch_success >= 0.5))
        res["tasks"][task] = tinfo
        print(d, task, json.dumps(tinfo), f"{time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs).to_csv(OUT / f"calib_patch_{d}.csv", index=False)
    (OUT / f"calib_{d}.json").write_text(json.dumps(res, indent=1))
    print(pd.DataFrame(recs).pivot_table(index=["task", "position"], columns="site", values="patch_success").round(3).to_string())
    # ---- edtrain extraction at X, selected neutral position, last (8 edit sites + input embedding)
    CACHE.mkdir(parents=True, exist_ok=True)
    E = ad.core.embed_tokens.weight
    for task in TASKS:
        sel = res["tasks"][task]["selected_position"]
        pnames = ["X", sel, "last"] if sel != "last" else ["X", "last"]
        items = build_items(ad.tok, d, task, "edtrain", range(240), combos_per_item=None if task == "A" else 3)
        n = len(items)
        cp = np.array([[posmap(it, p) for p in pnames] for it in items])
        _, caps = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=EDIT_SITES, capture_pos=cp)
        emb = np.stack([E[torch.tensor([it["ids"][p] for p in cp[k]], device=E.device)].float().cpu().numpy()
                        for k, it in enumerate(items)])
        np.savez(CACHE / f"edtrain_{task}_{d}.npz", emb=emb, **caps)
        meta = [{k: it[k] for k in ("world_id", "k", "query", "answer_class", "target", "op", "ph", "combo", "code",
                                    "target_code", "partner", "valid_pair", "qpos", "last")} for it in items]
        (CACHE / f"edtrain_{task}_{d}.json").write_text(json.dumps({"positions": pnames, "items": meta}))
        print("extracted", task, n, f"{time.time() - t0:.0f}s", flush=True)
    res["sec"] = time.time() - t0
    res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    (OUT / f"calib_{d}.json").write_text(json.dumps(res, indent=1))


def fit(d, tasks=TASKS):
    from looplens.editors.rrr import fit_select
    from looplens.probes.ridge import RidgeOVR
    torch.set_num_threads(16)
    C = len(CLASSES[d])
    for task in tasks:
        z = np.load(CACHE / f"edtrain_{task}_{d}.npz")
        js = json.loads((CACHE / f"edtrain_{task}_{d}.json").read_text())
        items, pnames = js["items"], js["positions"]
        for it in items:
            it["target_query"] = items[it["partner"]]["query"]
        wid = np.array([it["k"] for it in items])
        valid = np.array([it["valid_pair"] for it in items])
        part = np.array([it["partner"] for it in items])
        fi, va = np.where(wid < 192)[0], np.where(wid >= 192)[0]
        fiv, vav = fi[valid[fi]], va[valid[va]]
        out = {"positions": pnames, "readers": {}, "editors": {}, "report": {}}
        for pi, p in enumerate(pnames):
            y = labels(d, items, p, "src")
            for s in ["emb"] + EDIT_SITES:
                X = z[s][:, pi].astype(np.float64)
                m = RidgeOVR(X[fi], y[fi], C).select(X[va], y[va])
                out["readers"][(p, s)] = {"W": m.W.numpy(), "xm": m.xm.numpy(), "ym": m.ym.numpy(), "val_acc": m.val_acc}
                if s == "emb":
                    continue
                eds, vmse = fit_select(X[fiv], X[part[fiv]], X[vav], X[part[vav]], [C - 1])
                e = eds[C - 1]
                out["editors"][(p, s)] = {"left": e.left, "right": e.right, "mx": e.mx, "my": e.my, "lam_rel": e.lam_rel}
                out["report"][f"{p}|{s}"] = {"reader_val_acc": m.val_acc, "editor_val_mse": vmse[C - 1],
                                             "delta_norm": float(rownorm(X[part[fiv]] - X[fiv]).mean())}
            print(d, task, p, {s: round(out["readers"][(p, s)]["val_acc"], 3) for s in ["emb"] + EDIT_SITES}, flush=True)
        torch.save(out, CACHE / f"fit_{task}_{d}.pt")
        (OUT / f"fit_report_{task}_{d}.json").write_text(json.dumps(out["report"], indent=1))


def test(d, tasks=TASKS):
    from looplens.models.ouro_adapter import OuroAdapter, environment_record
    t0 = time.time()
    ad = OuroAdapter()
    cid = code_token_ids(ad.tok)
    C = len(CLASSES[d])
    cl_ = CLASSES[d]
    info = {"domain": d}
    for task in tasks:
        voc, cid = vocab_ids(ad.tok, d, task)
        f = torch.load(CACHE / f"fit_{task}_{d}.pt", weights_only=False)
        pnames = f["positions"]
        items = task_items(ad.tok, d, task, "test", range(300), "test")
        for it in items:
            it["target_query"] = items[it["partner"]]["query"] if it["partner"] is not None else None
        n = len(items)
        cp = np.array([[posmap(it, p) for p in pnames] for it in items])
        cl, caps = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=EDIT_SITES, capture_pos=cp)
        E = ad.core.embed_tokens.weight
        emb = np.stack([E[torch.tensor([it["ids"][p] for p in cp[k]], device=E.device)].float().cpu().numpy()
                        for k, it in enumerate(items)])
        np.savez(CACHE / f"test_{task}_{d}.npz", logits=cl, emb=emb, **caps)
        valid = np.array([i for i, it in enumerate(items) if it["valid_pair"]])
        part = np.array([items[i]["partner"] for i in valid])
        clean = score_codebook(items, np.arange(n), cl, cl, vocab=voc)
        info[task] = {"n_items": n, "n_valid": int(len(valid)), "clean_acc": float(clean["retain_source"].mean()),
                      "eligible": float(clean["eligible"].mean())}
        # ---- reader transfer on clean states (A raw), incl. input-embedding baseline
        rrows = []
        for pi, p in enumerate(pnames):
            y = labels(d, [items[i] for i in valid], p, "src")
            pe = reader_predict(f["readers"][(p, "emb")], emb[valid, pi])
            rrows.append(dict(task=task, position=p, group="emb", src_loop=0, tgt_loop=0, acc=float((pe == y).mean())))
            for group, sites in GROUPS.items():
                for i in (1, 2, 3, 4):
                    for j in (1, 2, 3, 4):
                        pr = reader_predict(f["readers"][(p, sites[i - 1])], caps[sites[j - 1]][valid, pi])
                        rrows.append(dict(task=task, position=p, group=group, src_loop=i, tgt_loop=j, acc=float((pr == y).mean())))
        pd.DataFrame(rrows).assign(domain=d).to_csv(OUT / f"reader_transfer_{task}_{d}.csv", index=False)
        # ---- causal conditions at X and at the chosen neutral position
        rng = np.random.default_rng(7)
        blocks = []
        for pi, p in enumerate(pnames):
            if p == "last" and len(pnames) == 3:
                continue
            for group, sites in GROUPS.items():
                for j in (1, 2, 3):
                    sj = sites[j - 1]
                    Hj, Hjp = caps[sj][valid, pi].astype(np.float64), caps[sj][part, pi].astype(np.float64)
                    Ej = f["editors"][(p, sj)]
                    u = rng.normal(size=Hj.shape); u /= rownorm(u)[:, None]
                    blocks += [(p, pi, group, "C0_identity", j, j, Hj), (p, pi, group, "C1_native", j, j, apply_editor(Ej, Hj)),
                               (p, pi, group, "C5_target_patch", j, j, Hjp),
                               (p, pi, group, "C8_random_nm", j, j, Hj + u * rownorm(Hjp - Hj)[:, None])]
                    for i in (1, 2, 3):
                        if i == j:
                            continue
                        si_ = sites[i - 1]
                        Ei = f["editors"][(p, si_)]
                        Hi, Hip = caps[si_][valid, pi].astype(np.float64), caps[si_][part, pi].astype(np.float64)
                        blocks += [(p, pi, group, "C2_direct", i, j, apply_editor(Ei, Hj)),
                                   (p, pi, group, "C3_pred_transplant", i, j, Hj + editor_delta(Ei, Hi)),
                                   (p, pi, group, "C4_oracle_src_delta", i, j, Hj + (Hip - Hi))]
        idx = np.concatenate([valid] * len(blocks))
        V = np.concatenate([b[6] for b in blocks]).astype(np.float32)
        sites_ = np.concatenate([[GROUPS[b[2]][b[5] - 1]] * len(valid) for b in blocks])
        pos = np.concatenate([cp[valid, b[1]] for b in blocks])
        lg, _ = run_arrays(ad, items, idx, sites_, values=V, pos=pos, code_ids=cid)
        sc = score_codebook(items, idx, lg, cl, vocab=voc)
        ytgt = {p: labels(d, [items[i] for i in valid], p, "tgt") for p in pnames}
        ldt = np.concatenate([reader_predict(f["readers"][(b[0], GROUPS[b[2]][b[5] - 1])], b[6]) == ytgt[b[0]] for b in blocks])
        df = pd.DataFrame({"world": [items[i]["world_id"] for i in idx], "query": [items[i]["query"] for i in idx],
                           "op": [items[i]["op"] for i in idx], "position": np.concatenate([[b[0]] * len(valid) for b in blocks]),
                           "group": np.concatenate([[b[2]] * len(valid) for b in blocks]),
                           "cond": np.concatenate([[b[3]] * len(valid) for b in blocks]),
                           "src_loop": np.concatenate([[b[4]] * len(valid) for b in blocks]),
                           "tgt_loop": np.concatenate([[b[5]] * len(valid) for b in blocks]),
                           "local_decode_target": ldt, **{k: v for k, v in sc.items() if k != "pred_code"}})
        # multi-position suffix patch diagnostic at loops 1-3 post (worlds 0-99)
        sub = np.array([i for i in valid if items[i]["k"] < 100])
        maxoff = max(it["last"] - it["qpos"] for it in items)
        cpm = np.array([[min(it["qpos"] + o, it["last"]) for o in range(1, maxoff + 1)] for it in items])
        for s in ("it1_post", "it2_post", "it3_post"):
            _, cs = run_arrays(ad, items, np.arange(n), [""] * n, code_ids=cid, capture_sites=[s], capture_pos=cpm)
            mp = {i: [(items[i]["qpos"] + o, cs[s][items[i]["partner"], o - 1])
                      for o in range(1, items[i]["last"] - items[i]["qpos"] + 1)] for i in sub}
            lgm = multipos_runs(ad, items, sub, s, mp, cid)
            s2 = score_codebook(items, sub, lgm, cl, vocab=voc)
            df = pd.concat([df, pd.DataFrame({"world": [items[i]["world_id"] for i in sub], "query": [items[i]["query"] for i in sub],
                                              "op": [items[i]["op"] for i in sub], "position": "suffix_all", "group": "post",
                                              "cond": "C5_suffix_multipos_patch", "src_loop": int(s[2]), "tgt_loop": int(s[2]),
                                              **{k: v for k, v in s2.items() if k != "pred_code"}})], ignore_index=True)
        df["task"] = task
        df["domain"] = d
        df.to_parquet(OUT / f"runs_test_{task}_{d}.parquet")
        print(task, df.groupby(["position", "group", "cond", "src_loop", "tgt_loop"]).success.mean().round(3).to_string(), flush=True)
    info.update(sec=time.time() - t0, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9, env=environment_record(ad))
    (OUT / f"test_info_{d}.json").write_text(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    fn = {"calib": calib, "calibB": calibB, "calibC": calibC, "fit": fit, "test": test}[sys.argv[1]]
    if sys.argv[1] in ("fit", "test") and len(sys.argv) > 3:
        fn(sys.argv[2], tuple(sys.argv[3].split(",")))
    else:
        fn(sys.argv[2])
