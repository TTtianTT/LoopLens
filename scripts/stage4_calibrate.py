"""Stage 4a (GPU): codebook calibration on 100 calibration worlds per domain.

Selection rule (pre-specified in PLAN.md): template with the highest mean clean accuracy over
weekday+month calibration worlds; ties (within 0.5 pp) -> fewer tokens after the query word.
Diagnostic only (NOT used for selection): single-position full-state patch success at each edit
site, and a query-suffix multi-position patch sanity check (must reproduce the counterfactual).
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
from looplens.data.codebook import CODES, TEMPLATES, make_world, query_items  # noqa: E402
from looplens.interventions.runner import code_token_ids, run_items  # noqa: E402
from looplens.models.ouro_adapter import OuroAdapter, environment_record  # noqa: E402

OUT = ROOT / "results/pilot_v1/stage4"
OUT.mkdir(parents=True, exist_ok=True)
EDIT_SITES = ["it1_post", "it2_post", "it3_post", "it4_post", "it1_L12", "it2_L12", "it3_L12", "it4_L12"]
DOMAINS = ["weekday", "month", "integer", "symbol"]
N_WORLDS = 100


def table_pred(code_logits, item):
    """argmax restricted to the world's table codes; returns predicted code."""
    table = sorted(set(item["all_codes"]))
    sub = [CODES.index(c) for c in table]
    return table[int(np.argmax(code_logits[sub]))], CODES[int(np.argmax(code_logits))]


def main():
    t0 = time.time()
    ad = OuroAdapter()
    cid = code_token_ids(ad.tok, CODES)
    recs, diag = [], []
    for d in DOMAINS:
        worlds = [make_world(d, "calib", k) for k in range(N_WORLDS)]
        for T in TEMPLATES:
            items = []
            for w in worlds:
                its = query_items(w, T, ad.tok)
                for it in its:
                    it["all_codes"] = list(w["mapping"].values())
                items += its
            # clean pass with capture at edit sites (query position)
            runs = [{"item": i, "site": None} for i in range(len(items))]
            cl, caps, _ = run_items(ad, items, runs, cid, capture_sites=EDIT_SITES)
            correct = []
            for i, it in enumerate(items):
                p, top = table_pred(cl[i], it)
                correct.append(p == it["code"])
                recs.append(dict(domain=d, template=T, world=it["world_id"], query=it["query"], correct=p == it["code"],
                                 vocab_top1_is_code=top == it["code"], n_after_query=it["last"] - it["qpos"]))
            # counterfactual partner: same world, query = successor
            key = {(it["world_id"], it["query"]): i for i, it in enumerate(items)}
            pairs = []
            for i, it in enumerate(items):
                j = key[(it["world_id"], it["target"])]
                ok = (it["qpos"] == items[j]["qpos"] and it["ids"][:it["qpos"]] == items[j]["ids"][:it["qpos"]]
                      and len(it["ids"]) == len(items[j]["ids"]))
                if ok:
                    pairs.append((i, j))
            sub = pairs[: 7 * 40]  # diagnostic on a subset of calibration worlds
            pruns = [{"item": i, "site": s, "value": caps[s][j, 0]} for (i, j) in sub for s in EDIT_SITES]

            pl, _, _ = run_items(ad, items, pruns, cid)
            for k, r in enumerate(pruns):
                it = items[r["item"]]
                p, _ = table_pred(pl[k], it)
                diag.append(dict(domain=d, template=T, site=r["site"], world=it["world_id"], query=it["query"],
                                 patch_success=p == it["target_code"], retains_source=p == it["code"],
                                 clean_src_ok=bool(correct[r["item"]]),
                                 clean_cf_ok=bool(correct[[j for (i, j) in sub if i == r["item"]][0]])))
            print(d, T, "clean acc", float(np.mean(correct)), "pairs", len(pairs), f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(recs)
    dg = pd.DataFrame(diag)
    df.to_csv(OUT / "calibration_clean.csv", index=False)
    dg.to_csv(OUT / "calibration_patch_diagnostic.csv", index=False)
    summ = df.groupby(["domain", "template"]).agg(acc=("correct", "mean"), vocab_top1=("vocab_top1_is_code", "mean"),
                                                  n_after=("n_after_query", "mean")).reset_index()
    main2 = summ[summ.domain.isin(["weekday", "month"])].groupby("template").agg(acc=("acc", "mean"), n_after=("n_after", "mean"))
    best = main2.acc.max()
    cands = main2[main2.acc >= best - 0.005].sort_values("n_after")
    chosen = cands.index[0]
    ps = dg.groupby(["domain", "template", "site"]).patch_success.mean().unstack("site")
    decision = {"rule": "max mean clean acc over weekday+month; ties (0.5pp) -> fewer tokens after query",
                "per_domain_template": summ.to_dict(orient="records"),
                "pooled_weekday_month": main2.reset_index().to_dict(orient="records"),
                "chosen_template": chosen, "chosen_text": TEMPLATES[chosen],
                "degradation": "none needed" if summ[(summ.template == chosen) & summ.domain.isin(["weekday", "month"])].acc.min() >= 0.6
                else "NEEDED (acc<0.6)",
                "patch_diagnostic_not_used_for_selection": ps.reset_index().to_dict(orient="records"),
                "env": environment_record(ad), "sec": time.time() - t0}
    (OUT / "calibration_decision.json").write_text(json.dumps(decision, indent=1, default=str))
    print(summ)
    print(ps.round(3))
    print("CHOSEN", chosen)


if __name__ == "__main__":
    main()
