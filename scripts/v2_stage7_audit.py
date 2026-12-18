"""Pilot v2 Stage 7 (CPU): audit of v1's "Case B: 13/72" claim and matched probe/editor comparison.

Part 1 reproduces v1's computation exactly (probe gap from Stage-2 sentence probes, editor gap from the
Stage-4 codebook causal test) and lists all 72 comparisons.
Part 2 rebuilds the comparison on IDENTICAL examples: codebook T2 prompts, query token, same site, same
test worlds/items. Readers trained on clean edtrain states (worlds 0-191, alpha on 192-239) at loop i are
evaluated on clean test states at loop j with preprocessing
  A raw | B source-only standardisation | C target-loop centring | D target standardisation
(C, D use unlabeled target statistics from edtrain fit worlds). Editors: v1 native / direct runs on the same
items; unlabeled-calibrated editors C2ctr / C2std from v2 Stage 8. Outputs:
  results/pilot_v2/stage7/v1_caseB_reproduction.csv, results/pilot_v2/matched_probe_editor.csv,
  results/pilot_v2/v1_claim_audit.md (written by the analysis/report step).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.evaluation.stats import cluster_boot, paired_diff  # noqa: E402
from looplens.v2.core import GROUPS, reader_predict  # noqa: E402

V1 = ROOT / "results/pilot_v1"
OUT = ROOT / "results/pilot_v2"
S7 = OUT / "stage7"
DOMS = ["weekday", "month", "symbol", "integer"]


def loop_of(s):
    return int(s[2])


def part1():
    p = pd.read_csv(V1 / "stage2/probe_summary.csv")
    p = p[(p.kind == "explicit") & (p.position == "P1") & (p.preproc == "raw")]
    nat = p[p.src == p.tgt][["domain", "tgt", "acc"]].rename(columns={"acc": "probe_native_tgt"})
    tr = p[p.src != p.tgt][["domain", "src", "tgt", "acc", "gap"]].rename(columns={"acc": "probe_transfer", "gap": "probe_gap"})
    tr = tr.merge(nat, on=["domain", "tgt"])
    c = pd.read_csv(V1 / "stage4/causal_native_vs_direct_paired.csv")
    m = c.merge(tr.rename(columns={"src": "src_site", "tgt": "site"}), on=["domain", "src_site", "site"])
    m = m[~m.site.str.startswith("it4")].copy()
    m["group"] = np.where(m.site.str.endswith("post"), "post", "L12")
    m["src_loop"] = m.src_site.map(loop_of)
    m["tgt_loop"] = m.site.map(loop_of)
    m["editor_gap"] = m.native_minus_direct
    m["caseB_v1"] = (m.probe_gap <= 0.05) & (m.editor_gap >= 0.20)
    m["probe_source"] = "Stage-1 sentences, P1 (class word), Stage-1 test scenes, seeds 42-44 mean"
    m["editor_source"] = "Stage-4 codebook T2, query token, test worlds 0-299"
    cols = ["domain", "group", "src_loop", "tgt_loop", "probe_native_tgt", "probe_transfer", "probe_gap", "native",
            "direct", "editor_gap", "lo", "hi", "caseB_v1", "probe_source", "editor_source"]
    m = m[cols].sort_values(["domain", "group", "tgt_loop", "src_loop"]).reset_index(drop=True)
    S7.mkdir(parents=True, exist_ok=True)
    m.to_csv(S7 / "v1_caseB_reproduction.csv", index=False)
    return m


def reader_acc(rd, X, y):
    return reader_predict(rd, X) == y


def matched(world_set="v1_test"):
    rows = []
    ns = "test" if world_set == "v1_test" else "confirm2"
    for d in DOMS:
        cpath = ROOT / f"cache/pilot_v2/clean_{ns}_{d}.npz"
        if not cpath.exists():
            print("missing", cpath.name)
            continue
        z = np.load(cpath)
        meta = json.loads((ROOT / f"cache/pilot_v2/clean_{ns}_{d}_items.json").read_text())["items"]
        fit = torch.load(ROOT / f"cache/stage4/fit_{d}.pt", weights_only=False)
        prep = torch.load(ROOT / f"cache/pilot_v2/prep_{d}.pt", weights_only=False)
        cls = CLASSES[d]
        valid = np.array([i for i, m in enumerate(meta) if m["valid_pair"]])
        part = np.array([meta[i]["partner"] for i in valid])
        yq = np.array([cls.index(meta[i]["query"]) for i in valid])
        yt = np.array([cls.index(meta[i]["target"]) for i in valid])
        worlds = np.array([meta[i]["world_id"] for i in valid])
        keys = [(meta[i]["world_id"], meta[i]["query"]) for i in valid]
        # editor outcomes on the same items
        if world_set == "v1_test":
            ed = pd.read_parquet(V1 / f"stage4/runs_{d}.parquet")
            ed = ed[ed.site.notna()]
            ed["src_loop"] = np.where(ed.condition.str.startswith("direct_"), ed.src_site.fillna("it0").str[2].astype(int), 0)
            ed["tgt_loop"] = ed.site.str[2].astype(int)
            ed["grp"] = np.where(ed.site.str.endswith("post"), "post", "L12")
            ed["cond"] = ed.condition.map(lambda c: "C1_native" if c == "native" else ("C2_direct" if c.startswith("direct_")
                                                                                      else ("C5_target_patch" if c == "full_patch" else c)))
            ed = ed.rename(columns={"grp": "group_"})
        else:
            ed = None
        s8 = []
        for g in ("post", "L12"):
            f = OUT / f"stage8/runs_run_{ns}_{d}_{g}.parquet"
            if f.exists():
                s8.append(pd.read_parquet(f))
        s8 = pd.concat(s8) if s8 else None
        for group, sites in GROUPS.items():
            for j in (1, 2, 3):
                sj = sites[j - 1]
                Hj = z[sj][valid].astype(np.float64)
                Hjp = z[sj][part].astype(np.float64)
                st_j = prep["stats"][sj]
                rdA_j = fit["readers"][(sj, "qpos")]
                rdB_j = prep["readers_std"][sj]
                natA = reader_acc(rdA_j, Hj, yq)
                natB = reader_acc(rdB_j, (Hj - st_j["mu"]) / st_j["sd"], yq)
                cf_dec = reader_acc(rdA_j, Hjp, yt)
                for i in (1, 2, 3, 4):
                    if i == j:
                        continue
                    if world_set != "v1_test" and i == 4:
                        continue
                    si_ = sites[i - 1]
                    st_i = prep["stats"][si_]
                    rdA_i, rdB_i = fit["readers"][(si_, "qpos")], prep["readers_std"][si_]
                    trA = reader_acc(rdA_i, Hj, yq)
                    trB = reader_acc(rdB_i, (Hj - st_i["mu"]) / st_i["sd"], yq)
                    trC = reader_acc(rdA_i, Hj - st_j["mu"] + st_i["mu"], yq)
                    trD = reader_acc(rdB_i, (Hj - st_j["mu"]) / st_j["sd"], yq)
                    r = dict(world_set=world_set, domain=d, group=group, src_loop=i, tgt_loop=j, n_items=len(valid),
                             n_worlds=len(set(worlds)), reader_native_A=natA.mean(), reader_native_B=natB.mean(),
                             reader_transfer_A=trA.mean(), reader_transfer_B=trB.mean(), reader_transfer_C=trC.mean(),
                             reader_transfer_D=trD.mean(), reader_cf_target_decoded=cf_dec.mean())
                    for lab, nat, tr in (("A", natA, trA), ("B", natB, trB), ("C", natA, trC), ("D", natB, trD)):
                        e, lo, hi = paired_diff(nat.astype(float), tr.astype(float), worlds)
                        r[f"probe_gap_{lab}"], r[f"probe_gap_{lab}_lo"], r[f"probe_gap_{lab}_hi"] = e, lo, hi
                    # editor outcomes, same items (key = world, query)
                    if ed is None and (s8 is None or not (s8.group == group).any()):
                        rows.append(r)  # no editor runs for this domain/world set (integer confirm2): probe only
                        continue
                    if ed is not None:
                        e1 = ed[(ed.group_ == group) & (ed.tgt_loop == j)]
                        nat_r = e1[e1.cond == "C1_native"].set_index(["world", "query"]).reindex(keys)
                        dir_r = e1[(e1.cond == "C2_direct") & (e1.src_loop == i)].set_index(["world", "query"]).reindex(keys)
                        fp_r = e1[e1.cond == "C5_target_patch"].set_index(["world", "query"]).reindex(keys)
                    else:
                        e1 = s8[(s8.group == group) & (s8.tgt_loop == j)]
                        nat_r = e1[e1.cond == "C1_native"].set_index(["world", "query"]).reindex(keys)
                        dir_r = e1[(e1.cond == "C2_direct") & (e1.src_loop == i)].set_index(["world", "query"]).reindex(keys)
                        fp_r = e1[e1.cond == "C5_target_patch"].set_index(["world", "query"]).reindex(keys)
                    ns_, ds_ = nat_r.success.astype(float).values, dir_r.success.astype(float).values
                    e, lo, hi = paired_diff(ns_, ds_, worlds)
                    elig = nat_r.eligible.astype(bool).values
                    r.update(editor_native=ns_.mean(), editor_direct=ds_.mean(), editor_gap=e, editor_gap_lo=lo,
                             editor_gap_hi=hi, editor_full_patch=fp_r.success.astype(float).mean(),
                             editor_native_eligible=ns_[elig].mean(), editor_direct_eligible=ds_[elig].mean(),
                             eligible_frac=elig.mean(),
                             local_decode_native=nat_r.local_decode_target.astype(float).mean(),
                             local_decode_direct=dir_r.local_decode_target.astype(float).mean())
                    if s8 is not None and i != 4:
                        e8 = s8[(s8.group == group) & (s8.tgt_loop == j) & (s8.src_loop == i)]
                        for cname, lab in (("C2ctr_direct_tgtcenter", "C"), ("C2std_direct_tgtstd", "D")):
                            x = e8[e8.cond == cname].set_index(["world", "query"]).reindex(keys).success.astype(float).values
                            e, lo, hi = paired_diff(ns_, x, worlds)
                            r[f"editor_calibrated_{lab}"] = x.mean()
                            r[f"editor_gap_{lab}"], r[f"editor_gap_{lab}_lo"], r[f"editor_gap_{lab}_hi"] = e, lo, hi
                    rows.append(r)
            print(world_set, d, group, "done", flush=True)
    return pd.DataFrame(rows)


def flags(M):
    M = M.copy()
    ok = (M.editor_native >= 0.9) & (M.editor_full_patch >= 0.9)
    M["caseB_matched_raw"] = ok & (M.probe_gap_A <= 0.05) & (M.editor_gap >= 0.20)
    M["caseB_matched_raw_ci"] = ok & (M.probe_gap_A_hi <= 0.05) & (M.editor_gap_lo >= 0.20)
    if "editor_gap_C" in M:
        M["caseB_matched_ctr"] = ok & (M.probe_gap_C <= 0.05) & (M.editor_gap_C >= 0.20)
    return M


def main():
    m1 = part1()
    print("v1 reproduction: Case B", int(m1.caseB_v1.sum()), "/", len(m1))
    print(m1.groupby(["domain", "group"]).caseB_v1.sum().to_string())
    parts = [matched("v1_test")]
    if any((ROOT / "cache/pilot_v2").glob("clean_confirm2_*.npz")):
        parts.append(matched("v2_confirm"))
    M = flags(pd.concat(parts, ignore_index=True))
    M.to_csv(OUT / "matched_probe_editor.csv", index=False)
    print(M.groupby(["world_set", "domain", "group"])[["caseB_matched_raw", "caseB_matched_raw_ci"]].sum().to_string())


if __name__ == "__main__":
    main()
