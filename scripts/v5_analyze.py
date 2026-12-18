"""Pilot v5 analysis: world-level tables, paired world-cluster bootstrap CIs (2000 resamples, seed 3101), figures.

  v5_analyze.py {explore|confirm} {s26|s27|s28|s29|s30|s31|s32|all}

Unit = world. Runs -> item (mean over random directions / pairs) -> world. Pooled-domain rows use the domain-stratified
bootstrap of looplens.v3.stats (B = 2000, seed 3101). Primary success = unconditional (all valid pairs); eligible-only
means are reported alongside. Outputs: results/pilot_v5/<set>/..., figures/v5/[explore/]... (PDF + PNG).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.evaluation.plotting import CONTROL, INK2, SEQ_CMAP, SLOTS, heatmap, save, setup  # noqa: E402
from looplens.v3.stats import boot_mean, paired  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

RUNS = ROOT / "results/pilot_v5/runs"
SETS = {"explore": ("explore", "confirm4"), "confirm": ("confirm", "confirm5")}
PRIMARY = ["weekday", "month"]
EQ_MARGIN = 0.03          # equivalence margin (proportion) for "path = X" statements
VALS = ("success", "eligible", "margin_change")


def pair_lbl(i, j):
    return f"L{i}→L{j}"


# ----------------------------------------------------------------------------- loading and aggregation
def load(tag, domain, n_cls=None, cols=None):
    f = RUNS / f"{tag}_runs.parquet"
    if not f.exists():
        return None
    r = pd.read_parquet(f, columns=cols)
    if "world" not in r.columns:
        r["world"] = r["item"] // (n_cls or len(CLASSES[domain]))
    b = pd.read_parquet(RUNS / f"{tag}_blocks.parquet").drop(columns=["n", "k"], errors="ignore")
    df = r.merge(b, on="block")
    df["domain"] = domain
    return df


def item_means(df, keys):
    """runs -> item level (mean over random directions). Keeps unconditional success, eligible-only success."""
    keys = list(keys)
    g = df.groupby(keys + ["domain", "world", "item"], observed=True)
    out = g.agg(success=("success", "mean"), eligible=("eligible", "mean"), margin_change=("margin_change", "mean")).reset_index()
    out["succ_elig"] = out["success"].where(out["eligible"] > 0.5)
    return out


def world_level(im, keys):
    keys = list(keys)
    it = im.groupby(keys + ["domain", "world", "item"], observed=True)[["success", "succ_elig", "margin_change"]].mean().reset_index()
    return it.groupby(keys + ["domain", "world"], observed=True)[["success", "succ_elig", "margin_change"]].mean().reset_index()


def summarize(W, keys, domains=None, value="success"):
    """One row per (keys, scope) with scope in per-domain + pooled (stratified); mean and 95 % CI over worlds."""
    keys = list(keys)
    rows = []
    for key, g in W.groupby(keys, observed=True, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        doms = sorted(g.domain.unique())
        scopes = [(d, g[g.domain == d]) for d in doms] + ([("pooled", g)] if len(doms) > 1 else [])
        for sc, h in scopes:
            est, lo, hi, n = boot_mean(h[["domain", "world", value]].dropna(), value)
            rows.append({**dict(zip(keys, key)), "scope": sc, "mean": est, "lo": lo, "hi": hi, "n_worlds": n,
                         "mean_eligible_only": h["succ_elig"].mean() if value == "success" else np.nan,
                         "margin_change": h["margin_change"].mean()})
    return pd.DataFrame(rows)


def contrast(W, sel_a, sel_b, label, value="success", scopes=None):
    """Paired world contrast a - b. sel_*: dict column -> value. Per domain and pooled."""
    def pick(sel):
        m = np.ones(len(W), bool)
        for k, v in sel.items():
            m &= (W[k] == v).to_numpy()
        return W[m].groupby(["domain", "world"], observed=True)[value].mean().reset_index()
    A, Bv = pick(sel_a), pick(sel_b)
    out = []
    doms = sorted(set(A.domain) & set(Bv.domain))
    for sc in (scopes or doms + (["pooled"] if len(doms) > 1 else [])):
        a = A if sc == "pooled" else A[A.domain == sc]
        b = Bv if sc == "pooled" else Bv[Bv.domain == sc]
        if len(a) == 0 or len(b) == 0:
            continue
        r = paired(a, b, value)
        out.append({"contrast": label, "scope": sc, **r,
                    "equivalent_3pp": bool(r["lo"] >= -EQ_MARGIN and r["hi"] <= EQ_MARGIN),
                    "a": json.dumps(sel_a, default=str), "b": json.dumps(sel_b, default=str)})
    return out


def outdir(setname):
    p = ROOT / "results/pilot_v5" / setname
    p.mkdir(parents=True, exist_ok=True)
    return p


def figdir(setname):
    p = ROOT / "figures/v5" / ("" if setname == "confirm" else "explore")
    p.mkdir(parents=True, exist_ok=True)
    return p


def fmt_ci(r, sc=100):
    return f"{sc * r['mean']:.1f} [{sc * r['lo']:.1f}, {sc * r['hi']:.1f}]"


# ============================================================================= Stage 26
S26_FAM = ["B6_path", "B1_clean", "B3_mid", "B2_end", "B5_interior", "B7c_covpath", "B10_deltapca", "B11_random"]
S26_LBL = {"B0_local": "B0 local", "B1_clean": "B1 pooled clean", "B2_end": "B2 endpoint", "B3_mid": "B3 midpoint",
           "B4_startend": "B4 start+end", "B5_interior": "B5 interior", "B6_path": "B6 full path", "B7_randpath": "B7 random path (iso)",
           "B7c_covpath": "B7c random path (cov)", "B8_wrongpath": "B8 wrong-class path", "B9_otherworld": "B9 other-world path",
           "B10_deltapca": "B10 Δ-PCA", "B11_random": "B11 random", "B12_actpca": "B12 activation PCA", "B13_editorout": "B13 editor output"}


def s26(setname):
    mode, ns = SETS[setname]
    O, F = outdir(setname), figdir(setname)
    dfs, metas, geos = [], [], []
    for d in PRIMARY:
        tag = f"{mode}_{ns}_{d}_s26"
        df = load(tag, d)
        if df is None:
            continue
        dfs.append(df)
        m = pd.read_csv(RUNS / f"{tag}_bases.csv")
        m["domain"] = d
        metas.append(m)
        g = pd.read_parquet(RUNS / f"{tag}_geometry.parquet")
        g["domain"] = d
        geos.append(g)
    if not dfs:
        return
    df = pd.concat(dfs, ignore_index=True)
    meta = pd.concat(metas, ignore_index=True)
    geo = pd.concat(geos, ignore_index=True)
    keys = ["basis", "cfg", "rank", "input", "cond", "src", "tgt"]
    im = item_means(df, keys)
    del df
    Wp = world_level(im, keys)                                     # per pair
    Wa = world_level(im, [k for k in keys if k not in ("src", "tgt")])   # pairs averaged within world
    Wp.to_parquet(O / "s26_world_means.parquet")
    # geometry: per (basis, cfg, rank, src, tgt, domain) mean of fractions; meta: per loop (= tgt)
    gk = geo.groupby(["domain", "basis", "cfg", "rank", "src", "tgt"], observed=True)[["frac_s_in", "frac_t_in", "cos_sin_tin"]].mean().reset_index()
    meta["basis_name"] = meta["basis"].str.split("|").str[0]
    mcols = ["domain", "loop", "basis_name", "cfg", "n_rows", "n_worlds", "n_states", "points", "grad_sec", "cpu_sec", "num_rank_1e-3",
             "num_rank_1e-6", "k_e90", "k_free", "energy_r16", "energy_r48", "energy_r64"]
    mm = meta[mcols].rename(columns={"basis_name": "basis", "loop": "tgt"})
    # ---- basis_ablation.csv: everything, per pair and pairs pooled
    T = pd.concat([summarize(Wp, keys).assign(pair=lambda x: x.src.astype(str) + "->" + x.tgt.astype(str)),
                   summarize(Wa, [k for k in keys if k not in ("src", "tgt")]).assign(pair="both")], ignore_index=True)
    gk2 = gk.copy()
    gk2["pair"] = gk2.src.astype(str) + "->" + gk2.tgt.astype(str)
    T = T.merge(gk2.drop(columns=["src", "tgt"]).rename(columns={"domain": "scope"}), on=["scope", "basis", "cfg", "rank", "pair"], how="left")
    T.to_csv(O / "basis_ablation.csv", index=False)
    # ---- contrasts
    rows = []
    s_ = {"input": "s"}
    for r in ["48", "16", "32", "64"]:
        for c in ["F3", "F4", "F6"]:
            base = {"basis": "B6_path", "cfg": "W", "rank": r, "cond": c, **s_}
            for b, cf in [("B1_clean", "G"), ("B2_end", "G"), ("B3_mid", "G"), ("B4_startend", "G"), ("B5_interior", "G"),
                          ("B10_deltapca", "G"), ("B12_actpca", "G"), ("B13_editorout", "G")]:
                rows += [dict(x, exp="D_same_rank_same_budget" if r == "48" else "C_same_rank_same_budget", rank=r, cond=c)
                         for x in contrast(Wa, base, {"basis": b, "cfg": cf, "rank": r, "cond": c, **s_}, f"B6|G - {b}|{cf}")]
            for b in ["B1_clean", "B2_end", "B3_mid", "B4_startend", "B5_interior", "B7_randpath", "B7c_covpath", "B8_wrongpath",
                      "B9_otherworld", "B10_deltapca", "B12_actpca", "B13_editorout"]:
                rows += [dict(x, exp="A_same_worlds", rank=r, cond=c)
                         for x in contrast(Wa, base, {"basis": b, "cfg": "W", "rank": r, "cond": c, **s_}, f"B6|W - {b}|W")]
            rows += [dict(x, exp="C_same_rank", rank=r, cond=c)
                     for x in contrast(Wa, base, {"basis": "B11_random", "cfg": "-", "rank": r, "cond": c, **s_}, "B6|W - B11")]
    # local (rank N-1) vs B6 at matched rank N-1 is not run; compare local to B6 rank 16 / 48
    for c in ["F3", "F4"]:
        for r in ["16", "48"]:
            rows += [dict(x, exp="local_vs_path", rank=r, cond=c)
                     for x in contrast(Wa, {"basis": "B6_path", "cfg": "W", "rank": r, "cond": c, **s_},
                                       {"basis": "B0_local", "rank": "N-1", "cond": c, **s_}, f"B6|W(r{r}) - B0 local(N-1)")]
    # per-pair primary
    for (i, j) in [(1, 3), (3, 1)]:
        rows += [dict(x, exp="D_per_pair", rank="48", cond="F3", pair=f"{i}->{j}")
                 for x in contrast(Wp[(Wp.src == i) & (Wp.tgt == j)], {"basis": "B6_path", "cfg": "W", "rank": "48", "cond": "F3", **s_},
                                   {"basis": "B1_clean", "cfg": "G", "rank": "48", "cond": "F3", **s_}, "B6|G - B1_clean|G")]
    C = pd.DataFrame(rows)
    C.to_csv(O / "s26_contrasts.csv", index=False)
    # ---- fixed rank / fixed budget / energy-matched tables (views of T plus costs)
    core = T[(T.input == "s") & (T.pair == "both")]
    fr = core[core["rank"].isin(["16", "32", "48", "64"]) & core.cond.isin(["F3", "F4", "F6", "F1x", "F2x"])]
    fr.to_csv(O / "basis_fixed_rank.csv", index=False)
    fb = core[((core.cfg == "G") | core.basis.isin(["B6_path", "B7_randpath", "B7c_covpath", "B8_wrongpath", "B9_otherworld"]))
              & core.cond.isin(["F3", "F4", "F6"])].copy()
    cost = mm.groupby(["basis", "cfg"], observed=True)[["n_rows", "n_worlds", "n_states", "points", "grad_sec", "cpu_sec"]].sum().reset_index()
    cost["note"] = "summed over the two target loops (1 and 3) and both domains"
    fb = fb.merge(cost, on=["basis", "cfg"], how="left")
    fb.to_csv(O / "basis_fixed_gradient_budget.csv", index=False)
    em = core[core.cond.isin(["F3", "F6"]) & core["rank"].isin(["48", "free", "N-1"])]
    em.to_csv(O / "basis_energy_matched.csv", index=False)
    mm.to_csv(O / "s26_basis_meta.csv", index=False)
    fig_s26(setname, T, mm, F)
    print("s26 written", len(T), "rows,", len(C), "contrasts")
    prim = C[(C.contrast == "B6|G - B1_clean|G") & (C.exp == "D_same_rank_same_budget") & (C.cond == "F3")]
    print(prim[["scope", "mean_a", "mean_b", "diff", "lo", "hi", "n_worlds"]].round(4).to_string(index=False))


RANK_ORDER = ["4", "8", "12", "16", "24", "32", "48", "64", "96", "128"]


def fig_s26(setname, T, mm, F):
    setup()
    sel = [("B6_path", "W"), ("B1_clean", "G"), ("B3_mid", "G"), ("B2_end", "G"), ("B7c_covpath", "W"), ("B10_deltapca", "G"),
           ("B11_random", "-")]
    cols = {b: SLOTS[k] for k, (b, _) in enumerate(sel)}
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2), sharex=True)
    for ci, (d, (i, j)) in enumerate([(d, p) for d in PRIMARY for p in [(1, 3), (3, 1)]]):
        for ri, (cond, ylab) in enumerate([("F3", "F3(s) success (%)"), ("F4", "F4(s) success (%)")]):
            ax = axes[ri, ci]
            for b, cf in sel:
                x = T[(T.basis == b) & (T.cfg == cf) & (T.cond == cond) & (T.input == "s") & (T.pair == f"{i}->{j}") & (T.scope == d)
                      & T["rank"].isin(RANK_ORDER)]
                if len(x) == 0:
                    continue
                x = x.assign(r=x["rank"].astype(int)).sort_values("r")
                ax.fill_between(x.r, 100 * x.lo, 100 * x.hi, color=cols[b], alpha=0.12, lw=0)
                ax.plot(x.r, 100 * x["mean"], color=cols[b], lw=1.6, marker="o", ms=3, label=S26_LBL[b] + f" [{cf}]")
            loc = T[(T.basis == "B0_local") & (T.cond == cond) & (T.input == "s") & (T.pair == f"{i}->{j}") & (T.scope == d)]
            if len(loc):
                ax.axhline(100 * loc["mean"].iloc[0], color=CONTROL, ls="--", lw=1, label="B0 local (rank N−1)")
            ax.set_xscale("log", base=2)
            ax.set_xticks([4, 8, 16, 32, 64, 128], ["4", "8", "16", "32", "64", "128"])
            ax.set_ylim(-3, 103)
            ax.set_title(f"{d} {pair_lbl(i, j)}", loc="left")
            if ci == 0:
                ax.set_ylabel(ylab)
            if ri == 1:
                ax.set_xlabel("basis rank")
    axes[0, 0].legend(frameon=False, fontsize=6, loc="lower right")
    fig.suptitle("Stage 26 — keep-only (F3) and remove (F4) by basis and rank; band = 95% world-bootstrap CI", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    save(fig, F / "basis_rank_curves")
    # cost-accuracy: x = gradient states (summed over loops) ; y = F3(s) rank 48 pooled
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ai, cond in enumerate(["F3", "F6"]):
        ax = axes[ai]
        sub = T[(T.cond == cond) & (T.input == "s") & (T["rank"] == "48") & (T.scope == "pooled") & (T.pair == "both")]
        cost = mm.groupby(["basis", "cfg"])["n_states"].sum().reset_index()
        sub = sub.merge(cost, on=["basis", "cfg"], how="left")
        for k, r in sub.iterrows():
            fam = r.basis
            c = cols.get(fam, CONTROL)
            x = max(r.n_states, 1)
            ax.plot([x, x], [100 * r.lo, 100 * r.hi], color=c, lw=1.2)
            ax.plot(x, 100 * r["mean"], "o", color=c, ms=4.5, mec="white", mew=0.6)
            ax.annotate(f"{fam.split('_')[0]}|{r.cfg}", (x, 100 * r["mean"]), fontsize=5.5, color=INK2, xytext=(3, 2),
                        textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("gradient states used to build the basis (0 → plotted at 1: no gradients)")
        ax.set_ylabel(f"{cond}(s) success, rank 48 (%)")
        ax.set_title(f"{cond}: success vs gradient cost (weekday+month pooled)", loc="left")
    fig.tight_layout()
    save(fig, F / "basis_cost_accuracy")


# ============================================================================= Stage 27
def s27(setname):
    mode, ns = SETS[setname]
    O, F = outdir(setname), figdir(setname)
    tag0 = f"{mode}_{ns}_s27"
    if not (RUNS / f"{tag0}_info.json").exists():
        return
    info = json.loads((RUNS / f"{tag0}_info.json").read_text())
    doms = [d for d in info["domains"]]
    keys = ["part", "basis", "rank", "input", "cond", "src", "tgt"]
    Ws, Wps, geos = [], [], []
    for dt in doms:
        df = load(f"{tag0}dom_{dt}", dt)
        if df is None:
            continue
        df["test"] = f"{dt}|T2|letters"
        im = item_means(df, keys + ["test"])
        Ws.append(world_level(im, [k for k in keys if k not in ("src", "tgt")] + ["test"]))
        Wps.append(world_level(im, keys + ["test"]))
        g = pd.read_parquet(RUNS / f"{tag0}dom_{dt}_geometry.parquet")
        g["test"] = f"{dt}|T2|letters"
        geos.append(g)
    for part, variants in (("tpl", [("T1", "letters"), ("T3", "letters")]), ("code", [("T2", "words")])):
        for dt in ("weekday", "month"):
            for tpl, cs in variants:
                tag = f"{tag0}{part}_{dt}_{tpl}_{cs}"
                df = load(tag, dt)
                if df is None:
                    continue
                df["test"] = f"{dt}|{tpl}|{cs}"
                im = item_means(df, keys + ["test"])
                Ws.append(world_level(im, [k for k in keys if k not in ("src", "tgt")] + ["test"]))
                Wps.append(world_level(im, keys + ["test"]))
                g = pd.read_parquet(RUNS / f"{tag}_geometry.parquet")
                g["test"] = f"{dt}|{tpl}|{cs}"
                geos.append(g)
    W = pd.concat(Ws, ignore_index=True)
    Wp = pd.concat(Wps, ignore_index=True)
    geo = pd.concat(geos, ignore_index=True)
    W.to_parquet(O / "s27_world_means.parquet")
    Wp.to_parquet(O / "s27_world_means_per_pair.parquet")
    gm = geo.groupby(["test", "part", "basis"], observed=True)[["frac_s_in", "frac_t_in", "cos_sin_tin", "frac_pred_in"]].mean().reset_index()
    # ---- summaries (per test context, pairs pooled and per pair)
    S = pd.concat([summarize(W, ["test", "part", "basis", "rank", "input", "cond"]).assign(pair="both"),
                   summarize(Wp, ["test", "part", "basis", "rank", "input", "cond", "src", "tgt"]).assign(
                       pair=lambda x: x.src.astype(str) + "->" + x.tgt.astype(str))], ignore_index=True)
    S = S.merge(gm, on=["test", "part", "basis"], how="left")
    S["train"] = S.basis.str.split("|").str[0]
    S["test_domain"] = S.test.str.split("|").str[0]
    clean = pd.DataFrame([{"test": k, **{a: v[a] for a in ("n_items", "n_valid", "clean_acc", "eligible")}} for k, v in info["contexts"].items()])
    S = S.merge(clean, on="test", how="left")
    # ---- transfer gaps (native - transferred), F3(s) rank 48 + other conds
    rows = []
    for dt in doms:
        tst = f"{dt}|T2|letters"
        Wt = W[W.test == tst]
        for c, inp in [("F3", "s"), ("F4", "s"), ("F1x", "s"), ("F2x", "s"), ("F6", "s"), ("F3", "t"), ("N5", "pred")]:
            nat = {"basis": f"{dt}|B6nat", "rank": "48", "cond": c, "input": inp}
            for b in [f"{d}|B6nat" for d in doms if d != dt] + [f"{d}|B6rows" for d in doms if d != dt] + \
                     [f"{d}|B6states" for d in doms if d != dt] + ["mixed", f"lodo-{dt}", "B11", f"{dt}|B1nat", f"{dt}|B10"] + \
                     [f"{d}|B1nat" for d in doms if d != dt] + [f"{d}|B10" for d in doms if d != dt]:
                for x in contrast(Wt, nat, {**nat, "basis": b}, f"native - {b}"):
                    rows.append(dict(x, test=tst, train=b, cond=c, input=inp, kind="domain"))
        # cross-loop: basis of loop 4-j applied at loop j (per pair)
        Wq = Wp[Wp.test == tst]
        for (i, j) in [(1, 3), (3, 1)]:
            for c, inp in [("F3", "s"), ("F3", "t"), ("N5", "pred")]:
                nat = {"basis": f"{dt}|B6nat", "rank": "48", "cond": c, "input": inp, "src": i, "tgt": j}
                for x in contrast(Wq, nat, {**nat, "basis": f"{dt}|B6nat|loop{4 - j}"}, f"native - loop{4 - j} basis"):
                    rows.append(dict(x, test=tst, train=f"{dt}|B6nat|loop{4 - j}", cond=c, input=inp, kind="loop", pair=f"{i}->{j}"))
    for tst in sorted(W.test.unique()):
        dt, tpl, cs = tst.split("|")
        if tpl == "T2" and cs == "letters":
            continue
        native_key = f"{dt}|B6nat_{tpl}_{cs}"
        for c, inp in [("F3", "s"), ("F4", "s"), ("F1x", "s"), ("F2x", "s"), ("F6", "s"), ("F3", "t"), ("N5", "pred")]:
            nat = {"basis": native_key, "rank": "48", "cond": c, "input": inp}
            for b in [f"{dt}|B6nat", "B11"] + [f"{dt}|B6nat_{v}" for v in ("T1_letters", "T3_letters", "T2_words") if v != f"{tpl}_{cs}"]:
                for x in contrast(W[W.test == tst], nat, {**nat, "basis": b}, f"native({native_key}) - {b}"):
                    rows.append(dict(x, test=tst, train=b, cond=c, input=inp, kind="template" if cs == "letters" else "code"))
    G = pd.DataFrame(rows)
    # macro over ordered train != test pairs (B6nat, F3 s): mean of per-pair world diffs, pooled bootstrap over test domains
    mac = []
    for c, inp in [("F3", "s"), ("F3", "t"), ("N5", "pred")]:
        diffs = []
        for dt in doms:
            tst = f"{dt}|T2|letters"
            Wt = W[(W.test == tst) & (W["rank"] == "48") & (W.cond == c) & (W.input == inp)]
            nat = Wt[Wt.basis == f"{dt}|B6nat"].set_index("world")["success"]
            tr = Wt[Wt.basis.isin([f"{d}|B6nat" for d in doms if d != dt])].groupby("world")["success"].mean()
            lo = Wt[Wt.basis == f"lodo-{dt}"].set_index("world")["success"]
            mx = Wt[Wt.basis == "mixed"].set_index("world")["success"]
            diffs.append(pd.DataFrame({"domain": dt, "world": nat.index, "loss_transfer": (nat - tr.reindex(nat.index)).values,
                                       "loss_lodo": (nat - lo.reindex(nat.index)).values, "loss_mixed": (nat - mx.reindex(nat.index)).values}))
        D = pd.concat(diffs, ignore_index=True)
        for col in ("loss_transfer", "loss_lodo", "loss_mixed"):
            est, l, h, n = boot_mean(D[["domain", "world", col]].dropna(), col)
            per = {dd: D[D.domain == dd][col].mean() for dd in doms}
            worst = max(per, key=per.get)
            el, wl, wh, _ = boot_mean(D[D.domain == worst][["domain", "world", col]].dropna(), col)
            mac.append({"cond": c, "input": inp, "measure": col, "macro": est, "lo": l, "hi": h, "n_worlds": n,
                        **{f"loss_{dd}": v for dd, v in per.items()}, "worst_domain": worst, "worst": el, "worst_lo": wl, "worst_hi": wh})
    M = pd.DataFrame(mac)
    S[(S.part == "dom")].to_csv(O / "cross_domain_basis_transfer.csv", index=False)
    G[G.kind == "domain"].to_csv(O / "cross_domain_transfer_gaps.csv", index=False)
    M.to_csv(O / "cross_domain_macro.csv", index=False)
    S[S.part == "tpl"].merge(G[G.kind == "template"][["test", "train", "cond", "input", "scope", "diff", "lo", "hi"]].rename(
        columns={"train": "basis", "diff": "gap", "lo": "gap_lo", "hi": "gap_hi", "scope": "gap_scope"}), on=["test", "basis", "cond", "input"],
        how="left").to_csv(O / "cross_template_transfer.csv", index=False)
    S[S.part == "code"].merge(G[G.kind == "code"][["test", "train", "cond", "input", "scope", "diff", "lo", "hi"]].rename(
        columns={"train": "basis", "diff": "gap", "lo": "gap_lo", "hi": "gap_hi", "scope": "gap_scope"}), on=["test", "basis", "cond", "input"],
        how="left").to_csv(O / "cross_code_vocabulary_transfer.csv", index=False)
    G[G.kind == "loop"].to_csv(O / "cross_loop_basis_transfer.csv", index=False)
    # ---- leave-one-class-out: items involving c, loco basis vs full native basis on the same items
    lrows = []
    for dt in [d for d in doms if d in ("weekday", "month")]:
        df = load(f"{tag0}dom_{dt}", dt)
        if df is None:
            continue
        df = df[(df.input == "s") & (df.cond.isin(["F3", "F4", "F1x", "F2x"])) & (df["rank"] == "48")]
        lo = df[df.part == "loco"].groupby(["cond", "src", "tgt", "world", "item"])["success"].mean().rename("loco")
        nat = df[(df.part == "dom") & (df.basis == f"{dt}|B6nat")].groupby(["cond", "src", "tgt", "world", "item"])["success"].mean().rename("full")
        J = pd.concat([lo, nat], axis=1, join="inner").reset_index()
        J["domain"] = dt
        for c in J.cond.unique():
            wl = J[J.cond == c].groupby(["domain", "world"])[["loco", "full"]].mean().reset_index()
            r = paired(wl.rename(columns={"loco": "success"})[["domain", "world", "success"]],
                       wl.rename(columns={"full": "success"})[["domain", "world", "success"]])
            lrows.append({"domain": dt, "cond": c, "loco": r["mean_a"], "full": r["mean_b"], "diff": r["diff"], "lo": r["lo"], "hi": r["hi"],
                          "n_worlds": r["n_worlds"], "note": "weak class holdout: class and code still in every training prompt"})
    pd.DataFrame(lrows).to_csv(O / "cross_class_holdout.csv", index=False)
    # ---- basis geometry
    bg = pd.read_csv(RUNS / f"{tag0}_basis_geometry.csv")
    bg.to_csv(O / "basis_overlap_geometry.csv", index=False)
    pd.read_csv(RUNS / f"{tag0}_bases.csv").to_csv(O / "s27_bases.csv", index=False)
    fig_s27(setname, S, bg, doms, F)
    print("s27 written:", len(S), "summary rows,", len(G), "gaps")
    print(M.round(4).to_string(index=False))


def fig_s27(setname, S, bg, doms, F):
    setup()
    trains = [f"{d}|B6nat" for d in doms] + ["mixed", "lodo", "B11"]
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.4))
    for ci, (cond, inp, ttl) in enumerate([("F3", "s", "F3(s) oracle input"), ("N5", "pred", "N5 non-oracle input (P_R of S3 editor)")]):
        for ri, (i, j) in enumerate([(1, 3), (3, 1)]):
            ax = axes[ri, ci]
            M = np.full((len(trains), len(doms)), np.nan)
            for a, tr in enumerate(trains):
                for b, dt in enumerate(doms):
                    key = f"lodo-{dt}" if tr == "lodo" else tr
                    x = S[(S.test == f"{dt}|T2|letters") & (S.basis == key) & (S["rank"] == "48") & (S.cond == cond) & (S.input == inp)
                          & (S.pair == f"{i}->{j}") & (S.scope == dt)]
                    if len(x):
                        M[a, b] = 100 * x["mean"].iloc[0]
            heatmap(ax, M, [t.replace("|B6nat", " B6") for t in trains], doms, title=f"{ttl}, {pair_lbl(i, j)}",
                    xlabel="test domain", ylabel="basis trained on")
    fig.suptitle("Stage 27 — cross-domain transfer of rank-48 bases (success %, no refitting on the test domain)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    save(fig, F / "cross_domain_heatmaps")
    # geometry: mean cos^2 between domain B6nat bases + mixed + B1nat, per loop
    names = [f"{d}|{{j}}|B6nat" for d in doms] + [f"{d}|{{j}}|B1nat" for d in doms] + ["all|{j}|mixed"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ai, j in enumerate([1, 3]):
        nm = [n.format(j=j) for n in names]
        M = np.full((len(nm), len(nm)), np.nan)
        sub = bg[bg.loop.astype(str) == str(j)]
        for a in range(len(nm)):
            M[a, a] = 1.0
            for b in range(len(nm)):
                x = sub[((sub.a == nm[a]) & (sub.b == nm[b])) | ((sub.a == nm[b]) & (sub.b == nm[a]))]
                if len(x):
                    M[a, b] = x.mean_cos2.iloc[0]
        lbl = [n.replace(f"|{j}|", " ") for n in nm]
        heatmap(axes[ai], 100 * M, lbl, lbl, title=f"mean cos² of principal angles ×100, rank-48 bases at loop {j}",
                xlabel="", ylabel="")
        axes[ai].tick_params(axis="x", rotation=60)
    fig.tight_layout()
    save(fig, F / "basis_overlap_geometry")


# ============================================================================= Stage 28
S28_ENERGY = {"N5": "frac_R", "N6": "frac_PCA", "N7": "frac_rand", "N8": "frac_clean"}
DEPLOY = {(1, 2), (1, 3), (2, 3)}


def s28(setname):
    mode, ns = SETS[setname]
    O, F = outdir(setname), figdir(setname)
    Ws, Wps, geos, eds = [], [], [], []
    for d in PRIMARY:
        tag = f"{mode}_{ns}_{d}_s28"
        df = load(tag, d)
        if df is None:
            continue
        df["rank"] = df["rank"].astype(str)
        im = item_means(df, ["cond", "rank", "deploy", "src", "tgt"])
        Ws.append(world_level(im, ["cond", "rank", "deploy"]))
        Wps.append(world_level(im, ["cond", "rank", "deploy", "src", "tgt"]))
        g = pd.read_parquet(RUNS / f"{tag}_geometry.parquet")
        g["domain"] = d
        geos.append(g)
        e = pd.read_csv(RUNS / f"{tag}_editors.csv")
        e["domain"] = d
        eds.append(e)
    if not Ws:
        return
    W, Wp, geo, ed = pd.concat(Ws), pd.concat(Wps), pd.concat(geos), pd.concat(eds)
    Wp.to_parquet(O / "s28_world_means_per_pair.parquet")
    S = pd.concat([summarize(W, ["cond", "rank", "deploy"]).assign(pair="deploy-pooled"),
                   summarize(Wp, ["cond", "rank", "deploy", "src", "tgt"]).assign(pair=lambda x: x.src.astype(str) + "->" + x.tgt.astype(str))],
                  ignore_index=True)
    # retained energy / norms per pair (geometry is per item)
    geo["deploy"] = [(a, b) in DEPLOY for a, b in zip(geo.src, geo.tgt)]
    en = []
    for rk in ["4", "8", "12", "16", "24", "32", "48", "64", "96", "128"]:
        for c, col in S28_ENERGY.items():
            if f"{col}_r{rk}" in geo:
                for dep, g in geo.groupby("deploy"):
                    en.append({"cond": c, "rank": rk, "deploy": dep, "retained_energy_mean": g[f"{col}_r{rk}"].mean(),
                               "retained_energy_median": g[f"{col}_r{rk}"].median(),
                               "cos_projN4_t": g[f"cos_projN4_t_r{rk}"].mean() if c == "N5" else np.nan})
    E = pd.DataFrame(en)
    S = S.merge(E, on=["cond", "rank", "deploy"], how="left")
    S.to_csv(O / "nonoracle_editor_results.csv", index=False)
    # primary H28 and secondary contrasts, deployment pairs pooled (within world), weekday + month
    Wd = W[W.deploy]
    rows = []
    for a, b in [("N4", "N5"), ("N5", "N7m"), ("N5", "N6m"), ("N5", "N8m"), ("N5", "N4s"), ("N0", "N5"), ("N4", "N8"), ("N4", "N6"),
                 ("N5", "N8"), ("N9", "N0"), ("N11", "N10"), ("N5n", "N5"), ("O1", "N5"), ("O2", "O1"), ("L48", "RRR48"), ("N0", "N4")]:
        rows += [dict(x, a_cond=a, b_cond=b) for x in contrast(Wd, {"cond": a, "rank": "48"}, {"cond": b, "rank": "48"}, f"{a} - {b}")]
    C = pd.DataFrame(rows)
    fr = geo[geo.deploy]["frac_R_r48"]
    C["frac_R_r48_deploy_mean"] = fr.mean()
    C.to_csv(O / "s28_contrasts.csv", index=False)
    sw = S[S.cond.isin(["N5", "N6", "N7", "N8", "O2"]) & (S.pair == "deploy-pooled") & S.deploy]
    sw.to_csv(O / "functional_editor_rank_sweep.csv", index=False)
    # cost table
    d = 2048
    cost = [{"method": "N4 (S3 transplant)", "test_time_params": 0, "flops_per_edit": 0, "note": "frozen v1 editor + scalar"},
            {"method": "N5 = P_R(N4), rank 48", "test_time_params": 48 * d, "flops_per_edit": 2 * 2 * 48 * d,
             "note": "adds a d x 48 projection; no speed-up"},
            {"method": "v1 editor (rank N-1)", "test_time_params": "2 d (N-1) + 2 d", "flops_per_edit": "4 d (N-1)", "note": "frozen v1"}]
    for _, r in ed.iterrows():
        cost.append({"method": f"{r.editor} (loop {r.loop}, {r.domain})", "test_time_params": r.params,
                     "fixed_basis_params": r.fixed_basis_params, "lam_rel": r.lam_rel, "val_mse": r.val_mse, "fit_sec": r.fit_sec})
    pd.DataFrame(cost).to_csv(O / "functional_editor_cost.csv", index=False)
    fig_s28(S, F)
    p = C[C.contrast == "N4 - N5"]
    print("s28 primary N4 - N5 (deploy pooled):")
    print(p[["scope", "mean_a", "mean_b", "diff", "lo", "hi", "n_worlds", "frac_R_r48_deploy_mean"]].round(4).to_string(index=False))


def fig_s28(S, F):
    setup()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    cols = {"N5": SLOTS[0], "N6": SLOTS[6], "N7": CONTROL, "N8": SLOTS[1]}
    lbl = {"N5": "N5 P_R (B6 path basis)", "N6": "N6 P_PCA (Δ-PCA)", "N7": "N7 P_rand", "N8": "N8 P_clean (B1)"}
    for c in ["N5", "N8", "N6", "N7"]:
        x = S[(S.cond == c) & (S.pair == "deploy-pooled") & S.deploy & (S.scope == "pooled")].dropna(subset=["retained_energy_mean"])
        x = x.assign(r=x["rank"].astype(int)).sort_values("r")
        ax.plot(100 * x.retained_energy_mean, 100 * x["mean"], marker="o", ms=3.5, color=cols[c], lw=1.6, label=lbl[c])
        for _, r in x.iterrows():
            ax.plot([100 * r.retained_energy_mean] * 2, [100 * r.lo, 100 * r.hi], color=cols[c], lw=1)
            if r.r in (16, 48, 128):
                ax.annotate(f"r{r.r}", (100 * r.retained_energy_mean, 100 * r["mean"]), fontsize=6, color=INK2, xytext=(3, -8),
                            textcoords="offset points")
    n4 = S[(S.cond == "N4") & (S.pair == "deploy-pooled") & S.deploy & (S.scope == "pooled")]
    if len(n4):
        ax.axhline(100 * n4["mean"].iloc[0], color=INK2, ls="--", lw=1, label="N4 S3 transplant (100 % energy)")
    ax.set_xscale("log")
    ax.set_xlabel("retained energy of the S3 update ‖P x‖²/‖x‖² (%)")
    ax.set_ylabel("success (%), deployment pairs, weekday+month")
    ax.set_title("Stage 28 — non-oracle projected editing: success vs retained energy (rank sweep)", loc="left")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    save(fig, F / "nonoracle_energy_success")


# ============================================================================= Stage 29
def s29(setname):
    mode, ns = SETS[setname]
    O, F = outdir(setname), figdir(setname)
    Wps, geos, cal = [], [], []
    for d in PRIMARY:
        tag = f"{mode}_{ns}_{d}_s29"
        df = load(tag, d)
        if df is None:
            continue
        df["rank"] = df["rank"].astype(str)
        im = item_means(df, ["basis", "rank", "input", "cond", "alpha", "src", "tgt"])
        Wps.append(world_level(im, ["basis", "rank", "input", "cond", "alpha", "src", "tgt"]))
        g = pd.read_parquet(RUNS / f"{tag}_geometry.parquet")
        g["domain"] = d
        geos.append(g)
        info = json.loads((RUNS / f"{tag}_info.json").read_text())
        ct = pd.DataFrame(info["calib_table"])
        ct["domain"] = d
        ct["run_pairs"] = json.dumps(info["run_pairs"])
        ct["calib_clean_acc"] = info["calib"]["clean_acc"]
        ct["calib_eligible"] = info["calib"]["eligible"]
        cal.append(ct)
    if not Wps:
        return
    Wp = pd.concat(Wps)
    Wp.to_parquet(O / "s29_world_means_per_pair.parquet")
    geo = pd.concat(geos)
    pd.concat(cal).to_csv(O / "dense_calibration.csv", index=False)
    S = summarize(Wp, ["src", "tgt", "basis", "rank", "input", "cond", "alpha"])
    gm = geo.groupby(["domain", "src", "tgt", "basis"])[["frac_s_in", "frac_t_in", "cos_sin_tin", "frac_s_Rprime"]].mean().reset_index()
    gp = geo.groupby(["src", "tgt", "basis"])[["frac_s_in", "frac_t_in", "cos_sin_tin", "frac_s_Rprime"]].mean().reset_index().assign(domain="pooled")
    gm = pd.concat([gm, gp]).rename(columns={"domain": "scope"})
    gm["basis_name"] = gm.basis
    S["basis_name"] = np.where(S.basis == "-", "-", S.basis)
    S = S.merge(gm.drop(columns=["basis"]), on=["scope", "src", "tgt", "basis_name"], how="left")
    S.to_csv(O / "dense_functional_reference.csv", index=False)
    rows = []
    for (i, j) in [(7, 14), (14, 7), (4, 11), (11, 4)]:
        Wq = Wp[(Wp.src == i) & (Wp.tgt == j) & (Wp.alpha == 1.0)]
        if len(Wq) == 0:
            continue
        b6 = {"basis": "B6_path|G", "rank": "48", "input": "s", "cond": "F3"}
        for lab, a, b in [("C - F3_B6", {"basis": "-", "rank": "-", "input": "s", "cond": "C"}, b6),
                          ("F3_B6 - F3_B11", b6, {**b6, "basis": "B11_random|-"}),
                          ("F3_B6 - F3_B1", b6, {**b6, "basis": "B1_clean|G"}),
                          ("F3_B6 - F3_B10", b6, {**b6, "basis": "B10_deltapca|G"}),
                          ("C - R1", {"basis": "-", "rank": "-", "input": "s", "cond": "C"}, {"basis": "-", "rank": "-", "input": "s", "cond": "R1"}),
                          ("F3_B6 - F4_B6", b6, {**b6, "cond": "F4"})]:
            rows += [dict(x, src=i, tgt=j) for x in contrast(Wq, a, b, lab)]
    C = pd.DataFrame(rows)
    C.to_csv(O / "s29_contrasts.csv", index=False)
    fig_s29(setname, S, F)
    x = S[(S.scope == "pooled") & (S.alpha == 1.0) & (S["rank"].isin(["48", "-"])) & S.cond.isin(["A", "C", "R1", "F3", "F4"])
          & S.basis.isin(["-", "B6_path|G", "B1_clean|G", "B11_random|-"])]
    print("s29:")
    print((x.pivot_table(index=["src", "tgt"], columns=["basis", "input", "cond"], values="mean") * 100).round(1).to_string())


def fig_s29(setname, S, F):
    setup()
    pairs = [(7, 14), (14, 7), (4, 11), (11, 4)]
    conds = [("A", "t", "-", "A target patch"), ("C", "s", "-", "C real source Δ"), ("R1", "s", "-", "R1 radial random"),
             ("F3", "s", "B6_path|G", "F3 B6 (s)"), ("F4", "s", "B6_path|G", "F4 B6 (s)"), ("F6", "s", "B6_path|G", "F6 B6 (s)"),
             ("F3", "t", "B6_path|G", "F3 B6 (t)"), ("F3", "s", "B1_clean|G", "F3 B1 clean (s)"), ("F3", "s", "B10_deltapca|G", "F3 Δ-PCA (s)"),
             ("F3", "s", "B11_random|-", "F3 random (s)")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8), sharey=True)
    for ai, (i, j) in enumerate(pairs):
        ax = axes[ai]
        for yi, (c, inp, b, lab) in enumerate(conds):
            x = S[(S.src == i) & (S.tgt == j) & (S.cond == c) & (S.input == inp) & (S.basis == b) & (S.alpha == 1.0) & (S.scope == "pooled")
                  & S["rank"].isin(["48", "-"])]
            if len(x) == 0:
                continue
            r = x.iloc[0]
            col = CONTROL if b in ("-",) else SLOTS[0] if b.startswith("B6") else SLOTS[1] if b.startswith("B1_") else SLOTS[6] if b.startswith("B10") else INK2
            ax.plot([100 * r.lo, 100 * r.hi], [yi, yi], color=col, lw=1.6)
            ax.plot(100 * r["mean"], yi, "o", color=col, ms=4, mec="white", mew=0.5)
        ax.set_yticks(range(len(conds)), [c[3] for c in conds])
        ax.invert_yaxis()
        ax.set_xlim(-3, 103)
        ax.set_xlabel("success (%)")
        ax.set_title(f"Qwen2.5-1.5B L{i}→L{j}{' (primary)' if (i, j) in pairs[:2] else ''}", loc="left")
    fig.suptitle("Stage 29 — dense reference, rank 48, α = 1 (weekday+month pooled; 95% world CI)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    save(fig, F / "dense_basis_interventions")
    # dense vs looped: retained energy of s in B6 (rank 48) vs F3(s) success
    fig, ax = plt.subplots(figsize=(5.6, 4))
    for (i, j) in pairs:
        x = S[(S.src == i) & (S.tgt == j) & (S.cond == "F3") & (S.input == "s") & (S.basis == "B6_path|G") & (S.alpha == 1.0)
              & (S.scope == "pooled") & (S["rank"] == "48")]
        if len(x):
            r = x.iloc[0]
            ax.plot(100 * r.frac_s_in, 100 * r["mean"], "s", color=SLOTS[1], ms=6, mec="white", mew=0.6)
            ax.annotate(f"Qwen L{i}→L{j}", (100 * r.frac_s_in, 100 * r["mean"]), fontsize=6.5, color=INK2, xytext=(4, 2), textcoords="offset points")
    T = None
    p = outdir(setname) / "basis_ablation.csv"
    if p.exists():
        T = pd.read_csv(p, dtype={"rank": str})
        for (i, j) in [(1, 3), (3, 1)]:
            x = T[(T.basis == "B6_path") & (T.cfg == "W") & (T["rank"] == "48") & (T.cond == "F3") & (T.input == "s") & (T.pair == f"{i}->{j}")
                  & T.scope.isin(PRIMARY)]
            for _, r in x.iterrows():
                ax.plot(100 * r.frac_s_in, 100 * r["mean"], "o", color=SLOTS[0], ms=6, mec="white", mew=0.6)
                ax.annotate(f"Ouro {r.scope} L{i}→L{j}", (100 * r.frac_s_in, 100 * r["mean"]), fontsize=6.5, color=INK2, xytext=(4, -9),
                            textcoords="offset points")
    ax.plot([], [], "o", color=SLOTS[0], label="Ouro-1.4B (loops, Stage 26)")
    ax.plot([], [], "s", color=SLOTS[1], label="Qwen2.5-1.5B (layers, Stage 29; pooled domains)")
    ax.set_xlabel("energy of s retained in the B6 path basis, rank 48 (%)")
    ax.set_ylabel("F3(s) success (%)")
    ax.set_xlim(0, 40)
    ax.set_ylim(40, 102)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    ax.set_title("Functional subspace: retained energy vs sufficiency", loc="left")
    fig.tight_layout()
    save(fig, F / "dense_vs_looped_energy")


# ============================================================================= main
STAGES = {"s26": s26, "s27": s27, "s28": s28, "s29": s29}


def main():
    setname = sys.argv[1]
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    for k, f in STAGES.items():
        if which in (k, "all"):
            f(setname)


if __name__ == "__main__":
    main()
