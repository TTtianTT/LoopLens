"""Stage 4 (causal codebook) summaries with world-cluster bootstrap, failure-mode decomposition,
edit-survival traces (Fig. 5), and Stage 3+4 editor-transfer heatmaps (Fig. 2)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.evaluation import plotting as P  # noqa: E402
from looplens.evaluation.stats import cluster_boot, paired_diff  # noqa: E402

S4 = ROOT / "results/pilot_v1/stage4"
S3 = ROOT / "results/pilot_v1/stage3"
POST = ["it1_post", "it2_post", "it3_post", "it4_post"]
L12 = ["it1_L12", "it2_L12", "it3_L12", "it4_L12"]
ORDER20 = [f"it{t}_{s}" for t in (1, 2, 3, 4) for s in ("L06", "L12", "L18", "L24", "post")]
DOMS = [d for d in ["weekday", "month", "symbol", "integer"] if (S4 / f"runs_{d}.parquet").exists()]


def summarise(df, d):
    out = []
    clean = df[df.condition == "clean_original"]
    cf = df[df.condition == "clean_counterfactual"]
    out.append(dict(domain=d, condition="clean_original", site="-", src_site="-", n=len(clean),
                    success=float(clean.retain_source.mean()), note="clean source accuracy (pred = own code)"))
    out.append(dict(domain=d, condition="clean_counterfactual", site="-", src_site="-", n=len(cf),
                    success=float(cf.success.mean()), note="clean counterfactual accuracy (partner prompt -> target code)"))
    out.append(dict(domain=d, condition="eligible_coverage", site="-", src_site="-", n=len(clean),
                    success=float(clean.eligible.mean())))
    e = df[df.site.notna() & (df.condition != "suffix_multipos_patch")]
    e = e.assign(success=e.success.astype(bool), local_decode_target=e.local_decode_target.astype(bool))
    for (c, s, src), g in e.groupby(["condition", "site", "src_site"]):
        est, lo, hi = cluster_boot(g.success.values.astype(float), g.world.values)
        ge = g[g.eligible]
        out.append(dict(domain=d, condition=c, site=s, src_site=src, n=len(g), success=est, lo=lo, hi=hi,
                        success_eligible=float(ge.success.mean()) if len(ge) else np.nan,
                        retain_source=float(g.retain_source.mean()), unrelated=float(g.unrelated.mean()),
                        target_prob_change=float(g.target_prob_change.mean()), margin_change=float(g.margin_change.mean()),
                        local_decode_target=float(g.local_decode_target.mean()) if "local_decode_target" in g else np.nan,
                        local_ok_causal_fail=float((g.local_decode_target & ~g.success).mean()) if "local_decode_target" in g else np.nan,
                        local_fail=float((~g.local_decode_target).mean()) if "local_decode_target" in g else np.nan,
                        delta_norm=float(g.delta_norm.mean()), delta_cos=float(g.delta_cos.mean())))
    ms = df[df.condition == "suffix_multipos_patch"]
    for s, g in ms.groupby("site"):
        out.append(dict(domain=d, condition="suffix_multipos_patch", site=s, src_site=s, n=len(g), success=float(g.success.mean()),
                        note=f"max |logit diff| vs clean counterfactual = {g.max_abs_logit_diff_vs_counterfactual.max():.3g}"))
    return pd.DataFrame(out)


def paired_native_direct(df, d):
    e = df[df.site.notna()]
    rows = []
    for s, g in e.groupby("site"):
        nat = g[g.condition == "native"].set_index(["world", "query"]).success.astype(float)
        for c in [c for c in g.condition.unique() if c.startswith("direct_")]:
            dr = g[g.condition == c].set_index(["world", "query"]).success.astype(float)
            j = nat.index.intersection(dr.index)
            est, lo, hi = paired_diff(nat.loc[j].values, dr.loc[j].values, [w for w, _ in j])
            rows.append(dict(domain=d, site=s, src_site=c[len("direct_"):], native=nat.loc[j].mean(), direct=dr.loc[j].mean(),
                             native_minus_direct=est, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def survival(d):
    meta = pd.read_parquet(S4 / f"survival_meta_{d}.parquet")
    Z = np.load(ROOT / f"cache/stage4/survival_scores_{d}.npz")
    rows = []
    q, t = meta.query_idx.values, meta.target_idx.values
    ar = np.arange(len(meta))
    for s in ORDER20:
        for pk in ("qpos", "last"):
            sc = Z[f"{s}|{pk}"]
            margin = sc[ar, t] - sc[ar, q]
            dec_t = sc.argmax(1) == t
            dec_s = sc.argmax(1) == q
            tmp = meta.assign(margin=margin, dec_target=dec_t, dec_source=dec_s)
            tmp["cond"] = tmp.condition.where(~tmp.condition.str.startswith("direct_"), "direct")
            for (c, es), g in tmp.groupby(["cond", tmp.site.fillna("-")]):
                rows.append(dict(domain=d, condition=c, edit_site=es, readout_site=s, position=pk, n=len(g),
                                 margin=float(g.margin.mean()), target_decoded=float(g.dec_target.mean()),
                                 source_decoded=float(g.dec_source.mean())))
    return pd.DataFrame(rows)


def fig2(s4, s3):
    import matplotlib.pyplot as plt
    P.setup()
    doms = [d for d in ["weekday", "month"] if d in s4.domain.unique()]
    fig, axes = plt.subplots(len(doms), 4, figsize=(11, 2.9 * len(doms)), squeeze=False)
    for r, d in enumerate(doms):
        ref = len(CLASSES[d]) - 1
        for c, (grp, src) in enumerate([(POST, "s3"), (L12, "s3"), (POST, "s4"), (L12, "s4")]):
            ax = axes[r, c]
            if src == "s4":
                t = s4[(s4.domain == d) & (s4.condition.isin(["native"]) | s4.condition.str.startswith("direct_")) & s4.site.isin(grp)]
                M = t.pivot_table(index="src_site", columns="site", values="success").reindex(index=grp, columns=grp).values * 100
                title = f"{d} · causal success (codebook)"
            else:
                t = s3[(s3.domain == d) & (s3.method.str.startswith("editor")) & (s3["rank"] == ref) & s3.tgt.isin(grp)]
                M = t.pivot_table(index="src", columns="tgt", values="success").reindex(index=grp, columns=grp).values * 100
                title = f"{d} · reader decodability"
            P.heatmap(ax, M, grp, grp, title=title, xlabel="applied at", ylabel="editor trained at" if c == 0 else "")
    fig.suptitle("Fig. 2  Cross-iteration editor transfer, rank N−1 (diagonal = native). Left: Stage-1 sentences, frozen target-site reader. Right: causal codebook success; L4 post = terminal control (no downstream layers).", x=0.01, ha="left", fontsize=8)
    fig.tight_layout()
    P.save(fig, ROOT / "figures/fig2_editor_transfer_heatmaps")
    import shutil
    for ext in ("pdf", "png"):
        shutil.copy(ROOT / f"figures/fig2_editor_transfer_heatmaps.{ext}", S3 / f"editor_transfer_heatmaps.{ext}")


def fig5(sv):
    import matplotlib.pyplot as plt
    P.setup()
    doms = [d for d in ["weekday", "month"] if d in sv.domain.unique()]
    edits = ["it1_post", "it2_post", "it3_post"]
    fig, axes = plt.subplots(2 * len(doms), 3, figsize=(11, 3.0 * 2 * len(doms)), squeeze=False, sharey=True)
    style = {"native": (P.ROLE["native"], "-", "native editor"), "direct": (P.ROLE["direct"], "-", "direct transfer (mean of sources)"),
             "full_patch": (P.ROLE["full_patch"], "-", "full-state patch"), "random": (P.CONTROL, "--", "random (norm-matched)"),
             "clean_original": ("#191919", ":", "clean (no edit)")}
    x = np.arange(len(ORDER20))
    for r, d in enumerate(doms):
        for pi, pk in enumerate(["qpos", "last"]):
            for c, es in enumerate(edits):
                ax = axes[2 * r + pi, c]
                for cond, (col, ls, lab) in style.items():
                    g = sv[(sv.domain == d) & (sv.position == pk) & (sv.condition == cond) &
                           (sv.edit_site == (es if cond != "clean_original" else "-"))]
                    if g.empty:
                        continue
                    g = g.set_index("readout_site").reindex(ORDER20)
                    ax.plot(x, g.target_decoded.values * 100, color=col, ls=ls, lw=1.6, label=lab)
                ax.axvline(ORDER20.index(es), color=P.AXIS, lw=0.8)
                ax.set_xticks(x[4::5], [f"L{t} post" for t in (1, 2, 3, 4)])
                ax.set_ylim(-3, 103)
                ax.grid(axis="y")
                ax.set_title(f"{d} · edit at {P.LOOP_LABEL[es]} · reader at {'query token' if pk == 'qpos' else 'final token'}", loc="left")
                if c == 0:
                    ax.set_ylabel("% decoding the TARGET class")
    axes[0, 2].legend(frameon=False, loc="center left", fontsize=6.5)
    fig.suptitle("Fig. 5  Edit survival across subsequent iterations (in-format linear readers at every site; 100 test worlds)",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    P.save(fig, ROOT / "figures/fig5_edit_survival")


def main():
    S, PD, SV = [], [], []
    for d in DOMS:
        df = pd.read_parquet(S4 / f"runs_{d}.parquet")
        S.append(summarise(df, d))
        PD.append(paired_native_direct(df, d))
        if (S4 / f"survival_meta_{d}.parquet").exists():
            SV.append(survival(d))
    s4 = pd.concat(S); s4.to_csv(S4 / "causal_summary.csv", index=False)
    pdd = pd.concat(PD); pdd.to_csv(S4 / "causal_native_vs_direct_paired.csv", index=False)
    sv = pd.concat(SV); sv.to_csv(S4 / "edit_survival.csv", index=False)
    s3 = pd.read_csv(S3 / "editor_transfer.csv").groupby(["domain", "group", "method", "src", "tgt", "rank"]).mean(numeric_only=True).reset_index()
    fig2(s4, s3)
    fig5(sv)
    print(s4[s4.condition.isin(["clean_original", "clean_counterfactual", "eligible_coverage", "suffix_multipos_patch"])])


if __name__ == "__main__":
    main()
