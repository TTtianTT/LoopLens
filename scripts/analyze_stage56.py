"""Stage 5 (geometry) and Stage 6 (alignment) summaries + Fig. 3 and Fig. 4."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.evaluation import plotting as P  # noqa: E402
from looplens.evaluation.stats import cluster_boot, paired_diff  # noqa: E402

S2, S3, S4, S5, S6 = (ROOT / f"results/pilot_v1/stage{k}" for k in (2, 3, 4, 5, 6))
POST = ["it1_post", "it2_post", "it3_post", "it4_post"]
L12 = ["it1_L12", "it2_L12", "it3_L12", "it4_L12"]
DOMS = ["weekday", "month", "integer", "symbol"]


def geometry():
    import matplotlib.pyplot as plt
    g = pd.read_csv(S5 / "geometry_metrics.csv")
    sm = pd.read_csv(S5 / "geometry_site_metrics.csv")
    probe = pd.read_csv(S2 / "probe_summary.csv")
    ed = pd.read_csv(S3 / "editor_transfer.csv").groupby(["domain", "group", "method", "src", "tgt", "rank"]).success.mean().reset_index()
    # join transfer outcomes to pairwise geometry (site_i = trained at, site_j = applied/tested at)
    rows = []
    for _, r in g[(g.position == "P1") & g.group.isin(["post", "L12"])].iterrows():
        ref = len(CLASSES[r.domain]) - 1
        pr = probe[(probe.domain == r.domain) & (probe.kind == "explicit") & (probe.position == "P1") & (probe.preproc == "raw")
                   & (probe.src == r.site_i) & (probe.tgt == r.site_j)]
        e = ed[(ed.domain == r.domain) & (ed.method == "editor_direct") & (ed["rank"] == ref) & (ed.src == r.site_i) & (ed.tgt == r.site_j)]
        en = ed[(ed.domain == r.domain) & (ed.method == "editor_native") & (ed["rank"] == ref) & (ed.tgt == r.site_j)]
        pn = probe[(probe.domain == r.domain) & (probe.kind == "explicit") & (probe.position == "P1") & (probe.preproc == "raw")
                   & (probe.src == r.site_j) & (probe.tgt == r.site_j)]
        rows.append(dict(r, probe_gap=float(pn.acc.iloc[0] - pr.acc.iloc[0]) if len(pr) else np.nan,
                         editor_gap=float(en.success.iloc[0] - e.success.iloc[0]) if len(e) else np.nan))
    J = pd.DataFrame(rows)
    J.to_csv(S5 / "geometry_vs_transfer.csv", index=False)
    cors = []
    for metric in ["cka", "centered_pair_cos", "mean_shift_rel", "B_angle_mean", "C_angle_mean", "procrustes_resid_full",
                   "procrustes_resid_delta", "B_cross_captured", "C_cross_captured"]:
        for out in ["probe_gap", "editor_gap"]:
            s = J[[metric, out]].dropna()
            rho, p = spearmanr(s[metric], s[out])
            cors.append(dict(metric=metric, outcome=out, spearman_rho=rho, n_pairs=len(s), nominal_p=p))
    C = pd.DataFrame(cors)
    C.to_csv(S5 / "geometry_transfer_correlations.csv", index=False)

    P.setup()
    # heatmaps: CKA (full), mean principal angle class-centroid subspace (B), edit subspace (C), P1 post
    fig, axes = plt.subplots(3, 4, figsize=(10.5, 7.6))
    for c, d in enumerate(DOMS):
        for r, (metric, lab, vmax) in enumerate([("cka", "linear CKA ×100\n(all states)", 1),
                                                 ("B_angle_mean", "mean principal angle (°)\nclass-centroid subspace", 90),
                                                 ("C_angle_mean", "mean principal angle (°)\nedit subspace", 90)]):
            t = g[(g.domain == d) & (g.position == "P1") & (g.group == "post")]
            M = t.pivot(index="site_i", columns="site_j", values=metric).reindex(index=POST, columns=POST).to_numpy(copy=True)
            if metric == "cka":
                np.fill_diagonal(M, 1.0)
            else:
                np.fill_diagonal(M, 0.0)
            P.heatmap(axes[r, c], M * (100 if metric == "cka" else 1), POST, POST, title=d,
                      vmin=0, vmax=100 if metric == "cka" else vmax, xlabel="", ylabel=lab if c == 0 else "")
    fig.suptitle("Fig. 4  Semantic subspace geometry across loops (P1, post-norm; CKA ×100; subspaces fitted on train)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    P.save(fig, ROOT / "figures/fig4_semantic_subspace_geometry")
    import shutil
    for ext in ("pdf", "png"):
        shutil.copy(ROOT / f"figures/fig4_semantic_subspace_geometry.{ext}", S5 / f"semantic_subspace_angles.{ext}")
    # geometry heatmaps for other metrics (centered cos, procrustes residual, mean shift)
    fig, axes = plt.subplots(3, 4, figsize=(10.5, 7.6))
    for c, d in enumerate(DOMS):
        for r, (metric, lab, vmax) in enumerate([("centered_pair_cos", "centred cosine ×100\n(same input)", 100),
                                                 ("procrustes_resid_full", "Procrustes residual ×100\n(test)", 100),
                                                 ("mean_shift_rel", "mean shift / mean norm\n×100", 100)]):
            t = g[(g.domain == d) & (g.position == "P1") & (g.group == "post")]
            M = t.pivot(index="site_i", columns="site_j", values=metric).reindex(index=POST, columns=POST).to_numpy(copy=True) * 100
            np.fill_diagonal(M, 100 if metric == "centered_pair_cos" else 0)
            P.heatmap(axes[r, c], M, POST, POST, title=d, vmin=0, vmax=vmax, xlabel="", ylabel=lab if c == 0 else "")
    fig.tight_layout()
    P.save(fig, S5 / "geometry_heatmaps")
    # singular spectra
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.6), sharey=True)
    for c, d in enumerate(DOMS):
        for k, s in enumerate(POST):
            row = sm[(sm.domain == d) & (sm.position == "P1") & (sm.site == s)].iloc[0]
            sp = np.array(json.loads(row.spectrum_top64))
            axes[c].plot(np.arange(1, len(sp) + 1), sp, color=P.SLOTS[k], lw=1.4, label=P.LOOP_LABEL[s])
        axes[c].set_yscale("log"); axes[c].set_xscale("log")
        axes[c].set_title(d, loc="left"); axes[c].set_xlabel("component")
        axes[c].grid(axis="y")
    axes[0].set_ylabel("variance fraction")
    axes[0].legend(frameon=False)
    fig.suptitle("Singular-value spectra of centred states (P1, post-norm, train split)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    P.save(fig, S5 / "singular_spectra")

    L = ["# Stage 5 — representation geometry across loops\n",
         "Same inputs and token positions compared across sites. Subspaces fitted on the train split, "
         "captured-variance checks on the test split. Correlations are descriptive only: 12 ordered site "
         "pairs per domain × group, strongly dependent, so nominal p-values are not inferential.\n",
         "Caveat: `procrustes_resid_full` is fitted on the Stage-1 train split (n ≈ 1,260–1,440 < d = 2048), so the "
         "orthogonal map is under-determined and over-fits; test residuals near or above 1 reflect this, not geometry. "
         "The well-posed estimate is the Stage-6 WikiText A4 map (n = 19,200), reported in `stage6/alignment_summary.md`. "
         "`mean_shift_rel` = ‖μ_i − μ_j‖ / mean‖h_j‖ (normalised by the column site, hence asymmetric).\n",
         "## Per-site metrics (P1)\n",
         sm[(sm.position == "P1") & sm.group.isin(["post", "L12", "L24pre"])][
             ["domain", "group", "site", "norm_mean", "norm_sd", "delta_norm_mean", "eff_rank", "participation_ratio",
              "semantic_var_frac", "B_test_centroid_var_captured", "C_test_delta_var_captured"]].round(3).to_markdown(index=False),
         "\n## Pairwise metrics, post-norm, P1 (site_i → site_j)\n",
         g[(g.position == "P1") & (g.group == "post")][
             ["domain", "site_i", "site_j", "mean_shift_rel", "pair_cos", "centered_pair_cos", "cka", "delta_pair_cos",
              "procrustes_resid_full", "procrustes_resid_delta", "A_angle_mean", "B_angle_mean", "B_angle_max", "C_angle_mean",
              "B_cross_captured", "C_cross_captured"]].round(3).to_markdown(index=False),
         "\n## Pairwise metrics, layer 12, P1\n",
         g[(g.position == "P1") & (g.group == "L12")][
             ["domain", "site_i", "site_j", "mean_shift_rel", "centered_pair_cos", "cka", "procrustes_resid_full",
              "B_angle_mean", "C_angle_mean", "C_cross_captured"]].round(3).to_markdown(index=False),
         "\n## Geometry vs transfer loss (Spearman over site pairs, P1, post+L12, all domains)\n",
         C.round(3).to_markdown(index=False)]
    (S5 / "geometry_summary.md").write_text("\n".join(L) + "\n")


def alignment():
    import matplotlib.pyplot as plt
    ev = pd.read_csv(S6 / "alignment_eval.csv")
    mp = pd.read_csv(S6 / "alignment_maps.csv")
    # select A6 rank per (src,tgt) by alignment-validation MSE
    lr = mp[mp.method.str.match(r"^A6_r\d+$")]
    best = lr.loc[lr.groupby(["group", "src_site", "tgt_site"]).val_rel_mse.idxmin()]
    # note: in alignment_eval, src_site = editor/probe site i, tgt_site = applied site j; maps were fitted j -> i
    keymap = {(r.group, r.tgt_site, r.src_site): r.method for _, r in best.iterrows()}
    ev["A6best"] = [m == keymap.get((g, i, j)) for m, g, i, j in zip(ev.method, ev.group, ev.src_site, ev.tgt_site)]
    sel = ev[~ev.method.str.match(r"^A6_r\d+$") | ev.A6best].copy()
    sel.loc[sel.A6best, "method"] = "A6best"
    agg = sel.groupby(["domain", "group", "method"])[["probe_aligned", "probe_direct", "probe_native", "roundtrip_reader_acc",
                                                       "edit_aligned", "edit_direct", "edit_native", "edit_normmatched_direct",
                                                       "aligned_delta_norm", "direct_delta_norm", "true_delta_norm",
                                                       "aligned_delta_cos", "direct_delta_cos", "aligned_rel_err",
                                                       "direct_rel_err"]].mean().reset_index()
    agg["recovery_edit_pooled"] = [(a - b) / (n - b) if n - b >= 0.05 else np.nan
                                   for a, b, n in zip(agg.edit_aligned, agg.edit_direct, agg.edit_native)]
    agg["recovery_probe_pooled"] = [(a - b) / (n - b) if n - b >= 0.05 else np.nan
                                    for a, b, n in zip(agg.probe_aligned, agg.probe_direct, agg.probe_native)]
    agg.to_csv(S6 / "alignment_summary.csv", index=False)
    # paired bootstrap (aligned A4 vs direct, A4 vs shuf_A4) pooled over site pairs, by scene
    boots = []
    for d in DOMS:
        f = S6 / f"alignment_persample_{d}.npz"
        if not f.exists():
            continue
        Z = np.load(f)
        keys = [tuple(json.loads(k)) for k in Z["keys"]]
        succ = {k: Z["success"][i].astype(float) for i, k in enumerate(keys)}
        scene = Z["scene"]
        for g in ["post", "L12"]:
            pairs = [(k[2], k[3]) for k in keys if k[1] == g and k[4] == "direct"]
            for m in ["A1", "A2", "A4", "A5", "shuf_A4", "shuf_A5"]:
                a = np.mean([succ[(d, g, i, j, m)] for i, j in pairs], 0)
                b = np.mean([succ[(d, g, i, j, "direct")] for i, j in pairs], 0)
                nat = np.mean([succ[(d, g, j, j, "native")] for i, j in pairs], 0)
                e = paired_diff(a, b, scene)
                boots.append(dict(domain=d, group=g, method=m, aligned=a.mean(), direct=b.mean(), native=nat.mean(),
                                  aligned_minus_direct=e[0], lo=e[1], hi=e[2]))
    B = pd.DataFrame(boots)
    B.to_csv(S6 / "alignment_paired_bootstrap.csv", index=False)
    L = ["# Stage 6 — task-independent alignment (WikiText-103, unlabeled)\n",
         "Maps fitted on 19,200 align-train token pairs (1,200 documents), hyper-parameters on 4,800 align-val pairs "
         "(300 documents), d = 2048 (n/d ≈ 9.4). No Weekday/Month/Integer/Symbol labels or edit supervision used. "
         "Delta transfer: h_new = h_j + B_lin(E_i(A(h_j)) − A(h_j)); B fitted independently (exact inverse for A4). "
         "Recovery = (aligned − direct)/(native − direct), NA if native − direct < 0.05 pp, not clipped.\n",
         "## Map quality on alignment-validation tokens (mean over ordered site pairs)\n",
         mp.groupby(["group", "method"])[["val_rel_mse", "cycle_err_val"]].mean().round(4).reset_index().to_markdown(index=False),
         "\n## Stage-1 evaluation (P1; mean over ordered site pairs; A6best = rank chosen by alignment-val MSE)\n",
         agg.round(3).to_markdown(index=False),
         "\n## Paired bootstrap: aligned − direct editing success (pooled over site pairs, cluster = test scene)\n",
         B.round(3).to_markdown(index=False)]
    if (S6 / "causal_summary.csv").exists():
        cs = pd.read_csv(S6 / "causal_summary.csv")
        L += ["\n## Causal codebook test (condition 8)\n", cs.round(3).to_markdown(index=False)]
    (S6 / "alignment_summary.md").write_text("\n".join(L) + "\n")
    return agg


def causal_alignment():
    """Merge Stage-6 causal runs with Stage-4 native/direct on identical items (paired by world)."""
    out = []
    for d in ["weekday", "month"]:
        f = S6 / f"causal_aligned_{d}.parquet"
        if not f.exists():
            continue
        al = pd.read_parquet(f)
        s4 = pd.read_parquet(S4 / f"runs_{d}.parquet")
        s4 = s4[s4.site.notna()]
        dr = s4[s4.condition.str.startswith("direct_")].copy()
        dr["src_site"] = dr.condition.str[len("direct_"):]
        nat = s4[s4.condition == "native"][["world", "query", "site", "success"]].rename(columns={"success": "native"})
        dr = dr[["world", "query", "site", "src_site", "success"]].rename(columns={"success": "direct"})
        for cond, g in al.groupby("condition"):
            m = g.merge(dr, on=["world", "query", "site", "src_site"]).merge(nat, on=["world", "query", "site"])
            mp = m[~m.site.str.startswith("it4")]  # loop-4 sites are terminal controls: never pooled with loops 1-3
            for grp, gg in mp.groupby(mp.site.str.endswith("post").map({True: "post", False: "L12"})):
                e = paired_diff(gg.success.astype(float).values, gg.direct.astype(float).values, gg.world.values)
                a, b, n = gg.success.mean(), gg.direct.mean(), gg.native.mean()
                out.append(dict(domain=d, group=grp, condition=cond, aligned=a, direct=b, native=n, aligned_minus_direct=e[0],
                                lo=e[1], hi=e[2], recovery=(a - b) / (n - b) if n - b >= 0.05 else np.nan,
                                local_decode=gg.local_decode_target.mean(), n_runs=len(gg)))
            for (s, src), gg in m.groupby(["site", "src_site"]):
                a, b, n = gg.success.mean(), gg.direct.mean(), gg.native.mean()
                out.append(dict(domain=d, group="pair", site=s, src_site=src, condition=cond, aligned=a, direct=b, native=n,
                                recovery=(a - b) / (n - b) if n - b >= 0.05 else np.nan, n_runs=len(gg)))
    C = pd.DataFrame(out)
    if len(C):
        C.to_csv(S6 / "causal_summary.csv", index=False)
    return C


def fig3(agg, C):
    """Bars coloured by ROLE (native / direct / aligned / control); method identity on the x axis."""
    import matplotlib.pyplot as plt
    P.setup()
    M = [("native", "native", P.ROLE["native"]), ("direct", "direct", P.ROLE["direct"]),
         ("A1 centre", "A1", P.ROLE["aligned"]), ("A2 scale", "A2", P.ROLE["aligned"]), ("A4 Procrustes", "A4", P.ROLE["aligned"]),
         ("A5 ridge", "A5", P.ROLE["aligned"]), ("A6 low-rank", "A6best", P.ROLE["aligned"]),
         ("norm-matched direct", "nm", P.CONTROL), ("shuffled-pair A4", "shuf", P.CONTROL)]
    panels = [("Stage-1 sentences · reader", d, g) for d in ["weekday", "month"] for g in ["post", "L12"]]
    if len(C):
        panels += [("codebook · causal", d, g) for d in ["weekday", "month"] for g in ["post", "L12"]]
    ncol = 4
    nrow = (len(panels) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 3.1 * nrow), squeeze=False, sharey=True)
    for k, (src, d, grp) in enumerate(panels):
        ax = axes[k // ncol, k % ncol]
        if src.startswith("Stage-1"):
            a = agg[(agg.domain == d) & (agg.group == grp)].set_index("method")
            if a.empty:
                ax.set_axis_off(); continue
            vals = [a.loc["A4", "edit_native"], a.loc["A4", "edit_direct"]] + [a.loc[m, "edit_aligned"] for m in ["A1", "A2", "A4", "A5", "A6best"]] + \
                   [a.loc["A4", "edit_normmatched_direct"], a.loc["shuf_A4", "edit_aligned"]]
        else:
            c = C[(C.domain == d) & (C.group == grp)].set_index("condition")
            if c.empty:
                ax.text(0.5, 0.5, "NOT RUN", ha="center", va="center", transform=ax.transAxes, color=P.INK2); ax.set_axis_off(); continue
            vals = [c.loc["aligned_A4", "native"], c.loc["aligned_A4", "direct"]] + \
                   [c.loc["aligned_" + m, "aligned"] for m in ["A1", "A2", "A4", "A5", "A6best"]] + \
                   [c.loc["normmatched_direct_A4", "aligned"], c.loc["aligned_shuf_A4", "aligned"]]
        x = np.arange(len(vals))
        ax.bar(x, np.array(vals) * 100, color=[m[2] for m in M], width=0.72, edgecolor="white", linewidth=1)
        for xi, v in zip(x, vals):
            ax.text(xi, v * 100 + 1.5, f"{v * 100:.0f}", ha="center", va="bottom", fontsize=6.5, color=P.INK)
        ax.axhline(vals[1] * 100, color=P.ROLE["direct"], lw=0.8, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in M], rotation=60, ha="right", fontsize=6.5)
        ax.set_ylim(0, 112)
        ax.grid(axis="y")
        ax.set_title(f"{src}\n{d} · {'post-norm' if grp == 'post' else 'layer 12'} (loops 1–3 pooled)" if src.startswith("code")
                     else f"{src}\n{d} · {'post-norm' if grp == 'post' else 'layer 12'}", loc="left", fontsize=7.5)
    for r in range(nrow):
        axes[r, 0].set_ylabel("edit success %")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=P.ROLE["native"], label="native editor"), Patch(color=P.ROLE["direct"], label="direct transfer"),
                        Patch(color=P.ROLE["aligned"], label="WikiText-aligned transfer"), Patch(color=P.CONTROL, label="control")],
               loc="lower center", ncol=4, frameon=False, fontsize=7.5)
    fig.suptitle("Fig. 3  Native vs direct vs task-independent aligned editing (rank N−1; cross-loop pairs pooled; dotted = direct)",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    P.save(fig, ROOT / "figures/fig3_native_direct_aligned")
    import shutil
    for ext in ("pdf", "png"):
        shutil.copy(ROOT / f"figures/fig3_native_direct_aligned.{ext}", S6 / f"native_direct_aligned.{ext}")


def main():
    if (S5 / "geometry_metrics.csv").exists():
        geometry()
    C = causal_alignment()
    agg = alignment()
    fig3(agg, C)
    print("ok")


if __name__ == "__main__":
    main()
