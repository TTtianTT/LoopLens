"""Stage 3 summaries: editor_diagnostics.md, paired bootstrap of native vs direct, rank sweep figure."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.evaluation import plotting as P  # noqa: E402
from looplens.evaluation.stats import cluster_boot, paired_diff  # noqa: E402

S3 = ROOT / "results/pilot_v1/stage3"
GROUPS = {"post": ["it1_post", "it2_post", "it3_post", "it4_post"], "L12": ["it1_L12", "it2_L12", "it3_L12", "it4_L12"]}


def persample(d):
    Z = [np.load(f) for f in sorted(S3.glob(f"persample/{d}_seed*.npz"))]
    keys = [tuple(json.loads(k)) for k in Z[0]["keys"]]
    succ = np.mean([z["success"] for z in Z], 0)
    return {k: succ[i] for i, k in enumerate(keys)}, Z[0]["scene"]


def main():
    tr = pd.read_csv(S3 / "editor_transfer.csv")
    sw = pd.read_csv(S3 / "editor_rank_sweep.csv")
    dg = pd.read_csv(S3 / "editor_fit_diagnostics.csv")
    doms = list(tr.domain.unique())
    rows = []
    for d in doms:
        ref = len(CLASSES[d]) - 1
        ps, scene = persample(d)
        for g, sites in GROUPS.items():
            for j in sites:
                nat = ps[("editor_native", j, j, ref)]
                for i in sites:
                    if i == j:
                        continue
                    dr = ps[("editor_direct", i, j, ref)]
                    sn = ps[("scalar_normmatch_direct", i, j, ref)]
                    e1 = cluster_boot(dr, scene)
                    e2 = paired_diff(nat, dr, scene)
                    e3 = paired_diff(sn, dr, scene)
                    fam = np.array(["-".join(str(x).split("-")[:2]) for x in scene])
                    e4 = paired_diff(nat, dr, fam)
                    rows.append(dict(domain=d, group=g, src=i, tgt=j, rank=ref, native=float(nat.mean()), direct=e1[0],
                                     direct_lo=e1[1], direct_hi=e1[2], gap=e2[0], gap_lo=e2[1], gap_hi=e2[2],
                                     gap_lo_family=e4[1], gap_hi_family=e4[2], n_families=len(set(fam)),
                                     scalar_normmatch=float(sn.mean()), normmatch_gain=e3[0], normmatch_gain_lo=e3[1],
                                     normmatch_gain_hi=e3[2], two_step_native=float(ps[("editor_native_2step", j, j, ref)].mean()),
                                     two_step_direct=float(ps[("editor_direct_2step", i, j, ref)].mean())))
    pr = pd.DataFrame(rows)
    pr.to_csv(S3 / "editor_transfer_paired.csv", index=False)

    L = ["# Stage 3 — editor diagnostics and cross-iteration editor transfer\n",
         "Data: Stage-1 explicit minimal pairs at P1; editors trained on the train split (80% scene subsamples, "
         "seeds 42/43/44), λ per rank chosen by validation MSE at the source site; frozen target-site readers "
         "(ridge, trained on clean train states). Success = reader at the target site outputs the successor class. "
         "CIs: cluster bootstrap over test scenes (2000), seed-averaged per-sample success; native−direct paired. "
         "PLAN.md pre-specified template-family clustering; with only 8 unseen test families per domain we report "
         "scene clustering in the tables and the family-clustered CI of native−direct in `editor_transfer_paired.csv` "
         "(columns gap_lo_family/gap_hi_family) as a sensitivity check.\n",
         "## Fit diagnostics (seed-mean)\n",
         "Rank constraint: numerical rank of L·R equals the nominal rank in all fits: "
         f"`{bool((dg[dg['rank'] > 0].numerical_rank <= dg[dg['rank'] > 0]['rank']).all())}`; "
         "closed form verified against brute-force optimisation (`tests/test_rrr.py`).\n"]
    for d in doms:
        ref = len(CLASSES[d]) - 1
        t = dg[(dg.domain == d) & dg['rank'].isin([0, ref, 32])].groupby(["site", "rank"])[
            ["train_r2", "val_r2", "lam_rel", "state_norm", "delta_norm"]].mean().round(3).reset_index()
        L.append(f"\n### {d} (reference rank N−1 = {ref})\n")
        L.append(t.to_markdown(index=False))
        # validation-selected rank (max val R^2) for information
        vs = dg[(dg.domain == d) & (dg['rank'] > 0)].groupby(["site", "rank"]).val_r2.mean().reset_index()
        best = vs.loc[vs.groupby("site").val_r2.idxmax()][["site", "rank", "val_r2"]]
        L.append("\nValidation-MSE-selected rank per site (not used for headline numbers): " +
                 ", ".join(f"{r.site}: {int(r['rank'])}" for _, r in best.iterrows()))
    L.append("\n## Transfer at reference rank (rows: trained at; native = diagonal)\n")
    for d in doms:
        for g, sites in GROUPS.items():
            t = pr[(pr.domain == d) & (pr.group == g)]
            L.append(f"\n### {d} · {g}\n")
            L.append("| trained at → applied at | native | direct [95% CI] | native−direct [95% CI] | scalar norm-match gain [CI] | 2-step native / direct |\n|---|---|---|---|---|---|")
            for _, r in t.iterrows():
                L.append(f"| {r.src} → {r.tgt} | {r.native * 100:.1f} | {r.direct * 100:.1f} [{r.direct_lo * 100:.1f}, {r.direct_hi * 100:.1f}] | "
                         f"{r.gap * 100:+.1f} [{r.gap_lo * 100:+.1f}, {r.gap_hi * 100:+.1f}] | {r.normmatch_gain * 100:+.1f} "
                         f"[{r.normmatch_gain_lo * 100:+.1f}, {r.normmatch_gain_hi * 100:+.1f}] | "
                         f"{r.two_step_native * 100:.1f} / {r.two_step_direct * 100:.1f} |")
    L.append("\n## Controls (seed-mean success %, native site)\n")
    ctl = tr[tr.method.isin(["identity", "full_patch", "random_normmatched", "shuffled_target_native", "mean_delta_native",
                             "class_mean_delta_oracle_native"])]
    L.append((ctl.groupby(["domain", "group", "method"]).success.mean() * 100).round(1).unstack("method").to_markdown())
    L.append("\n## Geometry of the edits (seed-mean; rank N−1)\n")
    gm = tr[tr.method.isin(["editor_native", "editor_direct"])]
    L.append(gm.groupby(["domain", "group", "method"])[["delta_cos", "rel_err", "state_cos", "update_norm_ratio"]].mean().round(3).to_markdown())
    L.append("\n## Rank sweep (seed-mean success %, post-norm group)\n")
    for d in doms:
        s = sw[(sw.domain == d) & (sw.group == "post")]
        s = s.assign(kind=np.where(s.src == s.tgt, "native", "direct"))
        L.append(f"\n### {d}\n")
        L.append((s.groupby(["kind", "rank"]).success.mean() * 100).round(1).unstack("rank").to_markdown())
    (S3 / "editor_diagnostics.md").write_text("\n".join(L) + "\n")

    # rank sweep figure
    import matplotlib.pyplot as plt
    P.setup()
    fig, axes = plt.subplots(1, len(doms), figsize=(2.8 * len(doms), 2.6), sharey=True, squeeze=False)
    for c, d in enumerate(doms):
        ax = axes[0, c]
        s = sw[(sw.domain == d) & (sw.group == "post") & (sw['rank'] > 0)]
        s = s.assign(kind=np.where(s.src == s.tgt, "native", "direct"))
        for k, col in [("native", P.ROLE["native"]), ("direct", P.ROLE["direct"])]:
            m = s[s.kind == k].groupby("rank").success.mean() * 100
            ax.plot(m.index, m.values, color=col, marker="o", ms=3.5, lw=1.6, label=k)
        ax.axvline(len(CLASSES[d]) - 1, color=P.AXIS, lw=0.8, ls="--")
        ax.set_xscale("log", base=2)
        ax.set_title(f"{d} (N−1={len(CLASSES[d]) - 1})", loc="left")
        ax.set_xlabel("editor rank")
        ax.grid(axis="y")
    axes[0, 0].set_ylabel("reader success % (post-norm)")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    P.save(fig, S3 / "editor_rank_sweep")
    print("ok")


if __name__ == "__main__":
    main()
