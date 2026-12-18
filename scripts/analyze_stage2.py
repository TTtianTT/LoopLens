"""Summaries, bootstrap CIs and Fig. 1 for Stage 2 (probe transfer)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.evaluation import plotting as P  # noqa: E402
from looplens.evaluation.stats import cluster_boot, fmt_ci  # noqa: E402

S2 = ROOT / "results/pilot_v1/stage2"
POST = ["it1_post", "it2_post", "it3_post", "it4_post"]
L12 = ["it1_L12", "it2_L12", "it3_L12", "it4_L12"]
DOMS = ["weekday", "month", "integer", "symbol"]


def main():
    df = pd.read_csv(S2 / "probe_transfer.csv")
    main_ = df[~df.calibration.str.startswith("control")]
    # ---- seed-mean matrix + bootstrap CI over test scenes (seed-averaged per-sample correctness)
    rows = []
    for (d, kind, pos, lab), _ in main_.groupby(["domain", "kind", "position", "label"]):
        files = sorted(S2.glob(f"persample/{d}_{kind}_{pos}_{lab}_seed*.npz"))
        Z = [np.load(f) for f in files]
        sites = list(Z[0]["sites"])
        scene = Z[0]["scene"]
        for pre in ["raw", "src_std", "tgt_ctr", "tgt_std", "l2"]:
            corr = np.mean([z[pre] for z in Z], 0)  # [S, S, N]
            for grp in (POST, L12):
                idx = [sites.index(s) for s in grp]
                sub = corr[np.ix_(idx, idx)]
                flat = sub.reshape(-1, sub.shape[-1]).T  # [N, 16]
                est, lo, hi = cluster_boot(flat, scene)
                # gap and asymmetry CIs
                gaps = np.stack([sub[j, j] - sub[i, j] for i in range(4) for j in range(4) if i != j], 1)
                gest, glo, ghi = cluster_boot(gaps, scene)
                k = 0
                for a, i in enumerate(grp):
                    for b, j in enumerate(grp):
                        rec = dict(domain=d, kind=kind, position=pos, label=lab, preproc=pre, src=i, tgt=j,
                                   acc=est[a * 4 + b], lo=lo[a * 4 + b], hi=hi[a * 4 + b],
                                   sd_over_seeds=float(np.std([z[pre][sites.index(i), sites.index(j)].mean() for z in Z])))
                        if a != b:
                            rec.update(gap=gest[k], gap_lo=glo[k], gap_hi=ghi[k],
                                       ratio=est[a * 4 + b] / est[b * 4 + b], distance=abs(a - b),
                                       asym=est[a * 4 + b] - est[b * 4 + a])
                            k += 1
                        rows.append(rec)
    summ = pd.DataFrame(rows)
    summ.to_csv(S2 / "probe_summary.csv", index=False)
    # ---- controls
    ctrl = df[df.calibration.str.startswith("control")]
    shuf = ctrl[ctrl.calibration == "control:shuffled-labels"].groupby(["domain", "kind", "position"]).acc.agg(["mean", "max"])
    maj = ctrl[ctrl.calibration == "control:majority"].groupby(["domain", "kind", "position"]).acc.mean()
    tmpl = pd.read_csv(S2 / "probe_template_control.csv")
    logi = pd.read_csv(S2 / "probe_logistic_check.csv")
    imp = pd.read_csv(S2 / "implicit_task_accuracy.csv")
    emb = df[(df.src == "emb") & (df.tgt == "emb") & (df.preproc == "raw") & (df.calibration == "direct")].groupby(
        ["domain", "kind", "position"]).acc.mean()

    # ---- markdown
    L = ["# Stage 2 — cross-iteration probe summary\n",
         "Ridge one-vs-rest probes; α chosen on the validation split at the *source* site; locked test split "
         "(unseen template families). Accuracy = mean over seeds 42/43/44 (80% training-scene subsamples); "
         "95% CI = cluster bootstrap over test scenes (2000 resamples) of seed-averaged per-sample correctness. "
         "A raw / B source-standardised / E L2 = **direct transfer**; C target-centring / D target-standardisation "
         "= **unlabelled target-loop calibration** (target training-set statistics, no labels).\n"]
    for d in DOMS:
        L.append(f"\n## {d}\n")
        for (kind, pos, lab) in [("explicit", "P1", "label_idx"), ("explicit", "P2", "label_idx"),
                                 ("implicit", "Plast", "label_idx"), ("implicit", "P1", "input_label_idx")]:
            s = summ[(summ.domain == d) & (summ.kind == kind) & (summ.position == pos) & (summ.label == lab)]
            if s.empty:
                continue
            L.append(f"\n**{kind} {pos}** (label={'answer' if lab == 'label_idx' and kind == 'implicit' else 'class'})\n")
            for pre in ["raw", "tgt_ctr"]:
                t = s[(s.preproc == pre) & s.src.isin(POST) & s.tgt.isin(POST)]
                M = t.pivot(index="src", columns="tgt", values="acc").loc[POST, POST] * 100
                L.append(f"\n{pre}: rows = trained at, cols = tested at (post-norm loops)\n")
                L.append("| | " + " | ".join(POST) + " |\n|---|" + "---|" * 4)
                for r in POST:
                    L.append(f"| {r} | " + " | ".join(f"{M.loc[r, c]:.1f}" for c in POST) + " |")
                off = t[t.src != t.tgt]
                L.append(f"\nwithin-loop mean {np.mean([M.loc[r, r] for r in POST]):.1f}; cross-loop mean {off.acc.mean() * 100:.1f}; "
                         f"max gap {off.gap.max() * 100:.1f} pp ({off.loc[off.gap.idxmax(), 'src']}→{off.loc[off.gap.idxmax(), 'tgt']}, "
                         f"CI {off.gap_lo[off.gap.idxmax()] * 100:.1f}–{off.gap_hi[off.gap.idxmax()] * 100:.1f}); "
                         f"mean gap by distance {off.groupby('distance').gap.mean().mul(100).round(1).to_dict()}; "
                         f"mean |asymmetry| {off.asym.abs().mean() * 100:.1f} pp")
            k = (d, kind, pos)
            L.append(f"\ncontrols: shuffled-label mean {shuf.loc[k, 'mean'] * 100:.1f}% (max {shuf.loc[k, 'max'] * 100:.1f}); "
                     f"majority {maj.loc[k] * 100:.1f}%; input-embedding probe {emb.loc[k] * 100:.1f}%")
    L.append("\n## Template generalisation control (same site, seed 42)\n")
    tp = tmpl.pivot_table(index=["domain", "kind", "position", "site"], columns="eval", values="acc").reset_index()
    tp = tp[tp.site.isin(["emb"] + POST)]
    L.append(tp.round(3).to_markdown(index=False))
    L.append("\n## Logistic-regression check (seed 42, post-norm, standardised; C on validation)\n")
    lg = logi.pivot_table(index=["domain", "position", "preproc", "src"], columns="tgt", values="acc").reset_index()
    L.append(lg.round(3).to_markdown(index=False))
    L.append("\n## Implicit task: model's own answer (final readout, argmax over class first-tokens)\n")
    L.append(imp.round(3).to_markdown(index=False))
    (S2 / "probe_summary.md").write_text("\n".join(L) + "\n")

    # ---- Fig 1: heatmaps (post-norm, raw / direct transfer), P1 and P2, 4 domains
    P.setup()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.4))
    for r, pos in enumerate(["P1", "P2"]):
        for c, d in enumerate(DOMS):
            t = summ[(summ.domain == d) & (summ.kind == "explicit") & (summ.position == pos) & (summ.preproc == "raw")
                     & summ.src.isin(POST) & summ.tgt.isin(POST)]
            M = t.pivot(index="src", columns="tgt", values="acc").loc[POST, POST].values * 100
            P.heatmap(axes[r, c], M, POST, POST, title=f"{d} · {pos} (chance {100 / {'weekday': 7, 'month': 12, 'integer': 20, 'symbol': 12}[d]:.0f}%)",
                      xlabel="tested at" if r == 1 else "", ylabel="probe trained at" if c == 0 else "")
    fig.suptitle("Fig. 1  Cross-iteration probe transfer (accuracy %, raw states, direct transfer, test templates unseen)",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    P.save(fig, ROOT / "figures/fig1_probe_transfer_heatmaps")
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.4))
    for r, pos in enumerate(["P1", "P2"]):
        for c, d in enumerate(DOMS):
            t = summ[(summ.domain == d) & (summ.kind == "explicit") & (summ.position == pos) & (summ.preproc == "tgt_ctr")
                     & summ.src.isin(POST) & summ.tgt.isin(POST)]
            M = t.pivot(index="src", columns="tgt", values="acc").loc[POST, POST].values * 100
            P.heatmap(axes[r, c], M, POST, POST, title=f"{d} · {pos}", xlabel="tested at" if r == 1 else "",
                      ylabel="probe trained at" if c == 0 else "")
    fig.suptitle("Probe transfer with unlabelled target-loop centring (C)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    P.save(fig, S2 / "probe_transfer_heatmaps_centered")
    # also the required filenames in the stage directory
    import shutil
    for ext in ("pdf", "png"):
        shutil.copy(ROOT / f"figures/fig1_probe_transfer_heatmaps.{ext}", S2 / f"probe_transfer_heatmaps.{ext}")
    print("ok")


if __name__ == "__main__":
    main()
