"""Pilot v3 prep (CPU only; editor-train worlds 0-191 and WikiText align-train docs; no test/confirm data touched).

Per domain and edit site (codebook T2 query token):
  * training semantic deltas d = h(succ c) - h(c) (fit worlds, valid pairs):
      - centred deltas Zc (for covariance-matched directions J, Stage 14/15);
      - uncentred PCA subspace (90% energy, cap 64) for semantic-subspace directions K;
  * kappa (primary): cross-fitted (5 world folds) median norm ratio |d| / |pred| of the v1 rank N-1 editor;
    kappa_ls: cross-fitted least-squares slope sum<pred,d>/sum|pred|^2 (reported; ~1.00 in every site);
  * unlabeled in-task query-state norms and native-editor delta norms (fit worlds, no labels) -> S5t, S6.
WikiText (task-independent, align-train docs 0-1199, 16 positions >= 8 per doc): per-site mean, RMS, centred RMS,
per-token norms -> S1, S2, S4 means, S5.
Outputs: cache/pilot_v3/prep_{domain}.pt, cache/pilot_v3/wikitext_stats.pt, results/pilot_v3/prep/scalars.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.load import SITES  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.editors.rrr import RRRSolver  # noqa: E402
from looplens.v2.core import EDIT_SITES, GROUPS, editor_delta  # noqa: E402
from looplens.v3.controls import pca_subspace  # noqa: E402

torch.set_num_threads(16)
CACHE = ROOT / "cache/pilot_v3"
OUT = ROOT / "results/pilot_v3/prep"
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
LOOPS = (1, 2, 3, 4)


def wikitext():
    p = CACHE / "wikitext_stats.pt"
    if p.exists():
        return torch.load(p, weights_only=False)
    S = np.load(ROOT / "cache/stage6/wikitext_states.npy", mmap_mode="r")
    out = {"docs": "align-train 0-1199", "n_tokens": 1200 * S.shape[2], "sites": {}}
    for s in EDIT_SITES:
        H = np.asarray(S[SITES.index(s), :1200], np.float64).reshape(-1, S.shape[-1])
        mu = H.mean(0)
        out["sites"][s] = {"mu": mu, "rms": float(np.sqrt((H ** 2).sum(1).mean())),
                           "crms": float(np.sqrt(((H - mu) ** 2).sum(1).mean())),
                           "tok_norm": np.linalg.norm(H, axis=1)}
        print("wiki", s, round(out["sites"][s]["rms"], 3), round(out["sites"][s]["crms"], 3), flush=True)
    torch.save(out, p)
    return out


def main():
    t0 = time.time()
    W = wikitext()
    scal = {"wikitext": {}, "domains": {}}
    for g, ss in GROUPS.items():
        for i in LOOPS:
            for j in LOOPS:
                if i == j:
                    continue
                a, b = W["sites"][ss[i - 1]], W["sites"][ss[j - 1]]
                scal["wikitext"][f"{g}|{i}|{j}"] = {"S1": b["rms"] / a["rms"], "S2": b["crms"] / a["crms"],
                                                     "S5": float(np.median(b["tok_norm"] / a["tok_norm"]))}
    for d in sys.argv[1:] or ["weekday", "month", "symbol"]:
        C = len(CLASSES[d])
        r = C - 1
        meta = json.loads((ROOT / f"cache/stage4/edtrain_{d}_items.json").read_text())["items"]
        S = np.load(ROOT / f"cache/stage4/edtrain_{d}_states.npy", mmap_mode="r")
        fit = torch.load(ROOT / f"cache/stage4/fit_{d}.pt", weights_only=False)
        wid = np.array([int(m["world_id"].split("-")[-1]) for m in meta])
        key = {(m["world_id"], m["query"]): i for i, m in enumerate(meta)}
        part = np.array([key[(m["world_id"], m["target"])] for m in meta])
        valid = np.array([meta[i]["qpos"] == meta[part[i]]["qpos"] for i in range(len(meta))])
        fi = np.where((wid < 192) & valid)[0]
        fall = np.where(wid < 192)[0]
        out = {"domain": d, "sites": {}, "n_fit_pairs": int(len(fi))}
        ds = {"kappa": {}, "kappa_ls": {}, "kappa_insample": {}, "pca_k": {}, "S5t": {}, "S6": {}}
        hn, dn = {}, {}
        for s in EDIT_SITES:
            X = np.asarray(S[SITES.index(s), :, 0], np.float64)
            D = X[part[fi]] - X[fi]
            Zc = D - D.mean(0)
            P, k, e = pca_subspace(D, 0.9, 64)
            ed = fit["editors"][s][r]
            # cross-fitted shrinkage slope (5 world folds)
            fold = wid[fi] % 5
            num = den = 0.0
            ratios = []
            for f in range(5):
                tr, te = fi[fold != f], fi[fold == f]
                e_f = RRRSolver(X[tr], X[part[tr]]).fit(ed["lam_rel"], [r])[r]
                pr = e_f.delta(X[te])
                dd = X[part[te]] - X[te]
                num += float((pr * dd).sum())
                den += float((pr * pr).sum())
                ratios.append(np.linalg.norm(dd, axis=1) / np.linalg.norm(pr, axis=1))
            pr_all = editor_delta(ed, X[fi])
            ds["kappa_ls"][s] = num / den
            ds["kappa"][s] = float(np.median(np.concatenate(ratios)))  # norm-ratio de-shrinkage (primary)
            ds["kappa_insample"][s] = float((pr_all * D).sum() / (pr_all * pr_all).sum())
            ds["pca_k"][s] = {"k": k, "energy_at_k": float(e[k - 1]), "energy_64": float(e[min(63, len(e) - 1)])}
            out["sites"][s] = {"Zc": Zc.astype(np.float32), "P": P, "k": k, "mean_delta": D.mean(0)}
            hn[s] = np.linalg.norm(X[fall], axis=1)
            dn[s] = np.linalg.norm(editor_delta(ed, X[fall]), axis=1)
            print(d, s, "k", k, "kappa_norm", round(ds["kappa"][s], 3), "kappa_ls", round(ds["kappa_ls"][s], 3), "in-sample", round(ds["kappa_insample"][s], 3),
                  f"{time.time() - t0:.0f}s", flush=True)
        for g, ss in GROUPS.items():
            for i in LOOPS:
                for j in LOOPS:
                    if i != j:
                        ds["S5t"][f"{g}|{i}|{j}"] = float(np.median(hn[ss[j - 1]] / hn[ss[i - 1]]))
                        ds["S6"][f"{g}|{i}|{j}"] = float(np.median(dn[ss[j - 1]] / dn[ss[i - 1]]))
        out["scalars"] = ds
        torch.save(out, CACHE / f"prep_{d}.pt")
        scal["domains"][d] = ds
    (OUT / "scalars.json").write_text(json.dumps(scal, indent=1))
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
