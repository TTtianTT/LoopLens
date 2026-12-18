"""Stage 2: cross-iteration linear probes (CPU).

For every domain x {explicit, implicit} x position {P1, P2} x seed {42,43,44}:
  train a ridge probe at each of 21 sites (input embedding + 20), select alpha on the
  validation split of the SAME site, evaluate on the locked test split at every site
  under preprocessing A-E. Seeds = 80% training-scene subsamples (only randomness source;
  inference and closed-form ridge are deterministic).
Controls: shuffled labels, majority baseline, seen-template held-out-scene split,
input-embedding site, logistic regression (post-norm sites, seed 42).
Outputs: results/pilot_v1/stage2/probe_transfer.csv (+ per-sample correctness npz).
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
from looplens.data.load import POST, SITES, DomainData  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.probes.ridge import (CALIBRATION, FIT_KIND, PREPROCS, RidgeOVR, fit_transform,  # noqa: E402
                                   macro_f1, stats, test_transform)

torch.set_num_threads(16)
OUT = ROOT / "results/pilot_v1/stage2"
(OUT / "persample").mkdir(parents=True, exist_ok=True)
SEEDS = [42, 43, 44]
DOMAINS = sys.argv[1:] or ["weekday", "month", "integer", "symbol"]


def subsample_scenes(dd, idx, seed, frac=0.8):
    scenes = sorted({dd.rows[i]["scene_id"] for i in idx})
    rng = np.random.default_rng(seed)
    keep = set(rng.choice(scenes, size=int(round(frac * len(scenes))), replace=False))
    return np.array([i for i in idx if dd.rows[i]["scene_id"] in keep])


def run_config(dd, kind, pos, label_key, tag):
    tr_all, va, te = (dd.idx(kind, s) for s in ("train", "val", "test"))
    C = len(CLASSES[dd.domain])
    yv, yt = dd.labels(va, label_key), dd.labels(te, label_key)
    recs = []
    # cache test/val/train-stat matrices per site
    Xte = {s: dd.X(s, te, pos) for s in SITES}
    Xva = {s: dd.X(s, va, pos) for s in SITES}
    for seed in SEEDS:
        tr = subsample_scenes(dd, tr_all, seed)
        ytr = dd.labels(tr, label_key)
        Xtr = {s: dd.X(s, tr, pos) for s in SITES}
        st = {s: stats(Xtr[s]) for s in SITES}  # unlabeled train statistics per site
        correct = {pre: np.zeros((len(SITES), len(SITES), len(te)), bool) for pre in PREPROCS}
        for si, s in enumerate(SITES):
            fits = {}
            for fk in ("raw", "std", "l2"):
                Xf = fit_transform(fk, Xtr[s], *st[s])
                vf = fit_transform(fk, Xva[s], *st[s])
                fits[fk] = RidgeOVR(Xf, ytr, C).select(vf, yv)
            for pre in PREPROCS:
                m = fits[FIT_KIND[pre]]
                for ti, t in enumerate(SITES):
                    p = m.predict(test_transform(pre, Xte[t], st[s], st[t]))
                    correct[pre][si, ti] = p == yt
                    recs.append(dict(domain=dd.domain, kind=kind, position=tag, label=label_key, preproc=pre,
                                     calibration=CALIBRATION[pre], src=s, tgt=t, seed=seed,
                                     acc=float((p == yt).mean()), macro_f1=macro_f1(yt, p, C),
                                     alpha_rel=m.alpha, val_acc_src=m.val_acc, n_train=len(tr), n_test=len(te)))
            # shuffled-label control (within site, raw)
            rng = np.random.default_rng(seed + 1000)
            ysh = rng.permutation(ytr)
            msh = RidgeOVR(Xtr[s], ysh, C).select(Xva[s], rng.permutation(yv))
            p = msh.predict(Xte[s])
            recs.append(dict(domain=dd.domain, kind=kind, position=tag, label=label_key, preproc="raw",
                             calibration="control:shuffled-labels", src=s, tgt=s, seed=seed,
                             acc=float((p == yt).mean()), macro_f1=macro_f1(yt, p, C), alpha_rel=msh.alpha,
                             n_train=len(tr), n_test=len(te)))
        np.savez_compressed(OUT / "persample" / f"{dd.domain}_{kind}_{tag}_{label_key}_seed{seed}.npz",
                            sample_ids=np.array(dd.field(te, "sample_id")),
                            scene=np.array(dd.field(te, "scene_id")),
                            family=np.array(dd.field(te, "template_family")),
                            sites=np.array(SITES), **{pre: correct[pre] for pre in PREPROCS})
    # majority baseline
    maj = np.bincount(dd.labels(tr_all, label_key), minlength=C).argmax()
    recs.append(dict(domain=dd.domain, kind=kind, position=tag, label=label_key, preproc="none",
                     calibration="control:majority", src="-", tgt="-", seed=-1, acc=float((yt == maj).mean()),
                     macro_f1=macro_f1(yt, np.full_like(yt, maj), C), n_test=len(te)))
    return recs


def seen_template_control(dd, kind, pos, label_key, tag):
    """Same-site probe: train on 80% of scenes of TRAIN families, test on held-out scenes of the
    same families (seen templates) vs the locked test families (unseen templates)."""
    tr_all, va, te = (dd.idx(kind, s) for s in ("train", "val", "test"))
    C = len(CLASSES[dd.domain])
    tr = subsample_scenes(dd, tr_all, 42)
    held = np.setdiff1d(tr_all, tr)
    recs = []
    for s in ["emb"] + POST + ["it1_L12", "it2_L12", "it3_L12", "it4_L12"]:
        m = RidgeOVR(dd.X(s, tr, pos), dd.labels(tr, label_key), C).select(dd.X(s, va, pos), dd.labels(va, label_key))
        for name, idx in [("seen-template-heldout-scenes", held), ("unseen-template-test", te)]:
            p = m.predict(dd.X(s, idx, pos))
            recs.append(dict(domain=dd.domain, kind=kind, position=tag, label=label_key, site=s, eval=name,
                             acc=float((p == dd.labels(idx, label_key)).mean()), n=len(idx)))
    return recs


def logistic_check(dd, kind, pos, label_key, tag):
    from sklearn.linear_model import LogisticRegression
    tr, va, te = (dd.idx(kind, s) for s in ("train", "val", "test"))
    tr = subsample_scenes(dd, tr, 42)
    recs = []
    for s in POST:
        mu, sd = stats(dd.X(s, tr, pos))
        Xtr = (dd.X(s, tr, pos) - mu) / sd
        best = None
        for Cc in [0.01, 0.1, 1.0]:
            lr = LogisticRegression(C=Cc, max_iter=300).fit(Xtr, dd.labels(tr, label_key))
            a = lr.score((dd.X(s, va, pos) - mu) / sd, dd.labels(va, label_key))
            if best is None or a > best[0]:
                best = (a, Cc, lr)
        for t in POST:
            for pre in ["src_std", "tgt_std"]:
                st_t = stats(dd.X(t, tr, pos))
                Xt = test_transform(pre, dd.X(t, te, pos), (mu, sd), st_t)
                recs.append(dict(domain=dd.domain, kind=kind, position=tag, label=label_key, probe="logistic",
                                 preproc=pre, src=s, tgt=t, C=best[1],
                                 acc=float(best[2].score(Xt, dd.labels(te, label_key)))))
    return recs


def main():
    t0 = time.time()
    allrecs, ctrl, logi = [], [], []
    for d in DOMAINS:
        dd = DomainData(d)
        configs = [("explicit", 0, "label_idx", "P1"), ("explicit", 1, "label_idx", "P2")]
        if len(dd.idx("implicit")):
            configs += [("implicit", 1, "label_idx", "Plast"),          # answer (successor) at final token
                        ("implicit", 0, "input_label_idx", "P1")]        # mentioned word at its own token
        for kind, pos, lk, tag in configs:
            t1 = time.time()
            allrecs += run_config(dd, kind, pos, lk, tag)
            ctrl += seen_template_control(dd, kind, pos, lk, tag)
            if kind == "explicit":
                logi += logistic_check(dd, kind, pos, lk, tag)
            print(f"{d} {kind} {tag} {lk} done in {time.time() - t1:.0f}s", flush=True)
        pd.DataFrame(allrecs).to_csv(OUT / "probe_transfer.csv", index=False)
        pd.DataFrame(ctrl).to_csv(OUT / "probe_template_control.csv", index=False)
        pd.DataFrame(logi).to_csv(OUT / "probe_logistic_check.csv", index=False)
    # implicit-task behavioural accuracy (model's own answer among class first-tokens)
    beh = []
    for d in DOMAINS:
        dd = DomainData(d)
        for sp in ("train", "val", "test"):
            idx = dd.idx("implicit", sp)
            if len(idx):
                pred = dd.class_logits[idx].argmax(1)
                beh.append(dict(domain=d, split=sp, n=len(idx), model_acc=float((pred == dd.labels(idx)).mean()),
                                predicts_mentioned=float((pred == dd.labels(idx, "input_label_idx")).mean())))
    pd.DataFrame(beh).to_csv(OUT / "implicit_task_accuracy.csv", index=False)
    print(pd.DataFrame(beh))
    print("total", time.time() - t0)


if __name__ == "__main__":
    main()
