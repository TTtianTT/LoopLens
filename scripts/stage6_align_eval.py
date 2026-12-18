"""Stage 6c (CPU): fit WikiText alignment maps between loops and evaluate on Stage-1 data (P1).

For each ordered pair of sites (j -> i) within a group (post-norm loops; layer-12 loops):
  * A_{j->i} fitted on align-train token pairs (same token, sites j and i); B_{i->j} the reverse
  * probe transfer:   reader_i(A(h_j))                       vs direct reader_i(h_j), native reader_j(h_j)
  * round trip:       reader_j(B(A(h_j)))                    (unedited semantic loss)
  * editor transfer:  h_j + B_lin(E_i(z) - z), z = A(h_j)   vs direct E_i(h_j), native E_j(h_j)
  * controls: shuffled-pair alignment (A4/A5/A6 fitted on permuted pairs) and a direct edit
    rescaled to the norm of the aligned delta
Recovery = (aligned - direct)/(native - direct), NA if native - direct < 0.05 (never clipped).
No task labels are used to fit or select any alignment map.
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
from looplens.alignment.align import cycle_error, fit_all, rel_mse, reverse_of  # noqa: E402
from looplens.data.load import SITES, DomainData  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.editors.rrr import fit_select  # noqa: E402
from looplens.probes.ridge import RidgeOVR  # noqa: E402

torch.set_num_threads(12)
OUT = ROOT / "results/pilot_v1/stage6"
OUT.mkdir(parents=True, exist_ok=True)
GROUPS = {"post": ["it1_post", "it2_post", "it3_post", "it4_post"],
          "L12": ["it1_L12", "it2_L12", "it3_L12", "it4_L12"]}
DOMAINS = sys.argv[1:] or ["weekday", "month", "integer", "symbol"]


def load_align():
    rows = [json.loads(l) for l in open(ROOT / "data/stage6/wikitext_align.jsonl")]
    S = np.load(ROOT / "cache/stage6/wikitext_states.npy", mmap_mode="r")
    tr = np.array([r["split"] == "align_train" for r in rows])
    return S, tr


def get(S, site, mask):
    x = np.asarray(S[SITES.index(site)][mask], np.float64)  # [n_docs, 16, d]
    return x.reshape(-1, x.shape[-1])


def recovery(aligned, direct, native):
    gap = native - direct
    return (aligned - direct) / gap if gap >= 0.05 else np.nan


def main():
    t0 = time.time()
    S, trm = load_align()
    maps, map_rows = {}, []
    for g, sites in GROUPS.items():
        H = {s: (get(S, s, trm), get(S, s, ~trm)) for s in sites}
        for j in sites:
            for i in sites:
                if i == j:
                    continue
                fwd = fit_all(H[j][0], H[i][0], H[j][1], H[i][1])
                rev = fit_all(H[i][0], H[j][0], H[i][1], H[j][1], methods=("A2", "A3", "A5", "A6"))
                perm = np.random.default_rng(99).permutation(len(H[i][0]))
                shf = fit_all(H[j][0], H[i][0][perm], H[j][1], H[i][1], methods=("A4", "A5", "A6"), lowranks=[32])
                shf_rev = fit_all(H[i][0][perm], H[j][0], H[i][1], H[j][1], methods=("A5", "A6"), lowranks=[32])
                entry = {}
                for name, A in fwd.items():
                    B = reverse_of(name, A, rev)
                    entry[name] = (A, B)
                    map_rows.append(dict(group=g, src_site=j, tgt_site=i, method=name, val_rel_mse=rel_mse(A, H[j][1], H[i][1]),
                                         cycle_err_val=cycle_error(A, B, H[j][1]),
                                         n_train=len(H[j][0]), n_val=len(H[j][1]), d=H[j][0].shape[1],
                                         lam_rel=(A.info or {}).get("lam_rel")))
                for name, A in shf.items():
                    B = A.__class__(None, A.m_tgt, A.m_src) if name == "A4" else None
                    if name == "A4":
                        B = reverse_of("A4", A, {})
                    else:
                        B = shf_rev[name]
                    entry["shuf_" + name] = (A, B)
                    map_rows.append(dict(group=g, src_site=j, tgt_site=i, method="shuf_" + name,
                                         val_rel_mse=rel_mse(A, H[j][1], H[i][1]), cycle_err_val=cycle_error(A, B, H[j][1])))
                maps[(j, i)] = entry
            print(g, j, f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(map_rows).to_csv(OUT / "alignment_maps.csv", index=False)
    torch.save({k: {m: (a.__dict__, b.__dict__) for m, (a, b) in v.items()} for k, v in maps.items()},
               ROOT / "cache/stage6/alignment_maps.pt")

    recs, persample = [], {}
    for d in DOMAINS:
        dd = DomainData(d)
        C = len(CLASSES[d]); ref = C - 1
        tr, va, te = dd.idx("explicit", "train"), dd.idx("explicit", "val"), dd.idx("explicit", "test")
        y_src, y_tgt = dd.labels(te), dd.labels(dd.pair_index(te))
        for g, sites in GROUPS.items():
            X = {s: dd.X(s, tr, 0) for s in sites}
            Xp = {s: dd.X(s, dd.pair_index(tr), 0) for s in sites}
            V = {s: dd.X(s, va, 0) for s in sites}
            Vp = {s: dd.X(s, dd.pair_index(va), 0) for s in sites}
            T = {s: dd.X(s, te, 0) for s in sites}
            Tp = {s: dd.X(s, dd.pair_index(te), 0) for s in sites}
            rd = {s: RidgeOVR(X[s], dd.labels(tr), C).select(V[s], dd.labels(va)) for s in sites}
            ed = {s: fit_select(X[s], Xp[s], V[s], Vp[s], [ref])[0][ref] for s in sites}
            for j in sites:
                h, ht = T[j], Tp[j]
                nat = (rd[j].predict(ed[j](h)) == y_tgt)
                for i in sites:
                    if i == j:
                        continue
                    dir_h = ed[i](h)
                    direct = (rd[j].predict(dir_h) == y_tgt)
                    direct_probe = (rd[i].predict(h) == y_src)
                    base = dict(domain=d, group=g, src_site=i, tgt_site=j)
                    for name, (A, B) in maps[(j, i)].items():
                        z = A(h)
                        delta = ed[i](z) - z
                        hn = h + B.lin(delta)
                        succ = rd[j].predict(hn) == y_tgt
                        hrt = B(A(h))
                        dn = np.linalg.norm(delta, axis=1)
                        dmap = np.linalg.norm(hn - h, axis=1)
                        ddir = np.linalg.norm(dir_h - h, axis=1)
                        nm = h + (dir_h - h) * (dmap / np.maximum(ddir, 1e-12))[:, None]
                        nm_succ = rd[j].predict(nm) == y_tgt
                        dtrue = ht - h
                        rec = dict(base, method=name,
                                   probe_aligned=float((rd[i].predict(z) == y_src).mean()),
                                   probe_direct=float(direct_probe.mean()),
                                   probe_native=float((rd[j].predict(h) == y_src).mean()),
                                   roundtrip_reader_acc=float((rd[j].predict(hrt) == y_src).mean()),
                                   roundtrip_rel_err=float(np.mean(np.linalg.norm(hrt - h, axis=1) / np.linalg.norm(h, axis=1))),
                                   edit_aligned=float(succ.mean()), edit_direct=float(direct.mean()),
                                   edit_native=float(nat.mean()), edit_normmatched_direct=float(nm_succ.mean()),
                                   aligned_delta_norm=float(dmap.mean()), direct_delta_norm=float(ddir.mean()),
                                   true_delta_norm=float(np.linalg.norm(dtrue, axis=1).mean()),
                                   aligned_delta_cos=float(np.mean(np.sum((hn - h) * dtrue, 1) /
                                                                   (dmap * np.linalg.norm(dtrue, axis=1) + 1e-12))),
                                   direct_delta_cos=float(np.mean(np.sum((dir_h - h) * dtrue, 1) /
                                                                  (ddir * np.linalg.norm(dtrue, axis=1) + 1e-12))),
                                   aligned_rel_err=float(np.mean(np.linalg.norm(hn - ht, axis=1) / np.linalg.norm(dtrue, axis=1))),
                                   direct_rel_err=float(np.mean(np.linalg.norm(dir_h - ht, axis=1) / np.linalg.norm(dtrue, axis=1))))
                        rec["recovery_edit"] = recovery(rec["edit_aligned"], rec["edit_direct"], rec["edit_native"])
                        rec["recovery_probe"] = recovery(rec["probe_aligned"], rec["probe_direct"], rec["probe_native"])
                        recs.append(rec)
                        persample[(d, g, i, j, name)] = succ
                    persample[(d, g, i, j, "direct")] = direct
                persample[(d, g, j, j, "native")] = nat
            print(d, g, f"{time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(recs).to_csv(OUT / "alignment_eval.csv", index=False)
        scenes = np.array(dd.field(te, "scene_id"))
        np.savez_compressed(OUT / f"alignment_persample_{d}.npz", scene=scenes,
                            keys=np.array([json.dumps(k) for k in persample if k[0] == d]),
                            success=np.stack([v for k, v in persample.items() if k[0] == d]))


if __name__ == "__main__":
    main()
