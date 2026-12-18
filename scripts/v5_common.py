"""Pilot v5 shared context: items + suffix-replay engine + clean logits/states, gradient-row cache for path families,
basis families B1-B13 (Stage 26 definitions), and helpers shared by Stages 26-32.

World namespaces: basis training = edtrain 0-191 (never confirmation data); editor-scalar validation = edtrain 192-239;
exploration = confirm4 0-63 (v4 confirmation worlds, already public); confirmation = confirm5 0-299 (new in v5).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.v3.controls import EPS, norms, seed_for, unit  # noqa: E402
from looplens.v4.radial import double_matched, span_basis, split_S  # noqa: E402
from looplens.v5 import bases as BB  # noqa: E402
from looplens.v5.data import CODESETS, build_items, code_ids, worlds_hash  # noqa: E402
from looplens.v5.replay import SuffixEngine  # noqa: E402

OUT = ROOT / "results/pilot_v5/runs"
CACHE = ROOT / "cache/pilot_v5"
O14 = ("ByteDance/Ouro-1.4B", "574fa66cb8bf5abdc979642d01cf2b79b16bfab1")
O26 = ("ByteDance/Ouro-2.6B", "1ed04250da1a9936042725d302e81c8fa2ab5abd")
TAUS = [0.0, 0.25, 0.5, 0.75, 1.0]


def load_model(name):
    if name in ("o14", "o26"):
        from looplens.models.ouro_adapter import OuroAdapter
        mid, rev = O14 if name == "o14" else O26
        ad = OuroAdapter(model_id=mid, revision=rev)
    elif name in ("qwen", "qwen32"):
        from looplens.v2.dense import DenseAdapter
        ad = DenseAdapter(dtype=torch.float32 if name == "qwen32" else torch.bfloat16)
    else:
        raise ValueError(name)
    for p in ad.model.parameters():
        p.requires_grad_(False)
    return ad


def env(ad):
    from looplens.models.ouro_adapter import environment_record
    dense = getattr(ad, "is_dense", False)
    return {**environment_record(None if dense else ad), "model_id": ad.model_id, "model_revision": ad.revision,
            "dtype": str(getattr(ad, "dtype", ""))}


def post(j):
    """Ouro loop index -> post-norm site; a site name (dense layer sites, e.g. 'it1_L14') passes through."""
    return f"it{j}_post" if isinstance(j, (int, np.integer)) else j


class Ctx5:
    """One evaluation / training set: items of (domain, namespace, worlds, template, codeset), its replay engine, clean
    code logits and clean query-token states (float64) at `sites`."""

    def __init__(self, ad, d, ns, ks, sites, template="T2", codeset="letters", classes=None):
        t0 = time.time()
        self.ad, self.d, self.ns, self.template, self.codeset = ad, d, ns, template, codeset
        self.items, self.worlds = build_items(ad.tok, d, template, ns, list(ks), codeset, classes)
        self.whash = worlds_hash(self.worlds)
        self.vocab = CODESETS[codeset]
        self.cid = code_ids(ad.tok, codeset)
        self.eng = SuffixEngine(ad, self.items, self.cid)
        n = len(self.items)
        self.clean, caps = self.eng.run(np.arange(n), "", capture_sites=list(sites))
        self.S = {s: caps[s].astype(np.float64) for s in sites}
        self.world = np.array([it["k"] for it in self.items])
        self.valid = np.array([i for i, it in enumerate(self.items) if it["valid_pair"]])
        self.part_all = np.array([it["partner"] for it in self.items])
        self.part = self.part_all[self.valid]
        tab = np.array([[self.vocab.index(c) for c in it["table"]] for it in self.items])
        own = np.array([it["table"].index(it["code"]) for it in self.items])
        self.clean_ok = np.take_along_axis(self.clean, tab, 1).argmax(1) == own
        self.own = np.array([self.vocab.index(it["code"]) for it in self.items])
        self.oth = np.array([[self.vocab.index(c) for c in it["table"] if c != it["code"]] for it in self.items])
        self.key = {(it["k"], it["query"]): i for i, it in enumerate(self.items)}
        self.sec = time.time() - t0
        self._g = {}

    def summary(self):
        v = self.valid
        return {"domain": self.d, "namespace": self.ns, "template": self.template, "codeset": self.codeset,
                "n_worlds": len(self.worlds), "n_items": len(self.items), "n_valid": int(len(v)),
                "clean_acc": float(self.clean_ok.mean()), "eligible": float((self.clean_ok[v] & self.clean_ok[self.part]).mean()),
                "worlds_sha256": self.whash, "cache_gb": self.eng.cache_gb, "sec": self.sec}

    def items_in(self, worlds):
        w = set(int(x) for x in worlds)
        return np.array([i for i in self.valid if self.world[i] in w])

    # ------------------------------------------------------------------ path partners / directions
    def partner_of(self, kind, seed_parts):
        """Endpoint item for every valid item: 'sem' = successor (counterfactual partner); 'wrong' = a random other class
        of the same world (neither source nor successor); 'other' = the same class in another world of the same block
        of 30 worlds of this set. Drawn once for all valid items (order-independent)."""
        if kind == "sem":
            return self.part
        rng = np.random.default_rng(seed_for(*seed_parts, kind, "partner"))
        out = []
        for i in self.valid:
            it = self.items[i]
            if kind == "wrong":
                ch = [c for c in CLASSES[self.d] if (it["k"], c) in self.key and c not in (it["query"], it["target"])]
                out.append(self.key[(it["k"], ch[rng.integers(len(ch))])])
            elif kind == "other":
                b0 = it["k"] // 30 * 30
                blk = [w for w in range(b0, b0 + 30) if (w, it["query"]) in self.key and w != it["k"]]
                out.append(self.key[(blk[rng.integers(len(blk))], it["query"])])
        return np.array(out)

    def path_dirs(self, kind, idx, site, seed_parts, cov_factor=None):
        key = ("dir", kind, site)
        if key not in self._g:
            h = self.S[site][self.valid]
            t = self.S[site][self.part] - h
            if kind in ("sem", "wrong", "other"):
                Z = self.S[site][self.partner_of(kind, seed_parts)] - h
            else:
                rng = np.random.default_rng(seed_for(*seed_parts, kind, site))
                z = rng.standard_normal(h.shape) if kind == "iso" else rng.standard_normal((len(h), cov_factor.shape[0])) @ cov_factor
                Z = norms(t)[:, None] * unit(z)
            self._g[key] = Z
        vpos = {v: r for r, v in enumerate(self.valid)}
        return self._g[key][[vpos[i] for i in idx]]

    # ------------------------------------------------------------------ gradient rows (cached)
    def grad_rows(self, kind, tau, worlds, j, seed_parts, cov_factor=None):
        """Margin-gradient rows [n_items, K, d] at h + tau * z_kind for the valid items of `worlds`, target loop j."""
        site = post(j)
        key = (kind if tau > 0 else "sem", float(tau), site)
        idx = self.items_in(worlds)
        have = self._g.get(key)
        need = idx if have is None else np.setdiff1d(idx, have[0])
        if len(need):
            t0 = time.time()
            z = self.path_dirs(kind, need, site, seed_parts, cov_factor) if tau > 0 else np.zeros((len(need), self.ad.d))
            Hs = (self.S[site][need] + tau * z)[:, None]
            G, _ = self.eng.margin_grads(need, site, Hs, self.own[need], self.oth[need])
            G = G[:, 0]
            sec = time.time() - t0
            if have is None:
                self._g[key] = (need, G, sec)
            else:
                self._g[key] = (np.concatenate([have[0], need]), np.concatenate([have[1], G]), have[2] + sec)
        ii, G, sec = self._g[key]
        pos = {v: r for r, v in enumerate(ii)}
        sel = np.array([pos[i] for i in idx])
        return G[sel], sec * len(sel) / len(ii)


# ----------------------------------------------------------------------------- Stage 26 basis families
GRAD_FAMILIES = {
    # name: (list of (kind, tau)), points per state
    "B1_clean": [("sem", 0.0)],
    "B2_end": [("sem", 1.0)],
    "B3_mid": [("sem", 0.5)],
    "B4_startend": [("sem", 0.0), ("sem", 1.0)],
    "B5_interior": [("sem", 0.25), ("sem", 0.5), ("sem", 0.75)],
    "B6_path": [("sem", t) for t in TAUS],
    "B7_randpath": [("sem", 0.0)] + [("iso", t) for t in TAUS[1:]],
    "B7c_covpath": [("sem", 0.0)] + [("cov", t) for t in TAUS[1:]],
    "B8_wrongpath": [("sem", 0.0)] + [("wrong", t) for t in TAUS[1:]],
    "B9_otherworld": [("sem", 0.0)] + [("other", t) for t in TAUS[1:]],
}
W_SAME = 30          # Exp A / C: every gradient family uses edtrain worlds 0-29
BUDGET_POINTS = 150  # Exp B / D: world-points per family = 30 worlds x 5 path points (rows = points x N x (N - 1))


def family_worlds(name, cfg):
    P = len(GRAD_FAMILIES[name])
    return W_SAME if cfg == "W" else BUDGET_POINTS // P


def all_pairs_deltas(ctx, worlds, site):
    """Deltas of all ordered class pairs within each world (v4 R_emp construction)."""
    out = []
    w = sorted(set(int(x) for x in worlds))
    for k in w:
        ii = [ctx.key[(k, c)] for c in CLASSES[ctx.d] if (k, c) in ctx.key]
        X = ctx.S[site][ii]
        D = X[None, :, :] - X[:, None, :]
        m = ~np.eye(len(ii), dtype=bool)
        out.append(D[m])
    return np.concatenate(out)


def build_bases(tr, d, j, seed_tag, lam_rel=None, cfgs=("W", "G"), families=None, nonfam=("B10_deltapca", "B12_actpca",
                                                                                                  "B13_editorout", "B11_random")):
    """All Stage 26 bases for target loop j from the training context tr. Returns {name: basis dict with meta}."""
    site = post(j)
    out = {}
    families = families or list(GRAD_FAMILIES)
    j = int(j) if isinstance(j, (int, np.integer)) else j
    cov_factor = None
    if any("cov" in [k for k, _ in GRAD_FAMILIES[f]] for f in families):
        Dz = all_pairs_deltas(tr, range(W_SAME), site)
        cf = BB.delta_pca(Dz, kmax=256)
        cov_factor = (cf["sv"][:256, None] / np.sqrt(len(Dz))) * cf["U"]      # z = g @ (S^1/2 V^T) ~ N(0, D^T D / n)
    for f in families:
        for cfg in cfgs:
            nw = family_worlds(f, cfg)
            if cfg == "G" and nw == W_SAME and "W" in cfgs:
                out[f"{f}|G"] = out[f"{f}|W"]
                continue
            rows, sec, n_states = [], 0.0, 0
            for kind, tau in GRAD_FAMILIES[f]:
                G, s = tr.grad_rows(kind, tau, range(nw), j, (tr.ns, d, seed_tag, j), cov_factor)
                rows.append(G.reshape(-1, G.shape[-1]))
                sec += s
                n_states += len(G)
            b = BB.pooled_basis(np.concatenate(rows))
            b.update(family=f, cfg=cfg, n_worlds=nw, n_states=n_states, grad_sec=sec, points=len(GRAD_FAMILIES[f]))
            out[f"{f}|{cfg}"] = b
    for f in nonfam:
        for cfg in (cfgs if f != "B11_random" else ("-",)):
            nw = W_SAME if cfg in ("W", "-") else BUDGET_POINTS
            t0 = time.time()
            if f == "B10_deltapca":
                b = BB.delta_pca(all_pairs_deltas(tr, range(nw), site))
            elif f == "B12_actpca":
                b = BB.act_pca(tr.S[site][np.isin(tr.world, np.arange(nw))])
            elif f == "B13_editorout":
                ii = tr.items_in(range(nw))
                b = BB.editor_output_basis(tr.S[site][ii], tr.S[site][tr.part_all[ii]] - tr.S[site][ii], lam_rel)
            else:
                b = BB.random_basis(tr.ad.d, BB.KMAX, np.random.default_rng(seed_for(seed_tag, d, j, "B11")))
            b.update(family=f, cfg=cfg, n_worlds=nw if f != "B11_random" else 0, n_states=0, grad_sec=0.0, points=0,
                     cpu_sec=time.time() - t0)
            out[f"{f}|{cfg}"] = b
    return out


def basis_meta(name, b, d):
    keep = {k: v for k, v in b.items() if k not in ("U", "sv")}
    return {"basis": name, "dim": d, "bytes_r48": 48 * d * 8, **keep}


def pair_inputs(ctx, i, j):
    """Valid items with a well-defined C: h (target-loop clean state), t (target delta), s = |t| unit(d_i), span basis."""
    si, sj = post(i), post(j)
    Hj, t = ctx.S[sj][ctx.valid], ctx.S[sj][ctx.part] - ctx.S[sj][ctx.valid]
    di = ctx.S[si][ctx.part] - ctx.S[si][ctx.valid]
    q1, q2, sin = span_basis(Hj, t)
    ok = (norms(di) > EPS) & (norms(t) > EPS) & (sin > 1e-6)
    idx = ctx.valid[ok]
    Hj, t, di, q1, q2 = Hj[ok], t[ok], di[ok], q1[ok], q2[ok]
    s = norms(t)[:, None] * unit(di)
    return {"idx": idx, "H": Hj, "t": t, "di": di, "s": s, "q1": q1, "q2": q2, "n_excluded": int((~ok).sum())}


def r1_control(P, rng):
    p, r = split_S(P["s"], P["q1"], P["q2"])
    return double_matched(p, norms(r), rng.standard_normal(P["s"].shape), P["q1"], P["q2"])


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=str))
