"""Pilot v5 suffix replay: fast evaluation of query-token interventions and of margin gradients.

An edit of the state at the query token (position q) in loop j cannot change any state at positions < q, in any loop:
attention is causal and every (loop, layer) step reads only keys/values of positions <= its own. The tokens before the
first token of the query word ("prefix") are identical for all items of a world. We therefore compute once per prefix
the post-RoPE keys/values of every (loop, layer) step, keep them frozen on the GPU, and replay only the suffix tokens
(query word + template tail, 2-8 tokens) through all loops and layers against that cache, applying the edit at the
query token of the requested site. The answer-position logits equal those of the full forward up to BF16 kernel-order
differences; the smoke job measures the agreement against the v2 `run_arrays` full forward and the v4 `grads` VJPs.

Works for Ouro (T loops x L shared layers; per-loop norm; cache step = loop * L + layer) and for dense decoders
(T = 1; Qwen2). Sites use the v2 naming: it{t}_post (norm output of loop t), it{t}_L{l} (output of layer l).
"""
from __future__ import annotations

import numpy as np
import torch

from ..models.loop_hooks import parse_site


class _Record:
    """Cache stand-in for the prefix pass: keeps every step's (k, v), returns them unchanged."""

    def __init__(self):
        self.kv = {}

    def update(self, k, v, idx, cache_kwargs=None):
        self.kv[idx] = (k, v)
        return k, v


class _Frozen:
    """Cache stand-in for the suffix replay: prepends the frozen prefix keys/values of each row's prefix."""

    def __init__(self, K, V, sel, Lb):
        self.K, self.V, self.sel, self.Lb = K, V, sel, Lb

    def update(self, k, v, idx, cache_kwargs=None):
        Kp = self.K[idx][:, :, :self.Lb].index_select(0, self.sel)
        Vp = self.V[idx][:, :, :self.Lb].index_select(0, self.sel)
        return torch.cat([Kp, k.to(Kp.dtype)], 2), torch.cat([Vp, v.to(Vp.dtype)], 2)


class SuffixEngine:
    def __init__(self, ad, items, code_ids, prefix_batch=64):
        self.ad = ad
        self.dense = bool(getattr(ad, "is_dense", False))
        self.core = ad.core
        self.T = 1 if self.dense else int(ad.T)
        self.L = int(ad.L)
        self.dev = ad.device
        self.items = items
        self.Wc = ad.model.lm_head.weight[torch.as_tensor(code_ids, device=self.dev)].detach()  # [n_codes, d]
        assert getattr(ad.model.lm_head, "bias", None) is None
        pref, keys = [], {}
        self.suf, self.epos, self.opos = [], [], []
        for it in items:
            q0 = it["qspan"][0]
            p = tuple(it["ids"][:q0])
            key = (it["world_id"], it.get("template", ""), p)
            if key not in keys:
                keys[key] = len(keys)
            pref.append(keys[key])
            self.suf.append(it["ids"][q0:])
            self.epos.append(it["qpos"] - q0)
            self.opos.append(len(it["ids"]) - 1 - q0)
        self.item_pref = np.array(pref)
        self.epos, self.opos = np.array(self.epos), np.array(self.opos)
        self.slen = np.array([len(s) for s in self.suf])
        uniq = [None] * len(keys)
        for k, v in keys.items():
            uniq[v] = list(k[2])
        # all items of a world must share the prefix (the query word starts the suffix)
        wp = {}
        for it, p in zip(items, pref):
            wp.setdefault((it["world_id"], it.get("template", "")), set()).add(p)
        self.n_world_prefixes = max(len(s) for s in wp.values())
        self.Lp = np.array([len(u) for u in uniq])
        self._build(uniq, prefix_batch)

    # ------------------------------------------------------------------ model loop
    def _layers(self, h, mask, pos, cache, edits, capture, start=None, capture_all=None):
        """Run all (loop, layer) steps; with start = site, h is the state *at* that site and only later steps run."""
        pe = self.core.rotary_emb(h, pos)
        started = start is None
        for t in range(self.T):
            for l, layer in enumerate(self.core.layers[: self.L]):
                if not started:
                    started = start == (t + 1, l + 1)
                    continue
                kw = {} if self.dense else {"current_ut": t}
                h = layer(h, attention_mask=mask, position_ids=pos, past_key_value=cache, use_cache=False,
                          position_embeddings=pe, **kw)
                h = self._apply(h, (t + 1, l + 1), edits, capture, capture_all)
            if not started:
                started = start == (t + 1, "post")
                continue
            h = self.core.norm(h)
            h = self._apply(h, (t + 1, "post"), edits, capture, capture_all)
        assert started
        return h

    @staticmethod
    def _apply(h, site, edits, capture, capture_all=None):
        if capture_all is not None and site in capture_all:
            capture_all[site] = h.detach().clone()
        if capture is not None and site in capture["sites"]:
            capture["out"][site] = h[capture["rows"], capture["pos"]].float()
        if edits and site in edits:
            rows, pos, val = edits[site]
            h = h.clone()
            h[rows, pos] = val.to(h.dtype)
        return h

    # ------------------------------------------------------------------ prefix cache
    @torch.no_grad()
    def _build(self, uniq, pb):
        n, Lmax = len(uniq), int(self.Lp.max())
        self.K, self.V = {}, {}
        for b0 in range(0, n, pb):
            bl = uniq[b0:b0 + pb]
            B, Lb = len(bl), max(len(x) for x in bl)
            ids = torch.zeros((B, Lb), dtype=torch.long)
            for i, x in enumerate(bl):
                ids[i, :len(x)] = torch.tensor(x)
            ids = ids.to(self.dev)
            lens = torch.tensor([len(x) for x in bl], device=self.dev)
            pos = torch.arange(Lb, device=self.dev)[None].expand(B, Lb)
            ar = torch.arange(Lb, device=self.dev)
            mask = (ar[None, :] <= ar[:, None])[None] & (ar[None, None, :] < lens[:, None, None])
            rec = _Record()
            h = self.core.embed_tokens(ids)
            self._layers(h, mask[:, None], pos, rec, None, None)
            for idx, (k, v) in rec.kv.items():
                if idx not in self.K:
                    self.K[idx] = torch.zeros((n,) + (k.shape[1], Lmax, k.shape[3]), dtype=k.dtype, device=self.dev)
                    self.V[idx] = torch.zeros_like(self.K[idx])
                self.K[idx][b0:b0 + B, :, :Lb] = k
                self.V[idx][b0:b0 + B, :, :Lb] = v
        self.cache_gb = sum(x.numel() * x.element_size() for x in list(self.K.values()) + list(self.V.values())) / 1e9

    # ------------------------------------------------------------------ batch assembly
    def _batch(self, it):
        """it: np array of item indices -> ids [B, s], pos [B, s], mask [B, 1, s, Lb + s], cache, epos, opos."""
        P = self.item_pref[it]
        Lp = self.Lp[P]
        Lb, s = int(Lp.max()), int(self.slen[it].max())
        B = len(it)
        ids = torch.zeros((B, s), dtype=torch.long)
        for r, i in enumerate(it):
            ids[r, :self.slen[i]] = torch.tensor(self.suf[i])
        ids = ids.to(self.dev)
        Lpt = torch.as_tensor(Lp, device=self.dev)
        ar = torch.arange(s, device=self.dev)
        pos = Lpt[:, None] + ar[None]
        mp = torch.arange(Lb, device=self.dev)[None, None, :] < Lpt[:, None, None]       # [B, 1, Lb]
        ms = (ar[None, :] <= ar[:, None])[None]                                           # [1, s, s]
        mask = torch.cat([mp.expand(B, s, Lb), ms.expand(B, s, s)], 2)[:, None]
        cache = _Frozen(self.K, self.V, torch.as_tensor(P, device=self.dev), Lb)
        return ids, pos, mask, cache

    # ------------------------------------------------------------------ start-state cache
    @torch.no_grad()
    def prepare_site(self, site, batch_size=1024):
        """Cache the clean states of all suffix tokens at `site`. Steps up to and including `site` are unaffected by an
        edit at `site`, so runs edited there replay only the later steps (exact by construction)."""
        if not hasattr(self, "start"):
            self.start = {}
        if site in self.start:
            return
        st = parse_site(site)
        n, smax = len(self.items), int(self.slen.max())
        S = torch.zeros((n, smax, self.ad.d), dtype=self.ad.model.dtype if hasattr(self.ad.model, "dtype") else torch.bfloat16,
                        device=self.dev)
        idx = np.arange(n)
        order = np.lexsort((self.slen, self.Lp[self.item_pref]))
        for b0 in range(0, n, batch_size):
            it = idx[order[b0:b0 + batch_size]]
            ids, pos, mask, cache = self._batch(it)
            box = {st: None}
            self._layers(self.core.embed_tokens(ids), mask, pos, cache, None, None, capture_all=box)
            S[torch.as_tensor(it, device=self.dev), :ids.shape[1]] = box[st].to(S.dtype)
        self.start[site] = S

    def _start_h(self, site, it, s):
        return self.start[site][torch.as_tensor(it, device=self.dev), :s].clone()

    # ------------------------------------------------------------------ public API
    @torch.no_grad()
    def run(self, item_idx, sites, values=None, batch_size=1024, capture_sites=()):
        """Code logits [R, n_codes] (float32 numpy) for runs (item, site, replacement value at the query token).
        sites: array of site names ('' = clean run); values [R, d] float32. capture_sites: clean-state capture at the
        query token (returned dict site -> [R, d] float32; only for full replays, i.e. clean runs)."""
        item_idx = np.asarray(item_idx)
        R = len(item_idx)
        sites = np.asarray(sites if not isinstance(sites, str) else [sites] * R)
        out = np.zeros((R, len(self.Wc)), np.float32)
        caps = {s: np.zeros((R, self.ad.d), np.float32) for s in capture_sites}
        csites = {parse_site(s): s for s in capture_sites}
        for s in np.unique(sites):
            sel = np.where(sites == s)[0]
            sel = sel[np.lexsort((self.slen[item_idx[sel]], self.Lp[self.item_pref[item_idx[sel]]]))]
            st = parse_site(s) if s else None
            fast = bool(s) and hasattr(self, "start") and s in self.start and not capture_sites
            for b0 in range(0, len(sel), batch_size):
                bi = sel[b0:b0 + batch_size]
                it = item_idx[bi]
                ids, pos, mask, cache = self._batch(it)
                B = len(bi)
                rows = torch.arange(B, device=self.dev)
                ep = torch.as_tensor(self.epos[it], device=self.dev)
                cap = None
                if capture_sites:
                    cap = {"sites": set(csites), "rows": rows, "pos": ep, "out": {}}
                if fast:
                    h0 = self._start_h(s, it, ids.shape[1])
                    h0[rows, ep] = torch.as_tensor(values[bi], dtype=torch.float32, device=self.dev).to(h0.dtype)
                    h = self._layers(h0, mask, pos, cache, None, None, start=st)
                else:
                    edits = None
                    if s:
                        edits = {st: (rows, ep, torch.as_tensor(values[bi], dtype=torch.float32, device=self.dev))}
                    h = self._layers(self.core.embed_tokens(ids), mask, pos, cache, edits, cap)
                hl = h[rows, torch.as_tensor(self.opos[it], device=self.dev)]
                out[bi] = (hl @ self.Wc.T).float().cpu().numpy()
                if cap is not None:
                    for stc, name in csites.items():
                        caps[name][bi] = cap["out"][stc].cpu().numpy()
        return out, caps

    def margin_grads(self, item_idx, site, Hs, own, oth, bs_rows=256):
        """Reverse-mode gradients of margins m_k = L[oth_k] - L[own] (indices into code_ids) w.r.t. the query-token
        state at `site`, evaluated at the states Hs [n, P, d] (P points per item). Returns G [n, P, K, d] float32 and
        margins [n, P, K]. Rows of the replay are independent, so row r of each backward is dm_{r,k}/dh_r exactly."""
        item_idx = np.asarray(item_idx)
        n, P, dim = Hs.shape
        K = oth.shape[1]
        G = np.zeros((n, P, K, dim), np.float32)
        Mg = np.zeros((n, P, K), np.float32)
        st = parse_site(site)
        self.prepare_site(site)
        per = max(1, bs_rows // P)
        for b0 in range(0, n, per):
            bi = np.arange(b0, min(n, b0 + per))
            it = np.repeat(item_idx[bi], P)
            R = len(it)
            ids, pos, mask, cache = self._batch(it)
            ep = torch.as_tensor(self.epos[it], device=self.dev)
            rows = torch.arange(R, device=self.dev)
            leaf = torch.as_tensor(Hs[bi].reshape(R, dim), dtype=torch.float32, device=self.dev).clone().requires_grad_(True)
            with torch.enable_grad():
                h0 = self._start_h(site, it, ids.shape[1])
                h0[rows, ep] = leaf.to(h0.dtype)
                h = self._layers(h0, mask, pos, cache, None, None, start=st)
                hl = h[rows, torch.as_tensor(self.opos[it], device=self.dev)]
                lg = (hl @ self.Wc.T).float()
                o = torch.as_tensor(np.repeat(own[bi], P), device=self.dev)
                ot = torch.as_tensor(np.repeat(oth[bi], P, axis=0), device=self.dev)
                m = lg.gather(1, ot) - lg[rows, o][:, None]
                for k in range(K):
                    (g,) = torch.autograd.grad(m[:, k].sum(), leaf, retain_graph=k < K - 1)
                    G[bi, :, k] = g.float().cpu().numpy().reshape(len(bi), P, dim)
            Mg[bi] = m.detach().float().cpu().numpy().reshape(len(bi), P, K)
        return G, Mg
