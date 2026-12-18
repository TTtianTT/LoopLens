"""Hook-based instrumentation for looped transformers whose loop body is a shared
``nn.ModuleList`` of decoder layers followed by a shared per-loop normalisation module.

A forward hook on a shared module fires once per loop iteration, so every hook
keeps a per-module call counter that is reset at the start of each instrumented
forward. Call number ``c`` (1-based) of layer ``l`` is (iteration=c, layer=l+1);
call ``c`` of the norm module is (iteration=c, site='post').

Site naming: ``(it, site)`` with ``it`` in 1..T and ``site`` either an int layer
index 1..L (output of that decoder layer; layer L output is the *pre-norm* state)
or the string ``'post'`` (output of the per-loop norm = input of loop it+1, and
for it=T the state that feeds ``lm_head``).
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Union

import torch
from torch import nn

Site = tuple  # (iteration:int, site:int|'post')


def site_name(s: Site) -> str:
    it, si = s
    return f"it{it}_{'post' if si == 'post' else 'L%02d' % si}"


def parse_site(name: str) -> Site:
    a, b = name.split("_")
    it = int(a[2:])
    return (it, "post") if b == "post" else (it, int(b[1:]))


@dataclass
class Intervention:
    """Edit the state at ``site`` for selected (batch row, position) pairs.

    rows: LongTensor [n] batch indices; pos: LongTensor [n] token positions.
    mode='replace': state <- value[n, d]
    mode='add':     state <- state + value[n, d]
    mode='fn':      state <- fn(state[n, d] in float32) -> [n, d]
    """

    site: Site
    rows: torch.Tensor
    pos: torch.Tensor
    mode: str = "replace"
    value: Optional[torch.Tensor] = None
    fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    fired: int = field(default=0, init=False)

    def apply(self, h: torch.Tensor) -> torch.Tensor:
        rows = self.rows.to(h.device)
        pos = self.pos.to(h.device)
        h = h.clone()  # never modify a tensor another op may still reference
        cur = h[rows, pos].float()
        if self.mode == "replace":
            new = self.value.to(h.device).float()
        elif self.mode == "add":
            new = cur + self.value.to(h.device).float()
        elif self.mode == "fn":
            new = self.fn(cur)
        else:
            raise ValueError(self.mode)
        assert new.shape == cur.shape, (new.shape, cur.shape)
        h[rows, pos] = new.to(h.dtype)
        self.fired += 1
        return h


@dataclass
class Capture:
    """Record states at ``sites`` for given positions.

    pos: LongTensor [B, K] positions per batch row (-1 = skip; returned as zeros + mask).
    Returns dict site_name -> float32 CPU tensor [B, K, d].
    """

    sites: Sequence[Site]
    pos: torch.Tensor
    store_dtype: torch.dtype = torch.float32
    out: dict = field(default_factory=dict)

    def grab(self, s: Site, h: torch.Tensor):
        pos = self.pos.to(h.device)
        safe = pos.clamp(min=0)
        g = torch.gather(h, 1, safe.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        g = g * (pos >= 0).unsqueeze(-1).to(g.dtype)
        self.out[site_name(s)] = g.to(self.store_dtype).cpu()


class LoopHookManager:
    def __init__(self, layers: nn.ModuleList, norm: nn.Module, n_loops: int):
        self.layers = layers
        self.norm = norm
        self.T = n_loops
        self.L = len(layers)
        self.counts: dict = {}
        self._handles = []
        self._interventions: dict = {}
        self._capture: Optional[Capture] = None
        self.trace: list = []  # order of (it, site) events, for audit

    # ------------------------------------------------------------------
    def _make_hook(self, key):
        def hook(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            self.counts[key] = self.counts.get(key, 0) + 1
            it = self.counts[key]
            s = (it, key)
            self.trace.append(s)
            for iv in self._interventions.get(s, []):
                h = iv.apply(h)
            if self._capture is not None and s in self._capture_sites:
                self._capture.grab(s, h)
            if isinstance(out, tuple):
                return (h,) + tuple(out[1:])
            return h

        return hook

    @contextlib.contextmanager
    def instrument(self, interventions: Sequence[Intervention] = (), capture: Optional[Capture] = None):
        """Register hooks for exactly one forward pass; always removed on exit."""
        assert not self._handles, "nested instrumentation is not supported"
        self.counts = {}
        self.trace = []
        self._interventions = {}
        for iv in interventions:
            it, si = iv.site
            assert 1 <= it <= self.T and (si == "post" or 1 <= si <= self.L), iv.site
            self._interventions.setdefault(iv.site, []).append(iv)
        self._capture = capture
        self._capture_sites = set(capture.sites) if capture is not None else set()
        try:
            for l, layer in enumerate(self.layers):
                self._handles.append(layer.register_forward_hook(self._make_hook(l + 1)))
            self._handles.append(self.norm.register_forward_hook(self._make_hook("post")))
            yield self
        finally:
            for hd in self._handles:
                hd.remove()
            self._handles = []
            self._interventions = {}
            self._capture = None
            self._capture_sites = set()

    def check_counts(self):
        """Every layer and the norm must have fired exactly T times."""
        bad = {k: v for k, v in self.counts.items() if v != self.T}
        missing = [k for k in list(range(1, self.L + 1)) + ["post"] if k not in self.counts]
        return {"ok": not bad and not missing, "bad": bad, "missing": missing, "counts": dict(self.counts)}

    def n_registered_hooks(self) -> int:
        n = 0
        for m in list(self.layers) + [self.norm]:
            n += len(m._forward_hooks) + len(m._forward_pre_hooks)
        return n
