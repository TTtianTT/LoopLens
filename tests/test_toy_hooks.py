"""Stage-0 test J: hook localisation and delta injection on a known toy looped network.

The toy network mirrors Ouro's control flow (shared ModuleList looped T times, shared
norm after every loop, normed state fed to the next loop). Each layer mixes tokens
causally, so an edit at position p must affect only positions >= p and only later
sites. Expected states are computed by an independent manual loop that injects the
same edit by hand.
"""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looplens.models.loop_hooks import Capture, Intervention, LoopHookManager  # noqa: E402


class ToyLayer(nn.Module):
    def __init__(self, d, l):
        super().__init__()
        g = torch.Generator().manual_seed(100 + l)
        self.W = nn.Parameter(torch.randn(d, d, generator=g) / d ** 0.5)
        self.a = nn.Parameter(torch.full((d,), 0.01 * (l + 1)))

    def forward(self, h):
        # causal prefix mean (token mixing), then a linear map + constant
        cs = h.cumsum(1) / torch.arange(1, h.shape[1] + 1, dtype=h.dtype).view(1, -1, 1)
        return h + 0.1 * torch.tanh(cs @ self.W) + self.a


class ToyNorm(nn.Module):
    def forward(self, h):
        return h / (h.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


class ToyLooped(nn.Module):
    def __init__(self, d=16, L=3, T=3):
        super().__init__()
        self.layers = nn.ModuleList([ToyLayer(d, l) for l in range(L)])
        self.norm = ToyNorm()
        self.T = T

    def forward(self, x):
        h = x
        for _ in range(self.T):
            for layer in self.layers:
                h = layer(h)
            h = self.norm(h)
        return h


def manual(net, x, edit=None, record=()):
    """edit = (site, row, pos, delta) applied by hand."""
    h = x.clone()
    rec = {}
    for t in range(1, net.T + 1):
        for l, layer in enumerate(net.layers):
            h = layer(h)
            if edit and edit[0] == (t, l + 1):
                h = h.clone(); h[edit[1], edit[2]] += edit[3]
            if (t, l + 1) in record:
                rec[(t, l + 1)] = h.clone()
        h = net.norm(h)
        if edit and edit[0] == (t, "post"):
            h = h.clone(); h[edit[1], edit[2]] += edit[3]
        if (t, "post") in record:
            rec[(t, "post")] = h.clone()
    return h, rec


@pytest.fixture
def setup():
    torch.manual_seed(0)
    net = ToyLooped().double().eval()
    x = torch.randn(2, 6, 16, dtype=torch.float64)
    mgr = LoopHookManager(net.layers, net.norm, net.T)
    return net, x, mgr


ALL_SITES = [(t, s) for t in (1, 2, 3) for s in (1, 2, 3, "post")]


def test_counts_and_order(setup):
    net, x, mgr = setup
    with torch.no_grad(), mgr.instrument():
        net(x)
        c = mgr.check_counts()
        trace = list(mgr.trace)
    assert c["ok"], c
    assert trace == [(t, s) for t in (1, 2, 3) for s in (1, 2, 3, "post")]
    assert mgr.n_registered_hooks() == 0


def test_capture_matches_manual(setup):
    net, x, mgr = setup
    pos = torch.tensor([[0, 3, 5], [1, 2, -1]])
    cap = Capture(ALL_SITES, pos, store_dtype=torch.float64)
    with torch.no_grad(), mgr.instrument(capture=cap):
        net(x)
    _, rec = manual(net, x, record=ALL_SITES)
    for s in ALL_SITES:
        from looplens.models.loop_hooks import site_name
        got = cap.out[site_name(s)]
        exp = rec[s][torch.arange(2).view(-1, 1), pos.clamp(min=0)] * (pos >= 0).unsqueeze(-1)
        assert torch.allclose(got, exp, atol=0, rtol=0), s


@pytest.mark.parametrize("site", [(1, 2), (2, "post"), (3, 1), (1, "post")])
def test_delta_injection_matches_manual(setup, site):
    net, x, mgr = setup
    delta = torch.randn(16, dtype=torch.float64)
    iv = Intervention(site, rows=torch.tensor([0]), pos=torch.tensor([3]), mode="add", value=delta.view(1, -1))
    with torch.no_grad(), mgr.instrument([iv]):
        out = net(x)
    exp, _ = manual(net, x, edit=(site, 0, 3, delta))
    assert iv.fired == 1
    assert torch.allclose(out, exp, atol=1e-12)
    clean, _ = manual(net, x)
    # locality: other row untouched, earlier positions untouched, later positions changed
    assert torch.equal(out[1], clean[1])
    assert torch.equal(out[0, :3], clean[0, :3])
    assert not torch.allclose(out[0, 3:], clean[0, 3:])


def test_identity_and_zero_delta(setup):
    net, x, mgr = setup
    with torch.no_grad():
        clean = net(x)
        cap = Capture([(2, 2)], torch.tensor([[4], [4]]), store_dtype=torch.float64)
        with mgr.instrument(capture=cap):
            net(x)
        v = cap.out["it2_L02"][:, 0]
        for iv in [Intervention((2, 2), torch.tensor([0, 1]), torch.tensor([4, 4]), "replace", value=v),
                   Intervention((2, 2), torch.tensor([0, 1]), torch.tensor([4, 4]), "add", value=torch.zeros_like(v)),
                   Intervention((2, 2), torch.tensor([0, 1]), torch.tensor([4, 4]), "fn", fn=lambda z: z.clone())]:
            with mgr.instrument([iv]):
                out = net(x)
            assert torch.equal(out.float(), clean.float()) or torch.allclose(out, clean, atol=1e-12)


def test_hooks_removed_after_exception(setup):
    net, x, mgr = setup
    with pytest.raises(RuntimeError):
        with mgr.instrument():
            raise RuntimeError("boom")
    assert mgr.n_registered_hooks() == 0


def test_no_aliasing_of_value(setup):
    net, x, mgr = setup
    v = torch.randn(1, 16, dtype=torch.float64)
    v0 = v.clone()
    iv = Intervention((2, 1), torch.tensor([1]), torch.tensor([2]), "add", value=v)
    with torch.no_grad(), mgr.instrument([iv]):
        net(x)
    assert torch.equal(v, v0)
    with torch.no_grad():
        a = net(x)
        b = net(x)
    assert torch.equal(a, b)
