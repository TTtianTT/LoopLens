"""Pilot v4 unit tests: radial double matching, U ∩ S⊥ sampling, donor groups, designs, Stage 23 interventions."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from looplens.data.templates import CLASSES, successor_map
from looplens.v3.controls import cos, norms, unit
from looplens.v4 import design, radial


def _setup(n=64, d=256, seed=0):
    rng = np.random.default_rng(seed)
    H = rng.standard_normal((n, d)) * 3 + 1.0
    T = rng.standard_normal((n, d)) - 0.3 * H
    s = norms(T)[:, None] * unit(rng.standard_normal((n, d)) + T)
    return rng, H, T, s


def test_double_matching_exact():
    rng, H, T, s = _setup()
    q1, q2, sin = radial.span_basis(H, T)
    assert sin.min() > 1e-3
    p, r = radial.split_S(s, q1, q2)
    R1 = radial.double_matched(p, norms(r), rng.standard_normal(s.shape), q1, q2)
    err = radial.matching_errors(H, T, s, R1)
    assert max(v.max() for v in err.values()) < 1e-12
    # R4 = p - r also matches all six quantities
    err4 = radial.matching_errors(H, T, s, p - r)
    assert max(v.max() for v in err4.values()) < 1e-12
    # residual of R1 is orthogonal to S and independent of r
    res = R1 - radial.proj_S(R1, q1, q2)
    assert np.abs(cos(res, r)).mean() < 0.2


def test_isotropic_cos_control_breaks_radial_match():
    rng, H, T, s = _setup()
    from looplens.v3.controls import matched, orth_unit
    v, _ = orth_unit(rng.standard_normal(s.shape), unit(T))
    E = matched(T, cos(s, T), v)
    err = radial.matching_errors(H, T, s, E)
    assert err["norm"].max() < 1e-12 and err["cos_t"].max() < 1e-12
    assert err["dot_h"].max() > 1e-3  # E does not match <delta, h>


def test_cap_sampling_inside_U_and_perp_S():
    rng, H, T, s = _setup(n=16, d=128)
    U, _ = np.linalg.qr(rng.standard_normal((128, 10)))
    q1, q2, _ = radial.span_basis(H, T)
    Vn, rk = radial.subspace_cap_S(U, q1, q2)
    assert rk == 2 and Vn.shape == (16, 10, 8)
    v = radial.draw_in_cap(U, Vn, rng)
    assert np.abs((v * q1).sum(1)).max() < 1e-12 and np.abs((v * q2).sum(1)).max() < 1e-12
    assert norms(v - (v @ U) @ U.T).max() < 1e-12
    # U containing h: rank of Q^T U still 2 but cap dimension k - 2
    U2, _ = np.linalg.qr(np.concatenate([unit(H[:1]).T, rng.standard_normal((128, 5))], 1))
    Vn2, rk2 = radial.subspace_cap_S(U2, q1[:1], q2[:1])
    assert rk2 == 2 and Vn2.shape[2] == 4


def test_matching_summary_fp32():
    rng, H, T, s = _setup()
    q1, q2, _ = radial.span_basis(H, T)
    p, r = radial.split_S(s, q1, q2)
    m = radial.matching_summary(H, T, s, radial.double_matched(p, norms(r), rng.standard_normal(s.shape), q1, q2))
    assert m["fp64_norm"] < 1e-12 and m["fp32_norm"] < 1e-5


@pytest.mark.parametrize("domain", ["weekday", "month"])
def test_s21_schedule(domain):
    cls = CLASSES[domain]
    succ = successor_map(domain)
    pi = design.derangement(domain)
    assert sorted(pi.values()) == sorted(cls) and all(design.cyc_dist(cls.index(a), cls.index(b), len(cls)) >= 2 for a, b in pi.items())
    types = []
    for k in range(30):
        sch = design.s21_schedule(domain, f"w{k}", k)
        assert [c["A"] for c in sch] == cls
        for c in sch:
            assert len({c["A"], c["B"], c["C"], c["D"]}) == 4
            assert (c["tau"] == "succ") == (c["B"] == succ[c["A"]])
            if c["tau"] == "far":
                assert c["dist"] >= 2 and c["B"] != pi[c["A"]]
            assert 0 <= c["donor_world"] < 192
            types.append(c["tau"])
    cnt = {t: types.count(t) for t in set(types)}
    assert max(cnt.values()) - min(cnt.values()) <= len(cls)  # balanced across types


@pytest.mark.parametrize("domain", ["weekday", "month"])
def test_graph_split(domain):
    sp = design.graph_split(domain)
    train, test = {tuple(e) for e in sp["train"]}, {tuple(e) for e in sp["test"]}
    assert not train & test
    assert all((b, a) in test for a, b in test)  # reverse edge also held out
    for c in CLASSES[domain]:
        assert sum(c in e for e in train) >= 4  # >= 2 pairs, both directions
    for (a, b) in test:
        assert len(sp["paths2"][f"{a}>{b}"]) >= 2 and len(sp["paths3"][f"{a}>{b}"]) >= 1
        for (m,) in sp["paths2"][f"{a}>{b}"]:
            assert (a, m) in train and (m, b) in train
    assert any(sp["test_is_successor"].values()) and not all(sp["test_is_successor"].values())
    cases = design.s22_cases(domain, "w0", 0, sp)
    for c in cases:
        assert (c["A"], c["C"]) in train and (c["C"], c["B"]) in train and (c["Cprime"], c["B"]) in train
        assert len({c["w1a"], c["w1b"], c["w2"], c["w3a"], c["w3b"], c["w3c"]}) == 6


def test_s23_interventions_norms():
    rng, H, T, s = _setup(n=8, d=64)
    q1, q2, _ = radial.span_basis(H, T)
    B = np.zeros((8, 6, 64)); mask = np.zeros((8, 6))
    for i in range(8):
        Q, _ = np.linalg.qr(rng.standard_normal((64, 4)))
        B[i, :4] = Q.T; mask[i, :4] = 1
    Bx, mx = radial.extend_basis(B, mask, q1, q2)
    assert np.abs(np.einsum("nkd,nd->nk", Bx, q1) * mx).max() < 1e-10
    out = radial.interventions(s, T, H, B, mask, Bx, mx, q1, q2, rng, {"F1": 2, "F2": 2, "F5": 2, "F1x": 2, "F2x": 2})
    for name, L in out.items():
        for x in L:
            if name in ("F1_keep_in", "F2_keep_out", "F5_in_matched", "F1x_keep_Rplus", "F2x_rand_Rprime"):
                assert np.allclose(norms(x), norms(s))
    for x in out["F1x_keep_Rplus"] + out["F2x_rand_Rprime"]:
        err = radial.matching_errors(H, T, s, x)
        assert err["dot_h"].max() < 1e-10 and err["cos_t"].max() < 1e-10
    s_in = radial.proj_rows(s, B, mask)
    for x in out["F1_keep_in"]:
        assert np.allclose(radial.proj_rows(x, B, mask), s_in)
