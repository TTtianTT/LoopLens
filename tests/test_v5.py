"""Pilot v5 unit tests (CPU): basis construction, R' projector, subspace interventions, worlds."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from looplens.v4.radial import extend_basis, proj_rows, span_basis  # noqa: E402
from looplens.v5 import bases as B  # noqa: E402


def _setup(n=20, d=40, k=6, seed=0):
    rng = np.random.default_rng(seed)
    U = np.linalg.qr(rng.standard_normal((d, k)))[0].T
    H = rng.standard_normal((n, d)) * 3
    T = rng.standard_normal((n, d))
    q1, q2, _ = span_basis(H, T)
    return rng, U, H, T, q1, q2


def test_proj_rprime_matches_v4_extend_basis():
    rng, U, H, T, q1, q2 = _setup()
    n, d = H.shape
    Bx, Mx = extend_basis(np.broadcast_to(U, (n,) + U.shape).copy(), np.ones((n, len(U))), q1, q2)
    Y = rng.standard_normal((n, d))
    assert np.allclose(B.proj_Rprime(Y, U, q1, q2), proj_rows(Y, Bx, Mx), atol=1e-10)


def test_proj_rprime_degenerate_h_in_R():
    rng, U, H, T, q1, q2 = _setup()
    H = H.copy()
    H[0] = 5 * U[0]   # h inside R: R' loses one dimension
    q1, q2, _ = span_basis(H, T)
    n, d = H.shape
    Bx, Mx = extend_basis(np.broadcast_to(U, (n,) + U.shape).copy(), np.ones((n, len(U))), q1, q2)
    Y = rng.standard_normal((n, d))
    P = B.proj_Rprime(Y, U, q1, q2)
    assert np.allclose(P, proj_rows(Y, Bx, Mx), atol=1e-8)
    # idempotent and orthogonal to S
    assert np.allclose(B.proj_Rprime(P, U, q1, q2), P, atol=1e-8)
    assert np.abs(B.dot(P, q1)).max() < 1e-8 and np.abs(B.dot(P, q2)).max() < 1e-8


def test_interventions_identities():
    rng, U, H, T, q1, q2 = _setup()
    s = np.linalg.norm(T, axis=1, keepdims=True) * rng.standard_normal(T.shape)
    F = B.interventions_global(s, U, q1, q2, np.random.default_rng(1), ["F1", "F2", "F3", "F4", "F6", "F1x", "F2x"])
    sin = B.proj(s, U)
    n = lambda x: np.linalg.norm(x, axis=1)  # noqa: E731
    assert np.allclose(F["F3"] + F["F4"], s)
    assert np.allclose(n(F["F6"]), n(s)) and np.allclose(B.proj(F["F6"], U), F["F6"])
    for k in ("F1", "F2", "F1x", "F2x"):
        assert np.allclose(n(F[k]), n(s)), k        # every random-completion control keeps the update norm
    assert np.allclose(B.proj(F["F1"], U), sin)      # F1 keeps the in-R part exactly
    assert np.allclose(F["F2"] - B.proj(F["F2"], U), s - sin)
    sS = B._proj_S(s, q1, q2)
    sR = B.proj_Rprime(s, U, q1, q2)
    assert np.allclose(B._proj_S(F["F1x"], q1, q2), sS) and np.allclose(B.proj_Rprime(F["F1x"], U, q1, q2), sR)
    assert np.allclose(B._proj_S(F["F2x"], q1, q2), sS)
    assert np.allclose(F["F2x"] - B._proj_S(F["F2x"], q1, q2) - B.proj_Rprime(F["F2x"], U, q1, q2), s - sS - sR)


def test_pooled_basis_matches_svd():
    rng = np.random.default_rng(3)
    G = rng.standard_normal((300, 30)) @ rng.standard_normal((30, 50))
    b = B.pooled_basis(G, kmax=20)
    Gn = G / np.linalg.norm(G, axis=1, keepdims=True)
    Vt = np.linalg.svd(Gn, full_matrices=False)[2][:20]
    assert np.allclose(np.abs(np.diag(b["U"] @ Vt.T)), 1, atol=1e-8)
    assert b["num_rank_1e-6"] == 30


def test_letter_worlds_identical_to_v1():
    from looplens.data.codebook import make_world
    from looplens.v5.data import make_world_v5
    for d in ("weekday", "month"):
        for k in (0, 7, 299):
            assert make_world_v5(d, "confirm5", k) == make_world(d, "confirm5", k)
    w = make_world_v5("month", "confirm5", 3, "words")
    assert len(set(w["mapping"].values())) == 12 and not set(w["mapping"].values()) & set("BCDFGHJKLMNPQRSTVWXYZ")


def test_editor_output_basis_spans_rrr_output():
    from looplens.editors.rrr import RRRSolver
    rng = np.random.default_rng(5)
    X = rng.standard_normal((80, 12))
    Y = X @ rng.standard_normal((12, 12)) * 0.3 + rng.standard_normal((80, 12)) * 0.1
    ob = B.editor_output_basis(X, Y, 1e-2, kmax=4)
    ed = RRRSolver(X, Y=Y).fit(1e-2, [4])[4]
    R = ed.right / np.linalg.norm(ed.right, axis=1, keepdims=True)
    assert np.allclose(np.linalg.svd(R @ ob["U"].T, compute_uv=False), 1, atol=1e-6)


def test_unique_ks_dedups_class_subset_worlds():
    from looplens.data.templates import CLASSES
    from looplens.v5.data import make_world_v5, unique_ks, world_sig
    C = CLASSES["weekday"]
    cls = lambda k: [C[(k + m) % 7] for m in range(2)]  # noqa: E731
    tr, seen = unique_ks("weekday", "edtraindim", 60, cls)
    te, _ = unique_ks("weekday", "confirm5dim", 100, cls, exclude=seen)
    sig_tr = {world_sig(make_world_v5("weekday", "edtraindim", k, "letters", cls(k))) for k in tr}
    sig_te = [world_sig(make_world_v5("weekday", "confirm5dim", k, "letters", cls(k))) for k in te]
    assert len(sig_tr) == 60 and len(set(sig_te)) == 100 and not sig_tr & set(sig_te)
    assert all(len(make_world_v5("weekday", "confirm5dim", k, "letters", cls(k))["mapping"]) == 2 for k in te[:5])


def test_manifest_dim_ks_reproducible():
    import json
    from pathlib import Path
    from looplens.data.templates import CLASSES
    from looplens.v5.data import unique_ks
    p = Path(__file__).resolve().parents[1] / "manifests/pilot_v5_confirm_manifest.json"
    if not p.exists():
        return
    man = json.loads(p.read_text())
    C = CLASSES["month"]
    cls = lambda k: [C[(k + m) % 12] for m in range(4)]  # noqa: E731
    tr, seen = unique_ks("month", "edtraindim", 150, cls)
    te, _ = unique_ks("month", "confirm5dim", 300, cls, exclude=seen)
    assert man["dim_ks"]["month|4"] == {"train": tr, "test": te}
