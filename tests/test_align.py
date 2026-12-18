import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from looplens.alignment.align import cycle_error, fit_all, rel_mse, reverse_of  # noqa: E402


def test_alignment_ladder_recovers_known_maps():
    rng = np.random.default_rng(0)
    n, d = 2000, 16
    Hj = rng.normal(size=(n, d)) * np.linspace(0.5, 3, d) + 5.0
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    Hi = 2.0 * (Hj - Hj.mean(0)) @ Q + 1.0  # similarity transform
    tr, va = slice(0, 1500), slice(1500, None)
    m = fit_all(Hj[tr], Hi[tr], Hj[va], Hi[va], lowranks=[4, 16])
    assert rel_mse(m["A4"], Hj[va], Hi[va]) < 1e-12
    assert abs(m["A4"].info["scale"] - 2.0) < 1e-9
    assert rel_mse(m["A5"], Hj[va], Hi[va]) < 1e-3
    # identity / centering cannot fit a rotation
    assert rel_mse(m["A1"], Hj[va], Hi[va]) > 0.5
    # exact inverse for the orthogonal map
    B = reverse_of("A4", m["A4"], {})
    assert cycle_error(m["A4"], B, Hj[va]) < 1e-12
    # delta transfer uses only the linear part: no bias re-added
    D = rng.normal(size=(5, d))
    assert np.allclose(B.lin(m["A4"].lin(D)), D)
    # shuffled pairs destroy the map
    perm = rng.permutation(1500)
    ms = fit_all(Hj[tr], Hi[tr][perm], Hj[va], Hi[va], methods=("A4",))
    assert rel_mse(ms["A4"], Hj[va], Hi[va]) > 0.9
