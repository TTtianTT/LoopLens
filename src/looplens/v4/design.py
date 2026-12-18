"""Pilot v4 designs: Stage 21 transition schedule / donors and Stage 22 held-out class-edge graph.

Everything is a deterministic function of (domain, world id, class) and fixed seed strings, so the same
recipient item always gets the same B, C, D and donor world, independent of outcomes.
"""
from __future__ import annotations

import itertools

import numpy as np

from ..data.templates import CLASSES, successor_map
from ..v3.controls import seed_for

N_DONOR_WORLDS = 192  # edtrain 0-191


def cyc_dist(a, b, n):
    d = (b - a) % n
    return min(d, n - d)


def derangement(domain):
    """Fixed random permutation pi with pi(A) not in {A, succ(A), pred(A)} (seed 'v4-perm-<domain>')."""
    cls = CLASSES[domain]
    n = len(cls)
    rng = np.random.default_rng(seed_for("v4-perm", domain))
    for _ in range(100000):
        p = rng.permutation(n)
        if all(cyc_dist(a, p[a], n) >= 2 for a in range(n)):
            return {cls[a]: cls[p[a]] for a in range(n)}
    raise RuntimeError("no derangement found")


def s21_schedule(domain, world_id, k):
    """For every source class A of one world: target B (type succ / perm / far), donor classes C, D, donor world.
    Type tau = (index(A) + k) mod 3 balances types across classes and worlds."""
    cls = CLASSES[domain]
    n = len(cls)
    succ = successor_map(domain)
    pi = derangement(domain)
    out = []
    for a, A in enumerate(cls):
        rng = np.random.default_rng(seed_for("v4-s21", domain, world_id, A))
        tau = (a + k) % 3
        if tau == 0:
            B = succ[A]
        elif tau == 1:
            B = pi[A]
        else:
            far = [cls[b] for b in range(n) if cyc_dist(a, b, n) >= 2 and cls[b] != pi[A]]
            B = far[rng.integers(len(far))]
        rest = [x for x in cls if x not in (A, B)]
        C = rest[rng.integers(len(rest))]
        rest2 = [x for x in rest if x != C]
        D = rest2[rng.integers(len(rest2))]
        dw = int(rng.integers(N_DONOR_WORLDS))
        out.append({"A": A, "B": B, "C": C, "D": D, "tau": ["succ", "perm", "far"][tau],
                    "dist": cyc_dist(a, cls.index(B), n), "donor_world": dw})
    return out


# ----------------------------------------------------------------------------- Stage 22 graph
def _paths(train, A, B, length):
    """All simple class paths A -> ... -> B with `length` edges, every edge in `train` (set of ordered pairs)."""
    nodes = sorted({x for e in train for x in e})
    res = []
    for mid in itertools.permutations([x for x in nodes if x not in (A, B)], length - 1):
        seq = (A,) + mid + (B,)
        if all((seq[q], seq[q + 1]) in train for q in range(length)):
            res.append(mid)
    return res


def graph_split(domain, frac=1 / 3, max_tries=20000):
    """Hold out ~frac of unordered class pairs (both directions = test edges). Constraints: every test edge has >= 2
    two-step and >= 1 three-step paths through training edges; every class is in >= 2 training pairs; held-out pairs
    contain both successor and non-successor pairs. Returns dict with train / test ordered edges."""
    cls = CLASSES[domain]
    n = len(cls)
    pairs = list(itertools.combinations(range(n), 2))
    n_hold = int(round(frac * len(pairs)))
    rng = np.random.default_rng(seed_for("v4-graph", domain))
    for t in range(max_tries):
        hold = [pairs[q] for q in rng.choice(len(pairs), n_hold, replace=False)]
        adj = [p for p in hold if cyc_dist(p[0], p[1], n) == 1]
        if not adj or len(adj) == len(hold):
            continue
        hs = set(hold)
        train = {(cls[a], cls[b]) for a, b in pairs if (a, b) not in hs} | {(cls[b], cls[a]) for a, b in pairs if (a, b) not in hs}
        deg = {c: 0 for c in cls}
        for a, b in pairs:
            if (a, b) not in hs:
                deg[cls[a]] += 1
                deg[cls[b]] += 1
        if min(deg.values()) < 2:
            continue
        test = [(cls[a], cls[b]) for a, b in hold] + [(cls[b], cls[a]) for a, b in hold]
        ok = True
        p2, p3 = {}, {}
        for A, B in test:
            p2[(A, B)] = _paths(train, A, B, 2)
            if len(p2[(A, B)]) < 2:
                ok = False
                break
            p3[(A, B)] = _paths(train, A, B, 3)
            if len(p3[(A, B)]) < 1:
                ok = False
                break
        if ok:
            return {"domain": domain, "try": t, "held_out_pairs": [(cls[a], cls[b]) for a, b in hold],
                    "train": sorted(train), "test": sorted(test),
                    "paths2": {f"{A}>{B}": [list(m) for m in v] for (A, B), v in p2.items()},
                    "paths3": {f"{A}>{B}": [list(m) for m in v] for (A, B), v in p3.items()},
                    "test_is_successor": {f"{A}>{B}": successor_map(domain)[A] == B for A, B in test}}
    raise RuntimeError("no valid split")


def s22_cases(domain, world_id, k, split):
    """One test edge per source class A that has test edges (rotation by world index), with path choices."""
    cls = CLASSES[domain]
    test = split["test"]
    train = {tuple(e) for e in split["train"]}
    out = []
    for a, A in enumerate(cls):
        cand = sorted(B for (X, B) in map(tuple, test) if X == A)
        if not cand:
            continue
        B = cand[(k + a) % len(cand)]
        rng = np.random.default_rng(seed_for("v4-s22", domain, world_id, A))
        p2 = split["paths2"][f"{A}>{B}"]
        p3 = split["paths3"][f"{A}>{B}"]
        C = p2[rng.integers(len(p2))][0]
        CD = p3[rng.integers(len(p3))]
        # inconsistent path: A->C (training) + C'->B (training), C' != C, C' != A
        cprime = [X for X in cls if X not in (A, B, C) and (X, B) in train]
        Cp = cprime[rng.integers(len(cprime))]
        w = rng.choice(N_DONOR_WORLDS, 6, replace=False)
        # random training edges (two pairs, two instances) that do not form an A->...->B path
        rnd = []
        tr = sorted(train)
        while len(rnd) < 2:
            e1, e2 = tr[rng.integers(len(tr))], tr[rng.integers(len(tr))]
            if e1[0] == A and e1[1] == e2[0] and e2[1] == B:
                continue
            rnd.append((e1, e2, int(rng.integers(N_DONOR_WORLDS)), int(rng.integers(N_DONOR_WORLDS))))
        out.append({"A": A, "B": B, "C": C, "C3a": CD[0], "C3b": CD[1], "Cprime": Cp,
                    "w2": int(w[5]), "w1a": int(w[0]), "w1b": int(w[1]), "w3a": int(w[2]), "w3b": int(w[3]), "w3c": int(w[4]),
                    "rnd": rnd, "is_successor": bool(split["test_is_successor"][f"{A}>{B}"])})
    return out
