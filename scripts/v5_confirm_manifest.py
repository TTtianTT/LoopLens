"""Pilot v5: fresh confirmation worlds and duplicate checks.

confirm5 (k = 0..299 per domain; letters codes) for weekday / month / symbol / integer; the same worlds rendered with
templates T1 / T3 (Stage 27 cross-template); confirm5 worlds with the disjoint 'words' code vocabulary (Stage 27
cross-code); confirm5dim class-subset worlds (Stage 31). Every set is checked against all codebook namespaces used in
v1-v5 (calib 0-99, edtrain 0-239, test 0-299, confirm2/3/4 0-299, jacdiag 0-95, o26test 0-149) and against the v5
training sets (edtrain words 0-29, edtraindim 0-149). Writes manifests/pilot_v5_confirm_manifest.json.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from looplens.data.codebook import make_world  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.v5.data import make_world_v5, unique_ks  # noqa: E402

N = 300
USED = {"calib": range(100), "edtrain": range(240), "test": range(300), "confirm2": range(300), "confirm3": range(300),
        "confirm4": range(300), "jacdiag": range(96), "o26test": range(150)}
DIM_N = {"month": [2, 4, 6, 7, 10], "weekday": [2, 4, 6]}


def sig(w):
    return (tuple(sorted(w["mapping"].items())), tuple(w["row_order"]))


def block(d, n):
    C = CLASSES[d]
    return lambda k: [C[(k + m) % len(C)] for m in range(n)]


def check(worlds, seen):
    dups = {w["world_id"]: seen[sig(w)] for w in worlds if sig(w) in seen}
    within = len(worlds) - len({sig(w) for w in worlds})
    blob = json.dumps([[w["world_id"], w["mapping"], w["row_order"]] for w in worlds], sort_keys=True)
    return {"exact_duplicates_of_used_worlds": dups, "within_set_duplicates": within,
            "sha256": hashlib.sha256(blob.encode()).hexdigest(), "n": len(worlds)}


def main():
    man = {"namespace": "confirm5", "n_worlds": N, "checked_against": {k: [min(v), max(v)] for k, v in USED.items()},
           "created_before_any_confirm_run": True, "sets": {}}
    for d in ["weekday", "month", "symbol", "integer"]:
        seen = {}
        for ns, ks in USED.items():
            for k in ks:
                seen.setdefault(sig(make_world(d, ns, k)), []).append(f"{ns}-{k}")
        for k in range(150):
            seen.setdefault(sig(make_world_v5(d, "edtrain", k, "words")), []).append(f"edtrain-words-{k}")
        sets = {"letters": [make_world(d, "confirm5", k) for k in range(N)]}
        if d in ("weekday", "month"):
            sets["words"] = [make_world_v5(d, "confirm5", k, "words") for k in range(N)]
            for n in DIM_N[d]:
                trk, trs = unique_ks(d, "edtraindim", 150, block(d, n))
                for k in trk:
                    seen.setdefault(sig(make_world_v5(d, "edtraindim", k, "letters", block(d, n)(k))), []).append(f"edtraindim-{n}-{k}")
                tek, _ = unique_ks(d, "confirm5dim", N, block(d, n), exclude=trs)
                sets[f"dim{n}"] = [make_world_v5(d, "confirm5dim", k, "letters", block(d, n)(k)) for k in tek]
                man.setdefault("dim_ks", {})[f"{d}|{n}"] = {"train": trk, "test": tek}
        for name, ws in sets.items():
            r = check(ws, seen)
            man["sets"][f"{d}|{name}"] = r
            print(d, name, "dups", len(r["exact_duplicates_of_used_worlds"]), "within", r["within_set_duplicates"])
            assert not r["exact_duplicates_of_used_worlds"] and r["within_set_duplicates"] == 0, (d, name)
    man["templates"] = "T1 / T3 renderings of the confirm5 letters worlds (same mappings and row orders)"
    (ROOT / "manifests").mkdir(exist_ok=True)
    (ROOT / "manifests/pilot_v5_confirm_manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
