"""Pilot v4: fresh confirmation worlds 'confirm4' (k = 0..299 per domain) and duplicate checks against every codebook
namespace used in v1-v4 (calib 0-99, edtrain 0-239, test 0-299, confirm2 0-299, confirm3 0-299, jacdiag 0-95,
o26test 0-149). The same worlds serve Ouro-1.4B (Stages 20-23) and Ouro-2.6B (Stage 24).
Also records the Stage 21 schedule / Stage 22 graph split (pure functions of the seed strings) and their hashes.
Writes manifests/pilot_v4_confirm_manifest.json.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.codebook import make_world  # noqa: E402
from looplens.v4.design import derangement, graph_split, s21_schedule  # noqa: E402

N = 300
used = {"calib": range(100), "edtrain": range(240), "test": range(300), "confirm2": range(300), "confirm3": range(300),
        "jacdiag": range(96), "o26test": range(150)}


def main():
    man = {"codebook": {"namespace": "confirm4", "n_worlds": N,
                        "seed_rule": "random.Random(f'looplens-codebook/confirm4/{domain}/{k}')", "domains": {}},
           "checked_against": {k: [min(v), max(v)] for k, v in used.items()}, "created_before_any_confirm_run": True,
           "designs": {}}
    sig = lambda w: (tuple(sorted(w["mapping"].items())), tuple(w["row_order"]))  # noqa: E731
    for d in ["weekday", "month", "symbol"]:
        seen = {}
        for ns, ks in used.items():
            for k in ks:
                seen.setdefault(sig(make_world(d, ns, k)), []).append(f"{ns}-{k}")
        worlds = [make_world(d, "confirm4", k) for k in range(N)]
        dups = {w["world_id"]: seen[sig(w)] for w in worlds if sig(w) in seen}
        maps = {s[0] for s in seen}
        same_map = sum(1 for w in worlds if sig(w)[0] in maps)
        within = len(worlds) - len({sig(w) for w in worlds})
        blob = json.dumps([[w["world_id"], w["mapping"], w["row_order"]] for w in worlds], sort_keys=True)
        man["codebook"]["domains"][d] = {"exact_duplicates_of_used_worlds": dups, "same_mapping_as_a_used_world": same_map,
                                         "within_set_duplicates": within, "sha256": hashlib.sha256(blob.encode()).hexdigest(),
                                         "world_ids": [w["world_id"] for w in worlds]}
        print(d, "exact dups", len(dups), "same mapping", same_map, "within", within)
        assert not dups and within == 0
        if d != "symbol":
            sch = [s21_schedule(d, w["world_id"], k) for k, w in enumerate(worlds)]
            sp = graph_split(d)
            man["designs"][d] = {"derangement": derangement(d),
                                 "s21_schedule_sha256": hashlib.sha256(json.dumps(sch, sort_keys=True).encode()).hexdigest(),
                                 "s21_type_counts": {t: sum(c["tau"] == t for s in sch for c in s) for t in ("succ", "perm", "far")},
                                 "s22_held_out_pairs": sp["held_out_pairs"], "s22_n_train_edges": len(sp["train"]),
                                 "s22_n_test_edges": len(sp["test"]),
                                 "s22_split_sha256": hashlib.sha256(json.dumps(sp, sort_keys=True).encode()).hexdigest()}
            print(d, man["designs"][d]["s21_type_counts"], "held-out pairs", sp["held_out_pairs"])
    (ROOT / "manifests/pilot_v4_confirm_manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
