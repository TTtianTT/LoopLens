"""Pilot v3: fresh confirmation worlds and duplicate checks.

Codebook: namespace 'confirm3', k = 0..299 per domain, checked against every namespace used in v1/v2/v3
(calib 0-99, edtrain 0-239, test 0-299, confirm2 0-299, jacdiag 0-95).
Binding: namespace 'bconfirm3', k = 0..299 for the frozen (template, N), checked against bcalib 0-99 and btrain 0-239
(signature = entities in order + assignment) and for within-set duplicates.
Writes manifests/pilot_v3_confirm_manifest.json.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.codebook import make_world  # noqa: E402
from looplens.v3.binding import make_world as make_bworld  # noqa: E402

N = 300
used = {"calib": range(100), "edtrain": range(240), "test": range(300), "confirm2": range(300), "jacdiag": range(96)}


def main(template=None, n=None):
    man = {"codebook": {"namespace": "confirm3", "n_worlds": N,
                        "seed_rule": "random.Random(f'looplens-codebook/confirm3/{domain}/{k}')", "domains": {}},
           "created_before_any_confirm_run": True}
    for d in ["weekday", "month", "symbol"]:
        sig = lambda w: (tuple(sorted(w["mapping"].items())), tuple(w["row_order"]))  # noqa: E731
        seen = {}
        for ns, ks in used.items():
            for k in ks:
                seen.setdefault(sig(make_world(d, ns, k)), []).append(f"{ns}-{k}")
        worlds = [make_world(d, "confirm3", k) for k in range(N)]
        dups = {w["world_id"]: seen[sig(w)] for w in worlds if sig(w) in seen}
        maps = {s[0] for s in seen}
        same_map = sum(1 for w in worlds if sig(w)[0] in maps)
        within = len(worlds) - len({sig(w) for w in worlds})
        blob = json.dumps([[w["world_id"], w["mapping"], w["row_order"]] for w in worlds], sort_keys=True)
        man["codebook"]["domains"][d] = {"exact_duplicates_of_used_worlds": dups, "same_mapping_as_a_used_world": same_map,
                                         "within_set_duplicates": within, "sha256": hashlib.sha256(blob.encode()).hexdigest(),
                                         "world_ids": [w["world_id"] for w in worlds]}
        print(d, "exact dups", len(dups), "same mapping", same_map, "within", within)
    if template:
        n = int(n)
        bsig = lambda w: (tuple(w["entities"]), tuple(sorted(w["assign"].items())))  # noqa: E731
        seen = {}
        for ns, ks in (("bcalib", range(100)), ("btrain", range(240))):
            for k in ks:
                seen.setdefault(bsig(make_bworld(template, n, ns, k)), []).append(f"{ns}-{k}")
        worlds = [make_bworld(template, n, "bconfirm3", k) for k in range(N)]
        dups = {w["world_id"]: seen[bsig(w)] for w in worlds if bsig(w) in seen}
        within = len(worlds) - len({bsig(w) for w in worlds})
        blob = json.dumps([[w["world_id"], w["entities"], w["assign"]] for w in worlds], sort_keys=True)
        man["binding"] = {"namespace": "bconfirm3", "template": template, "n": n, "n_worlds": N,
                          "exact_duplicates_of_used_worlds": dups, "within_set_duplicates": within,
                          "n_distinct_signatures": len({bsig(w) for w in worlds}),
                          "sha256": hashlib.sha256(blob.encode()).hexdigest()}
        print("binding", template, n, "dups", len(dups), "within", within)
    (ROOT / "manifests/pilot_v3_confirm_manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
