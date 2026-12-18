"""Pilot v2: generate the fresh confirmation worlds (namespace 'confirm2', k = 0..299) and check that no
world duplicates a calibration / editor-train / validation / v1-test / Jacobian-diagnostic world.
Writes manifests/pilot_v2_confirm_manifest.json (world ids, mappings, row orders, hash)."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.codebook import make_world  # noqa: E402

N = 300
used = {"calib": range(100), "edtrain": range(240), "test": range(300), "jacdiag": range(96)}
man = {"namespace": "confirm2", "n_worlds": N, "seed_rule": "random.Random(f'looplens-codebook/confirm2/{domain}/{k}')",
       "created_before_any_confirm_run": True, "domains": {}}
for d in ["weekday", "month", "symbol", "integer"]:
    sig = lambda w: (tuple(sorted(w["mapping"].items())), tuple(w["row_order"]))
    seen = {}
    for ns, ks in used.items():
        for k in ks:
            seen.setdefault(sig(make_world(d, ns, k)), []).append(f"{ns}-{k}")
    worlds = [make_world(d, "confirm2", k) for k in range(N)]
    dups = {w["world_id"]: seen[sig(w)] for w in worlds if sig(w) in seen}
    mapping_only = sum(1 for w in worlds if any(tuple(sorted(w["mapping"].items())) == s[0] for s in seen))
    within = len(worlds) - len({sig(w) for w in worlds})
    blob = json.dumps([[w["world_id"], w["mapping"], w["row_order"]] for w in worlds], sort_keys=True)
    man["domains"][d] = {"world_ids": [w["world_id"] for w in worlds], "exact_duplicates_of_used_worlds": dups,
                         "same_mapping_as_a_used_world": mapping_only, "within_set_duplicates": within,
                         "sha256": hashlib.sha256(blob.encode()).hexdigest(),
                         "worlds": [{"id": w["world_id"], "mapping": w["mapping"], "row_order": w["row_order"]} for w in worlds]}
    print(d, "exact dups", len(dups), "same mapping as used", mapping_only, "within", within)
(ROOT / "manifests/pilot_v2_confirm_manifest.json").write_text(json.dumps(man, indent=1))
