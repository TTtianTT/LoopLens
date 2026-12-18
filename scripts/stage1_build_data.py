"""Stage 1: build the controlled-domain dataset and manifest (CPU)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from transformers import AutoTokenizer
from looplens.data.build import build_all
from looplens.models.ouro_adapter import MODEL_ID, MODEL_REVISION

tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
man = build_all(tok, ROOT / "data/stage1", ROOT / "manifests/stage1_manifest.json", seed=42)
for d, info in man["domains"].items():
    print(d, {k: (v["n"], v["n_families"], v["n_scenes"], v["n_unique_texts"]) for k, v in info["splits"].items()},
          "prefix_identical", info["prefix_identical_fraction"])
print("manifest", man["manifest_sha256"])
