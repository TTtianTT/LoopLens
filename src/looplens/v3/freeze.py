"""Freeze / verify the Pilot v3 confirmation config (content hash + artifact and code hashes)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def sha256_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def content_hash(cfg):
    body = {k: v for k, v in cfg.items() if k != "sha256_of_content"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def verify(cfg, prefixes=None):
    """Assert the content hash and the hashes of the frozen artifacts/code (optionally only paths starting with a prefix)."""
    assert cfg.get("sha256_of_content") == content_hash(cfg), "config content hash mismatch: config edited after freeze"
    bad = []
    for sec in ("artifacts_sha256", "code_sha256"):
        for rel, h in cfg[sec].items():
            if prefixes and not any(rel.startswith(p) for p in prefixes):
                continue
            if sha256_file(ROOT / rel) != h:
                bad.append(rel)
    assert not bad, f"frozen files changed after freeze: {bad}"
    return True
