"""Per-loop logit-lens readout for implicit prompts (CPU; no forward passes).

Ouro computes per-step logits as lm_head(post-norm state of loop t). We apply the frozen lm_head to the stored
post-norm states at the last prompt token (Plast) for every loop, and ask whether the answer (successor) or the
mentioned word is preferred. This separates "answer is decodable by a trained probe" (Stage 2; ambiguous because
the answer is a bijection of the mentioned word) from "the model's own readout already emits the answer".
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from safetensors import safe_open
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.data.load import DomainData  # noqa: E402
from looplens.data.templates import CLASSES  # noqa: E402
from looplens.evaluation.stats import cluster_boot  # noqa: E402
from looplens.models.ouro_adapter import MODEL_REVISION  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SNAP = Path(f"/dataset1/zailong/cache/huggingface/hub/models--ByteDance--Ouro-1.4B/snapshots/{MODEL_REVISION}")
OUT = ROOT / "results/pilot_v1/stage2"
torch.set_num_threads(8)
with safe_open(str(SNAP / "model.safetensors"), "pt") as f:
    W = f.get_tensor("lm_head.weight").float()  # [V, d]
tok = AutoTokenizer.from_pretrained(SNAP)
rows = []
for d in ["weekday", "month"]:
    D = DomainData(d)
    cid = []
    for c in CLASSES[d]:
        ids = tok.encode(" " + c)
        assert len(ids) == 1, (c, ids)
        cid.append(ids[0])
    cid = torch.tensor(cid)
    for split in ["train", "val", "test"]:
        idx = D.idx("implicit", split)
        y = D.labels(idx, "label_idx"); m = D.labels(idx, "input_label_idx")
        scene = np.array(D.field(idx, "scene_id"))
        for t in range(1, 5):
            H = torch.from_numpy(np.ascontiguousarray(D.X(f"it{t}_post", idx, 1))).float()
            full = H @ W.T
            cl = full[:, cid]
            pred = cl.argmax(1).numpy()
            top1 = full.argmax(1)
            p = torch.softmax(cl, 1).numpy()
            for name, v in [("class_argmax_is_answer", pred == y), ("class_argmax_is_mentioned", pred == m),
                            ("vocab_top1_is_answer", (top1 == cid[torch.from_numpy(y)]).numpy()),
                            ("vocab_top1_is_mentioned", (top1 == cid[torch.from_numpy(m)]).numpy()),
                            ("answer_prob_within_class", p[np.arange(len(y)), y]),
                            ("mentioned_prob_within_class", p[np.arange(len(y)), m])]:
                est, lo, hi = cluster_boot(v.astype(float), scene)
                rows.append(dict(domain=d, split=split, loop=t, metric=name, value=est, lo=lo, hi=hi, n=len(y)))
df = pd.DataFrame(rows)
df.to_csv(OUT / "implicit_loop_readout.csv", index=False)
t = df[df.split == "test"].pivot_table(index=["domain", "metric"], columns="loop", values="value")
print((t * 100).round(1).to_string())
