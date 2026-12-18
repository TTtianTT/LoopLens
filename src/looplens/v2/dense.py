"""Dense (non-looped) reference adapter for Stage 12 (Qwen2.5-1.5B, revision pinned).

Reuses LoopHookManager with T = 1: each decoder layer fires once, site (1, l) = output of layer l, (1, 'post') =
final norm. Depth is split into quarters: 'quarter boundary' q = output of layer round(q*L/4) (q = 1..4; q = 4 is
terminal) and 'mid-quarter' q = output of layer round((q - 0.5)*L/4), mirroring Ouro's loop boundaries and
relative layer 12. Logits = lm_head(final-norm state) at the answer position.
"""
from __future__ import annotations

import torch

from ..models.loop_hooks import LoopHookManager
from ..models.ouro_adapter import Batch

QWEN_ID = "Qwen/Qwen2.5-1.5B"
QWEN_REV = "8faed761d45a263340a0528343f099c05c9a4323"


class DenseAdapter:
    is_dense = True

    def __init__(self, model_id=QWEN_ID, revision=QWEN_REV, device="cuda", dtype=torch.bfloat16):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device, self.dtype = device, dtype
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=dtype,
                                                          attn_implementation="sdpa").to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.core = self.model.model
        self.T = 1
        self.L = int(self.model.config.num_hidden_layers)
        self.d = int(self.model.config.hidden_size)
        self.hooks = LoopHookManager(self.core.layers, self.core.norm, 1)
        self.model_id, self.revision = model_id, revision

    def site_layers(self):
        L = self.L
        end = {q: round(q * L / 4) for q in (1, 2, 3, 4)}
        mid = {q: round((q - 0.5) * L / 4) for q in (1, 2, 3, 4)}
        return end, mid

    def collate(self, ids):
        n = max(len(x) for x in ids)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        input_ids = torch.full((len(ids), n), pad, dtype=torch.long)
        mask = torch.zeros((len(ids), n), dtype=torch.long)
        for i, x in enumerate(ids):
            input_ids[i, : len(x)] = torch.tensor(x)
            mask[i, : len(x)] = 1
        lengths = mask.sum(1)
        return Batch(input_ids, mask, lengths, lengths - 1)

    @torch.no_grad()
    def dense_forward(self, batch, interventions=(), capture=None, logit_pos=None):
        ids = batch.input_ids.to(self.device)
        am = batch.attention_mask.to(self.device)
        with self.hooks.instrument(interventions, capture):
            out = self.core(input_ids=ids, attention_mask=am, use_cache=False)
            counts = self.hooks.check_counts()
        assert counts["ok"], counts
        for iv in interventions:
            assert iv.fired == 1
        lp = (batch.last_pos if logit_pos is None else logit_pos).to(self.device)
        h = out.last_hidden_state[torch.arange(len(lp), device=self.device), lp]
        return self.model.lm_head(h).float()
