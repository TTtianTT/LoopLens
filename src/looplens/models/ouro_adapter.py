"""Ouro-1.4B adapter: loading, batching, readout control and loop instrumentation.

Readout policy (fixed for all experiments): full 4 loops, ``use_cache=False``,
``exit_at_step=T-1`` (final loop), ``use_weighted_exit=False``. Logits therefore
come from ``lm_head(post-norm state of loop T)``. No weights are modified and the
cached model source is never edited.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from .loop_hooks import Capture, Intervention, LoopHookManager

MODEL_ID = "ByteDance/Ouro-1.4B"
MODEL_REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"


@dataclass
class Batch:
    input_ids: torch.Tensor  # [B, T] right-padded
    attention_mask: torch.Tensor  # [B, T]
    lengths: torch.Tensor  # [B]
    last_pos: torch.Tensor  # [B] index of last real token


class OuroAdapter:
    def __init__(self, device: str = "cuda", dtype=torch.bfloat16, attn_implementation: str = "sdpa",
                 model_id: str = MODEL_ID, revision: str = MODEL_REVISION):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # ESEP lesson: cuDNN SDPA has no valid execution plan on B300 for some shapes.
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = device
        self.dtype = dtype
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, trust_remote_code=True, torch_dtype=dtype,
            attn_implementation=attn_implementation,
        ).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.core = self.model.model
        self.T = int(self.core.total_ut_steps)
        self.L = int(self.model.config.num_hidden_layers)
        self.d = int(self.model.config.hidden_size)
        self.hooks = LoopHookManager(self.core.layers, self.core.norm, self.T)
        self.attn_implementation = self.model.config._attn_implementation
        self.model_id, self.revision = model_id, revision

    # ------------------------------------------------------------------
    def encode(self, texts: Sequence[str], add_bos: bool = False) -> Batch:
        ids = [self.tok.encode(t) for t in texts]
        if add_bos:
            ids = [[self.tok.bos_token_id] + x for x in ids]
        return self.collate(ids)

    def collate(self, ids: Sequence[Sequence[int]]) -> Batch:
        n = max(len(x) for x in ids)
        pad = self.tok.eos_token_id  # tokenizer has no pad token; masked out anyway
        input_ids = torch.full((len(ids), n), pad, dtype=torch.long)
        mask = torch.zeros((len(ids), n), dtype=torch.long)
        for i, x in enumerate(ids):
            input_ids[i, : len(x)] = torch.tensor(x)
            mask[i, : len(x)] = 1
        lengths = mask.sum(1)
        return Batch(input_ids, mask, lengths, lengths - 1)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, batch: Batch, interventions: Sequence[Intervention] = (),
                capture: Optional[Capture] = None, logit_pos: Optional[torch.Tensor] = None,
                full_logits: bool = False, check: bool = True):
        """Run one instrumented forward. Returns dict with logits at ``logit_pos``
        (default: last real token) as float32 CPU [B, V], hook counts and captures."""
        ids = batch.input_ids.to(self.device)
        am = batch.attention_mask.to(self.device)
        with self.hooks.instrument(interventions, capture):
            out = self.model(input_ids=ids, attention_mask=am, use_cache=False,
                             exit_at_step=self.T - 1, use_weighted_exit=False)
            counts = self.hooks.check_counts()
        if check:
            assert counts["ok"], counts
            for iv in interventions:
                assert iv.fired == 1, f"intervention at {iv.site} fired {iv.fired} times"
        logits = out.logits
        res = {"counts": counts}
        if full_logits:
            res["logits_full"] = logits.float().cpu()
        lp = batch.last_pos if logit_pos is None else logit_pos
        res["logits"] = logits[torch.arange(len(lp)), lp.to(self.device)].float().cpu()
        if capture is not None:
            res["captures"] = capture.out
        return res

    # ------------------------------------------------------------------
    @torch.no_grad()
    def reference_forward(self, batch: Batch, record_sites=()):
        """Independent re-implementation of OuroModel.forward's loop (no hooks),
        used only to audit hook placement. Returns final logits [B,T,V] and a dict
        of full states at requested sites."""
        from transformers.masking_utils import create_causal_mask

        core = self.core
        ids = batch.input_ids.to(self.device)
        am = batch.attention_mask.to(self.device)
        h = core.embed_tokens(ids)
        cache_position = torch.arange(h.shape[1], device=h.device)
        position_ids = cache_position.unsqueeze(0)
        mask = create_causal_mask(config=core.config, input_embeds=h, attention_mask=am,
                                  cache_position=cache_position, past_key_values=None,
                                  position_ids=position_ids)
        pe = core.rotary_emb(h, position_ids)
        rec = {}
        want = set(record_sites)
        for t in range(1, self.T + 1):
            for l, layer in enumerate(core.layers):
                h = layer(h, attention_mask=mask, position_ids=position_ids, past_key_value=None,
                          use_cache=False, cache_position=cache_position, position_embeddings=pe,
                          current_ut=t - 1)
                if (t, l + 1) in want:
                    rec[(t, l + 1)] = h.float().cpu()
            h = core.norm(h)
            if (t, "post") in want:
                rec[(t, "post")] = h.float().cpu()
        logits = self.model.lm_head(h)
        return logits.float().cpu(), rec


def environment_record(adapter: Optional[OuroAdapter] = None) -> dict:
    import platform
    import subprocess

    import transformers

    rec = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    if torch.cuda.is_available():
        rec["gpu"] = torch.cuda.get_device_name(0)
        rec["gpu_count_visible"] = torch.cuda.device_count()
        try:
            rec["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip().splitlines()[0]
        except Exception:
            pass
    if adapter is not None:
        rec.update({"model_id": adapter.model_id, "model_revision": adapter.revision,
                    "dtype": str(adapter.dtype), "attn_implementation": adapter.attn_implementation,
                    "T": adapter.T, "L": adapter.L, "d": adapter.d})
    return rec
