"""Assemble results/pilot_v1/RUN_LOG.md: every GPU job (command, Slurm id, node, wall time, GPU-h, peak GPU memory
where the script recorded it) plus the CPU analysis steps with their logs. Peak memory = torch.cuda.max_memory_allocated."""
import json, re, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/budget.py")], check=True, capture_output=True)
B = json.loads((ROOT / "results/pilot_v1/budget.json").read_text())
peak = {}
for f in list((ROOT / "results").rglob("*.json")) + list((ROOT / "cache").rglob("*.json")):
    try:
        s = f.read_text()
    except Exception:
        continue
    for m in re.finditer(r'"slurm_job_id": "(\d+)"', s):
        pm = re.search(r'"peak_mem_gb": ([0-9.]+)', s) or re.search(r'"peak_mem_GB": ([0-9.]+)', s)
        if pm:
            peak.setdefault(m.group(1), (float(pm.group(1)), f.relative_to(ROOT)))
cmd = {}
for f in (ROOT / "logs").glob("slurm-*.out"):
    jid = f.stem.split("-")[-1]
    m = re.search(r"^CMD: (.*)$", f.read_text(), re.M)
    if m:
        cmd[jid] = (m.group(1), f.relative_to(ROOT))
L = ["# Pilot v1 run log\n", f"GPU budget 16 GPU-h; used **{B['used_gpu_hours']:.2f} GPU-h** over {B['n_jobs']} Slurm jobs "
     "(partition B300q, 1 GPU each; from `sacct`, `scripts/budget.py`).\n",
     "| job | name | command | state | wall | GPU-h | peak GPU mem (GB) | log |", "|---|---|---|---|---|---|---|---|"]
for j in B["jobs"]:
    c, lg = cmd.get(j["job"], ("foreground srun attempt (hung at task launch, cancelled)" if j["job"] == "86267" else "?", "—"))
    pk = f"{peak[j['job']][0]:.2f}" if j["job"] in peak else "not recorded"
    L.append(f"| {j['job']} | {j['name']} | {('`' + c + '`') if j['job'] in cmd else c} | {j['state']} | {j['elapsed']} | {j['gpu_hours']:.3f} | {pk} | {lg} |")
L += ["\n## CPU steps (login node, no GPU; ≤16 threads each)\n",
      "| step | command | log |", "|---|---|---|",
      "| Stage 1 data | `scripts/stage1_build_data.py` | manifests/stage1_manifest.json |",
      "| Stage 2 probes | `scripts/stage2_probes.py` | logs/stage2_all.log |",
      "| Stage 2 implicit loop readout | `scripts/stage2_implicit_readout.py` | stdout |",
      "| Stage 3 editors | `scripts/stage3_editors.py weekday month integer symbol` | logs/stage3_all.log |",
      "| Stage 3 λ-grid sensitivity | `LOOPLENS_LAMGRID=1e-3,…,100 LOOPLENS_SEEDS=42 LOOPLENS_TAG=lamwide scripts/stage3_editors.py weekday month` | logs/stage3_lamwide.log |",
      "| Stage 4 editor/reader fit | `scripts/stage4_fit.py weekday month symbol`; `… integer` | logs/stage4_fit.log, logs/stage4_fit_integer.log |",
      "| Stage 5 geometry | `scripts/stage5_geometry.py` (restarted once after an SVD non-convergence; fixed with gesvd fallback) | logs/stage5.log |",
      "| Stage 6 corpus | `scripts/stage6_build_corpus.py` | manifests/stage6_corpus_manifest.json |",
      "| Stage 6 alignment fit + eval | `scripts/stage6_align_eval.py weekday month integer symbol` | logs/stage6_align.log |",
      "| Summaries / figures | `scripts/run_all.sh analyze` | — |",
      "\n## Failures and exclusions\n",
      "* Job 86267: foreground `srun` from the login node hung at task launch (~10 min allocated, no work done); switched to `sbatch`.",
      "* Stage 5 first attempt: `LinAlgError: SVD did not converge` (numpy gesdd) on P2 edit deltas; added scipy gesvd fallback, reran.",
      "* Stage 0 test I first version compared `exit_threshold=None` against default; vacuous because config threshold = 1.0 overrides it; replaced by a manual weighted-mixture comparison.",
      "* Stage 4 exclusions: queries whose counterfactual partner differs in token length / prefix up to the query token are excluded "
      "(`valid_pair`; counts in `stage4/test_info_*.json` → `n_valid_pairs`); clean-gated metrics use only items with both clean source "
      "and clean counterfactual correct (`eligible`).",
      "* Stage 1 exclusions: none needed (prefix identical across classes in 100% of samples; see manifest).",
      "* Stage 6 corpus: 13,408 of 14,908 scanned WikiText documents excluded for containing capitalised weekday/month names or template fragments."]
(ROOT / "results/pilot_v1/RUN_LOG.md").write_text("\n".join(L) + "\n")
print("\n".join(L[:20]))
