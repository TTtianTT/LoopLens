"""GPU-hour ledger from Slurm accounting (all LoopLens jobs since project start)."""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
out = subprocess.run(["sacct", "-S", "2026-12-18T10:00:00", "-X", "-P", "-n", "--format=JobID,JobName,State,Elapsed,ElapsedRaw,AllocTRES,NodeList,Start,End"],
                     capture_output=True, text=True).stdout.strip().splitlines()
jobs, tot = [], 0.0
for ln in out:
    jid, name, state, el, elraw, tres, node, start, end = ln.split("|")
    if not (name.startswith("ll-") or name.startswith("looplens")):
        continue
    g = 0
    for t in tres.split(","):
        if t.startswith("gres/gpu=") or t.startswith("gres/gpu:"):
            g = int(t.split("=")[-1])
    gh = g * int(elraw) / 3600
    tot += gh
    jobs.append(dict(job=jid, name=name, state=state, elapsed=el, gpus=g, gpu_hours=round(gh, 4), node=node, start=start, end=end))
res = {"budget_gpu_hours": 16, "used_gpu_hours": round(tot, 3), "n_jobs": len(jobs), "jobs": jobs,
       "note": "includes job 86267 (foreground srun that hung at task launch, cancelled after ~10 min)"}
(ROOT / "results/pilot_v1/budget.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "jobs"}))
for j in jobs: print(j["job"], j["name"], j["state"], j["elapsed"], j["gpu_hours"])
