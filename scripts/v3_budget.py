"""Pilot v3 budget / run log: sacct GPU-hours per job, peak memory, seeds, disk; sha256 manifest of git-ignored run files."""
import glob
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from looplens.v3.freeze import sha256_file  # noqa: E402

PRIOR = {"v1": 1.69, "v2": 3.78}
CAP = 5.0


def secs(t):
    d, t = (t.split("-") + [None])[:2] if "-" in t else (0, t)
    if t is None:
        t, d = d, 0
    h, m, s = (["0"] * (3 - len(t.split(":"))) + t.split(":"))
    return int(d) * 86400 + int(h) * 3600 + int(m) * 60 + float(s)


def main():
    out = subprocess.run(["sacct", "-u", subprocess.run(["whoami"], capture_output=True, text=True).stdout.strip(),
                          "-S", "2026-12-18T00:00", "-X", "-n", "-P", "--format=JobID,JobName,State,Elapsed,AllocTRES,Start,End"],
                         capture_output=True, text=True).stdout
    jobs = []
    for line in out.strip().splitlines():
        jid, name, state, el, tres, start, end = line.split("|")
        if not name.startswith("ll3-"):
            continue
        ng = 0
        for kv in tres.split(","):
            if kv.startswith("gres/gpu="):
                ng = int(kv.split("=")[1])
        jobs.append({"job": jid, "name": name, "state": state, "elapsed": el, "gpus": ng,
                     "gpu_h": ng * secs(el) / 3600, "start": start, "end": end})
    peak = {}
    for f in glob.glob(str(ROOT / "results/pilot_v3/**/*info*.json"), recursive=True):
        try:
            i = json.loads(Path(f).read_text())
        except Exception:
            continue
        e = i.get("env", {}) or {}
        jid = str(e.get("slurm_job_id", ""))
        if jid:
            peak[jid] = max(peak.get(jid, 0), float(i.get("peak_mem_gb") or 0))
    tot = sum(j["gpu_h"] for j in jobs)
    fail = [j for j in jobs if j["state"] not in ("COMPLETED", "RUNNING", "PENDING")]
    du = {p: subprocess.run(["du", "-sh", str(ROOT / p)], capture_output=True, text=True).stdout.split("\t")[0]
          for p in ("cache/pilot_v3", "results/pilot_v3", "figures/v3")}
    hf = subprocess.run(["du", "-sh", "/dataset1/zailong/cache/huggingface/hub/models--ByteDance--Ouro-2.6B"],
                        capture_output=True, text=True).stdout.split("\t")[0]
    budget = {"v3_gpu_h": tot, "cap": CAP, "remaining": CAP - tot, "cumulative_v1_v2_v3": PRIOR["v1"] + PRIOR["v2"] + tot,
              "n_jobs": len(jobs), "failed_or_cancelled": fail, "disk": {**du, "hf_cache_Ouro-2.6B (shared cache)": hf}}
    (ROOT / "results/pilot_v3/budget.json").write_text(json.dumps({**budget, "jobs": jobs, "peak_mem_gb": peak}, indent=1))
    L = ["# Pilot v3 run log", "", f"All GPU work as single-GPU `sbatch` jobs (`scripts/slurm/gpu_job.sbatch`, B300); no foreground srun.",
         "", "| job | name | state | elapsed | GPUs | GPU-h | peak mem (GB) |", "|---|---|---|---|---|---|---|"]
    for j in jobs:
        L.append(f"| {j['job']} | {j['name']} | {j['state']} | {j['elapsed']} | {j['gpus']} | {j['gpu_h']:.3f} | "
                 f"{peak.get(j['job'], float('nan')):.1f} |")
    L += ["", f"**v3 total: {tot:.2f} GPU-h** (cap {CAP}); cumulative v1 + v2 + v3 = {PRIOR['v1']} + {PRIOR['v2']} + {tot:.2f} = "
          f"{budget['cumulative_v1_v2_v3']:.2f} GPU-h.", f"Failed / cancelled jobs: {len(fail)}" + (f" ({fail})" if fail else "."),
          "", "Disk (new): " + ", ".join(f"`{k}` {v}" for k, v in budget["disk"].items()) + ".", "",
          "Seeds: control directions `seed_for(namespace, domain, site, i, j, kind)` = SeedSequence([20261219, sha256(parts)]); "
          "bootstrap seed 3101 (B = 2000); world generators `looplens-codebook/{ns}/{domain}/{k}` and "
          "`looplens-binding/{ns}/{template}/{n}/{k}`; Stage 17 fit seeds in `results/pilot_v3/stage17/fit_audit_*.json`."]
    (ROOT / "results/pilot_v3/RUN_LOG.md").write_text("\n".join(L) + "\n")
    man = {}
    for pat in ("results/pilot_v3/runs/*_runs.parquet", "results/pilot_v3/stage18/runs_*.parquet"):
        for f in sorted(glob.glob(str(ROOT / pat))):
            man[str(Path(f).relative_to(ROOT))] = {"sha256": sha256_file(f), "bytes": Path(f).stat().st_size}
    (ROOT / "results/pilot_v3/RUNS_MANIFEST.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(budget, indent=1))


if __name__ == "__main__":
    main()
