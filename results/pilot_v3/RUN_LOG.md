# Pilot v3 run log

All GPU work as single-GPU `sbatch` jobs (`scripts/slurm/gpu_job.sbatch`, B300); no foreground srun.

| job | name | state | elapsed | GPUs | GPU-h | peak mem (GB) |
|---|---|---|---|---|---|---|
| 86467 | ll3-smoke | COMPLETED | 00:00:29 | 1 | 0.008 | 5.6 |
| 86468 | ll3-bind-calib | COMPLETED | 00:00:49 | 1 | 0.014 | 3.5 |
| 86469 | ll3-val-weekday | COMPLETED | 00:01:17 | 1 | 0.021 | 5.6 |
| 86470 | ll3-val-month | COMPLETED | 00:02:41 | 1 | 0.045 | 6.9 |
| 86471 | ll3-val-symbol | COMPLETED | 00:03:04 | 1 | 0.051 | 7.5 |
| 86472 | ll3-surf-weekday | COMPLETED | 00:06:27 | 1 | 0.107 | 5.6 |
| 86473 | ll3-surf-month | COMPLETED | 00:15:08 | 1 | 0.252 | 6.9 |
| 86474 | ll3-surf-symbol | COMPLETED | 00:17:55 | 1 | 0.299 | 7.5 |
| 86477 | ll3-bind-scr2 | COMPLETED | 00:00:39 | 1 | 0.011 | 3.4 |
| 86485 | ll3-expl-weekday | COMPLETED | 00:04:10 | 1 | 0.069 | 5.6 |
| 86486 | ll3-expl-month | COMPLETED | 00:09:24 | 1 | 0.157 | 6.9 |
| 86487 | ll3-bind-expl | COMPLETED | 00:00:37 | 1 | 0.010 | 3.4 |
| 86488 | ll3-expl-symbol | COMPLETED | 00:10:34 | 1 | 0.176 | 7.5 |
| 86496 | ll3-conf-weekday | COMPLETED | 00:19:50 | 1 | 0.331 | 5.6 |
| 86497 | ll3-conf-month | COMPLETED | 00:47:50 | 1 | 0.797 | 6.9 |
| 86498 | ll3-conf-symbol | COMPLETED | 00:52:42 | 1 | 0.878 | 7.5 |
| 86499 | ll3-bind-conf | COMPLETED | 00:01:21 | 1 | 0.022 | 3.4 |
| 86502 | ll3-o26prep | COMPLETED | 00:00:54 | 1 | 0.015 | 7.3 |
| 86505 | ll3-o26run | COMPLETED | 00:05:42 | 1 | 0.095 | 9.3 |
| 86506 | ll3-qwenE | COMPLETED | 00:01:10 | 1 | 0.019 | nan |

**v3 total: 3.38 GPU-h** (cap 5.0); cumulative v1 + v2 + v3 = 1.69 + 3.78 + 3.38 = 8.85 GPU-h.
Failed / cancelled jobs: 0.

Disk (new): `cache/pilot_v3` 4.5G, `results/pilot_v3` 99M, `figures/v3` 5.2M, `hf_cache_Ouro-2.6B (shared cache)` 5.0G.

Seeds: control directions `seed_for(namespace, domain, site, i, j, kind)` = SeedSequence([20261219, sha256(parts)]); bootstrap seed 3101 (B = 2000); world generators `looplens-codebook/{ns}/{domain}/{k}` and `looplens-binding/{ns}/{template}/{n}/{k}`; Stage 17 fit seeds in `results/pilot_v3/stage17/fit_audit_*.json`.
