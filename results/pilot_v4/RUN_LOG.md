# Pilot v4 run log

All GPU work as single-GPU `sbatch` jobs (`scripts/slurm/gpu_job.sbatch`, B300); no foreground srun.

| job | name | state | elapsed | GPUs | GPU-h | peak mem (GB) |
|---|---|---|---|---|---|---|
| 86521 | ll4-smoke-wd | COMPLETED | 00:00:33 | 1 | 0.009 | 5.6 |
| 86522 | ll4-exp-weekday | COMPLETED | 00:05:06 | 1 | 0.085 | 5.6 |
| 86523 | ll4-exp-month | COMPLETED | 00:11:26 | 1 | 0.191 | 6.9 |
| 86524 | ll4-s23smoke | COMPLETED | 00:01:09 | 1 | 0.019 | 41.0 |
| 86525 | ll4-o26prep | COMPLETED | 00:01:16 | 1 | 0.021 | 9.3 |
| 86526 | ll4-o26exp-weekday | COMPLETED | 00:01:35 | 1 | 0.026 | 8.0 |
| 86527 | ll4-o26exp-month | COMPLETED | 00:03:31 | 1 | 0.059 | 9.3 |
| 86528 | ll4-prep14 | FAILED | 00:00:00 | 1 | 0.000 | nan |
| 86529 | ll4-prep14-weekday | COMPLETED | 00:00:24 | 1 | 0.007 | 0.0 |
| 86530 | ll4-prep14-month | COMPLETED | 00:00:25 | 1 | 0.007 | 0.0 |
| 86531 | ll4-prep14-symbol | COMPLETED | 00:00:27 | 1 | 0.007 | 0.0 |
| 86532 | ll4-s23exp-weekday | COMPLETED | 00:02:05 | 1 | 0.035 | 41.0 |
| 86533 | ll4-s23exp-month | COMPLETED | 00:05:11 | 1 | 0.086 | 60.3 |
| 86536 | ll4-cf-wd | COMPLETED | 00:19:01 | 1 | 0.317 | 5.6 |
| 86537 | ll4-cf-mo-s20 | COMPLETED | 00:34:20 | 1 | 0.572 | 6.9 |
| 86538 | ll4-cf-mo-s2122 | COMPLETED | 00:12:38 | 1 | 0.211 | 6.9 |
| 86539 | ll4-cf-sy | COMPLETED | 00:07:09 | 1 | 0.119 | 7.5 |
| 86540 | ll4-cf-o26-wd | COMPLETED | 00:05:55 | 1 | 0.099 | 8.0 |
| 86541 | ll4-cf-o26-mo | COMPLETED | 00:14:20 | 1 | 0.239 | 9.3 |
| 86542 | ll4-cf-s23-wd | COMPLETED | 00:09:47 | 1 | 0.163 | 41.0 |
| 86543 | ll4-cf-s23-mo | COMPLETED | 00:26:27 | 1 | 0.441 | 60.3 |

**v4 total: 2.71 GPU-h** (cap 4.0); cumulative v1 + v2 + v3 + v4 = 1.69 + 3.78 + 3.38 + 2.71 = 11.56 GPU-h.
Failed / cancelled jobs: 1 ([{'job': '86528', 'name': 'll4-prep14', 'state': 'FAILED', 'elapsed': '00:00:00', 'gpus': 1, 'gpu_h': 0.0, 'start': '2026-12-18T20:39:51', 'end': '2026-12-18T20:39:51'}])

Disk (new): `cache/pilot_v4` 764M, `results/pilot_v4` 386M, `figures/v4` 2.6M.

Seeds: control directions `seed_for(namespace, domain, site, i, j, kind)` = SeedSequence([20261219, sha256(parts)]); bootstrap seed 3101 (B = 2000); world generator `looplens-codebook/{ns}/{domain}/{k}`; Stage 21 schedule `seed_for('v4-s21', domain, world, A)`, derangement `seed_for('v4-perm', domain)`; Stage 22 split `seed_for('v4-graph', domain)`, cases `seed_for('v4-s22', domain, world, A)`.
