#!/bin/bash
#SBATCH --job-name=looplens
#SBATCH --partition=B300q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Usage: sbatch [--job-name=NAME] [--time=HH:MM:SS] scripts/slurm/gpu_job.sbatch scripts/xxx.py [args]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source scripts/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "CMD: $*" ; date
srun .venv/bin/python "$@"
date
