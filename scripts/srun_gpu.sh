#!/bin/bash
# Foreground short GPU job on one B300 (blocking). Usage: scripts/srun_gpu.sh TIME script.py [args]
set -euo pipefail
cd "$(dirname "$0")/.."
T=$1; shift
source scripts/env.sh
mkdir -p logs
srun --partition=B300q --gres=gpu:1 --cpus-per-task=8 --mem=96G --time="$T" --job-name=looplens-fg \
  .venv/bin/python "$@" 2>&1 | tee -a logs/srun_$(date +%Y%m%d_%H%M%S)_$(basename "$1" .py).log
