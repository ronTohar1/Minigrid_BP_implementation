#!/bin/bash
#SBATCH --job-name=bpm-train
#SBATCH --account=achiya
#SBATCH --partition=main
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00
#SBATCH --output=%x-%j.out
# Usage (from the repo clone, with BPM_OUTPUT_DIR set or in .env):
#   sbatch --output=$BPM_OUTPUT_DIR/slurm/%x-%j.out scripts/slurm/train.sbatch --config configs/experiments/X.yaml --variant bp_obs --seed 3
# scripts/sweep.py builds these commands. Past runs peaked at 3.4G RSS (sacct, 2025-26); 8G leaves margin.
set -euo pipefail
module load anaconda >/dev/null 2>&1
source activate BPM
echo "job=$SLURM_JOB_ID host=$(hostname) commit=$(git -C "$SLURM_SUBMIT_DIR" rev-parse --short HEAD 2>/dev/null || echo ?)"
python scripts/train.py "$@"
