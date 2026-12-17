#!/bin/bash
#SBATCH --job-name=bpm-record-ref
#SBATCH --account=achiya
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
# Records reference trajectories from one or more ORIGINAL-layout checkouts (read-only use).
# Usage: sbatch record_reference.sbatch <recorder.py> <out_root> <name>=<code_root> [<name>=<code_root> ...]
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1   # never write __pycache__ into the checkouts
module load anaconda >/dev/null 2>&1
source activate BPM
RECORDER=$1; OUT_ROOT=$2; shift 2
echo "host=$(hostname) python=$(which python)"
for spec in "$@"; do
  name=${spec%%=*}; root=${spec#*=}
  echo "=== $name ($root)"
  python "$RECORDER" --code-root "$root" --out "$OUT_ROOT/$name"
done
echo DONE
