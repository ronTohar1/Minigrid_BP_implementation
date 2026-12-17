#!/bin/bash
#SBATCH --job-name=bpm-install
#SBATCH --account=achiya
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
# Install this repo (editable) and its dev extras into the BPM conda env. Only missing or too-old packages
# change (pip's default only-if-needed strategy); in practice that is wandb (0.16 -> >=0.18) and pytest.
# pip freeze before/after goes to $HOME/bpminigrid_outputs/env/, so the change can be reverted.
# Usage, from the repo clone: sbatch --output=$HOME/bpminigrid_outputs/slurm/%x-%j.out scripts/slurm/install.sbatch
set -euo pipefail
module load anaconda >/dev/null 2>&1
source activate BPM
out=$HOME/bpminigrid_outputs/env; mkdir -p "$out"
stamp=$(date +%Y%m%d-%H%M%S)
pip freeze > "$out/freeze-before-$stamp.txt"
pip install --dry-run -e ".[dev]" 2>&1 | tail -n 3
pip install -e ".[dev]"
pip freeze > "$out/freeze-after-$stamp.txt"
echo "--- changed packages"
diff "$out/freeze-before-$stamp.txt" "$out/freeze-after-$stamp.txt" || true
python -c "import bpminigrid, wandb, bppy; from bppy import BProgram; print('bpminigrid', bpminigrid.__file__); print('wandb', wandb.__version__); print('bppy super_step patch present:', hasattr(BProgram, 'super_step'))"
