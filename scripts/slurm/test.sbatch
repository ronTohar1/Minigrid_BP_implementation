#!/bin/bash
#SBATCH --job-name=bpm-test
#SBATCH --account=achiya
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
# Usage, from the repo clone: sbatch --output=$HOME/bpminigrid_outputs/slurm/%x-%j.out scripts/slurm/test.sbatch [pytest args]
set -euo pipefail
# PYTEST_DISABLE_PLUGIN_AUTOLOAD: BPM has unrelated pytest plugins (libtmux) that break under pytest>=8.
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
module load anaconda >/dev/null 2>&1
source activate BPM
echo "job=$SLURM_JOB_ID host=$(hostname) commit=$(git rev-parse --short HEAD)"
python -c "import bpminigrid, sys; print('bpminigrid from', bpminigrid.__file__, 'python', sys.version.split()[0])"
python -m pytest -p no:cacheprovider -q -W ignore::DeprecationWarning -W ignore::UserWarning "$@"
