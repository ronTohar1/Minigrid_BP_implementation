# BGU Slurm cluster

## Access

`~/.ssh/config` on the PC has:

```
Host bgu
    HostName slurm.bgu.ac.il
    User rontoh
    IdentityFile ~/.ssh/id_ed25519_bgu
    IdentitiesOnly yes
    ServerAliveInterval 60
    ServerAliveCountMax 5
```

Off campus you may need the BGU VPN first (it was not needed from home in Dec 2026). Type VPN codes and
passwords yourself; never put them in scripts or chat.

From scripts or Claude, run each remote command non-interactively and keep it to a few seconds:

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=30 bgu 'squeue --me' < NUL
```

## Where things are

| What | Path |
|---|---|
| Repo clone (pull-only) | `~/BPMiniGrid/Minigrid_BP_github` |
| Outputs | `~/bpminigrid_outputs` (set `BPM_OUTPUT_DIR` in the clone's `.env` to change) |
| Old paper code and logs (read-only) | `~/BPMiniGrid/Minigrid_BP_implementation` |
| Group storage | `/groups/achiya_group`: no access yet; ask Achiya/IT to add you to `achiya-group` |
| Conda env | `BPM` (`module load anaconda; source activate BPM`) |

Home is NFS with plenty of space, so outputs stay in `~/bpminigrid_outputs` until group storage is available.

## Update the clone

Never edit or commit in the clone. Push from the PC, then:

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=30 bgu 'cd ~/BPMiniGrid/Minigrid_BP_github && git fetch && git checkout <branch> && git pull --ff-only' < NUL
```

## Install the package into BPM (once, and after dependency changes)

```bash
cd ~/BPMiniGrid/Minigrid_BP_github
sbatch --output=$HOME/bpminigrid_outputs/slurm/%x-%j.out scripts/slurm/install.sbatch
```

It records `pip freeze` before and after in `~/bpminigrid_outputs/env/`.

## Jobs

Never compute on the login node: everything beyond git, ls/cat, squeue/sacct/scancel, scp and tiny file
operations goes through `sbatch`. Submit from the clone directory.

Tests (CPU, 2 cores, 2G, 20 min; the full suite takes ~4.5 min and peaks at 1.3G RSS):

```bash
cd ~/BPMiniGrid/Minigrid_BP_github
sbatch --output=$HOME/bpminigrid_outputs/slurm/%x-%j.out scripts/slurm/test.sbatch
```

One training run (`main` partition, 1 GPU, 4 cores, 8G, up to 2 days; past runs peaked at 3.4G RSS and
6 h wall time):

```bash
sbatch --output=$HOME/bpminigrid_outputs/slurm/%x-%j.out scripts/slurm/train.sbatch \
    --config configs/experiments/ppo_doorkey8x8.yaml --variant bp_obs --seed 0
```

A whole experiment (variants x seeds). This prints the commands; add `--submit` to send them. Ask before
submitting anything bigger than a test job.

```bash
python scripts/sweep.py configs/experiments/ppo_doorkey8x8.yaml --variants bp_obs original --seeds 0 1 2
```

`sweep.py` only builds command lines, so it is fine on the login node.

## Monitor

```bash
squeue --me
sacct -j <id> --format=JobID,JobName,State,Elapsed,MaxRSS,AllocTRES%40
jobstats <id>                      # CPU/GPU/memory use: size the next request from this
scancel <id>
tail -n 50 ~/bpminigrid_outputs/slurm/<name>-<id>.out
```

## Copy results back

```powershell
scp -r bgu:bpminigrid_outputs/tables C:\Users\ronto\bpminigrid_outputs\
scp bgu:bpminigrid_outputs/slurm/bpm-test-<id>.out .
```

Training runs also log to wandb (entity `rontoh1`, project = `exp_name`), which is usually the easier way to
get results.

## wandb

Login is stored in `~/.netrc` on the cluster. To log in again, run `wandb login` yourself in a terminal (it asks
for the API key); don't paste the key anywhere else.
