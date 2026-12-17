# CLAUDE.md

See also [AGENTS.md](AGENTS.md) (how to communicate with the user).

Research code: Behavioral Programming (bppy) b-threads + MiniGrid + Stable-Baselines3. The BP state of the
environment is given to the agent as an extra observation ("BP-observation"), optionally with BP strategies.

## Layout

- `src/bpminigrid/` is the library, installed editable (`pip install -e ".[dev,analysis]"`).
  - `bp/`: BP program wrapper, events, ESS, strategies, strategy runner, `bppy_compat.py`
  - `bthreads/`: b-threads per map component (agent, door, key, map, object)
  - `envs/`: `base.py` (BP MiniGrid base env), `minigrid_bp.py` (env classes), `programs.py` (b-program per env),
    `factory.py` (what training calls)
  - `features/`: SB3 feature extractors
  - `training/`: `config.py` (dataclass per algo, YAML loading) and `train.py` (the one training loop)
  - `paths.py`: output locations; `compat.py`: old module names, so pre-reorg pickled models load
- `configs/variants.yaml`: the 7 paper observation variants as flag sets.
  `configs/experiments/*.yaml`: paper settings (algo, config, variants, seeds). `legacy/` holds old one-offs.
- `scripts/train.py` (one run), `scripts/sweep.py` (experiment -> sbatch jobs), `scripts/slurm/*.sbatch`
- `analysis/`: paper figures and tables as CLI scripts. `notebooks/` is for exploration only.
- `tests/`: `test_env_reference.py` (exact match with recorded trajectories in `tests/reference/`),
  `test_env_equivalence.py` (BP envs vs plain MiniGrid), `test_train_smoke.py`

## Commands

```bash
pytest                                            # all tests (~2-5 min on CPU)
pytest tests/test_train_smoke.py -q               # quick
python scripts/train.py --config configs/experiments/ppo_doorkey8x8.yaml --variant bp_obs --seed 0
python scripts/train.py --algo ppo --set total_timesteps=20000 wandb_mode=disabled
python scripts/sweep.py configs/experiments/ppo_doorkey8x8.yaml               # dry run: prints sbatch commands
```

## Outputs

Everything written goes under `BPM_OUTPUT_DIR` (env var or the gitignored `.env`; default
`~/bpminigrid_outputs`): `wandb/`, `tensorboard/`, `models/<run_id>/`, `figures/`, `tables/`, `cache/`,
`slurm/`. Never write outputs into the repo.

## Invariants

- Env behavior must not change silently. `tests/test_env_reference.py` must pass; if a change to env/BP code is
  intended, re-record with `tests/record_reference.py` and say so in the commit.
- Config field names are logged to wandb and used by `analysis/labels.py` to label runs. Don't rename them.
- bppy is pinned to 1.0.2. `bp/bppy_compat.py` vendors `super_step`, which the cluster env had patched in.
- Variant labels come from flags (`analysis/labels.py:interpret_label`). In the `PPO_*_final` wandb projects,
  3 of 16 runs in each of the two "BP-obs + Original" variants had `custom_bp_env=false` and so trained without
  the b-thread state; see `configs/variants.yaml`. The analysis keeps them by default (paper numbers);
  `--exclude-mislabeled` on `plot_learning_curves.py` / `make_tables.py` drops them (`analysis/data.py`).

## Cluster (BGU Slurm)

SSH alias `bgu` (user rontoh, account `achiya`). Repo clone: `~/BPMiniGrid/Minigrid_BP_github`. Conda env `BPM`.
Run remote commands as `ssh -o BatchMode=yes -o ConnectTimeout=30 bgu '<cmd>' < NUL`, each taking seconds.
Details and job templates: [docs/cluster.md](docs/cluster.md).

Rules:
- Never compute on the login node. Only git, ls/cat, squeue/sacct/scancel, scp and tiny file operations there; everything else is sbatch.
- Request only the resources a job really uses (check with `jobstats <id>` / sacct MaxRSS).
- The cluster clone is pull-only: never edit or commit there.
- Ask me before deleting anything, locally or on the cluster, and before submitting anything bigger than a test job.
- Never put passwords, VPN codes or API keys in commands, files or chat. When a step needs one, ask me to run that command myself in a terminal.
- The old folders (`~/BPMiniGrid/Minigrid_BP_implementation` on the cluster, `C:\Users\ronto\Teza\Minigrid_BP_implementation` locally) are READ-ONLY. Their `wandb/`, `wandb_logs/` (~7k run dirs each) and `models/` must never be scanned recursively.
