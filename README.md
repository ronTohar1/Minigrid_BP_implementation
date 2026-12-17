# BPRL: Behavioral Programming Reinforcement Learning

**BPRL** integrates **Behavioral Programming (BP)** with reinforcement learning by enriching agent observations
with **BP-observations**: structured representations of the current states of b-threads. The agent can use
procedural knowledge, and strategies defined in a BP model, during training and evaluation. Experiments use
MiniGrid environments and Stable-Baselines3 (PPO, RecurrentPPO, A2C).

## Install

Python 3.10 or 3.11. The pinned versions match the cluster environment the paper runs used.

```bash
conda create -n bpm python=3.11
conda activate bpm
pip install -e ".[dev,analysis]"
cp .env.example .env          # then set BPM_OUTPUT_DIR
```

All outputs (wandb runs, tensorboard logs, models, figures, tables, caches) go to `BPM_OUTPUT_DIR`
(default `~/bpminigrid_outputs`), never into the repository.

## Layout

```
src/bpminigrid/     library: bp/ (BP program, strategies, bppy compat), bthreads/, envs/ (BP MiniGrid envs, factory),
                    features/ (feature extractors), training/ (config dataclasses + one train loop), paths.py
configs/            variants.yaml (the paper's observation variants), experiments/*.yaml (paper settings),
                    experiments/legacy/ (old one-off configs)
scripts/            train.py, sweep.py, slurm/*.sbatch
analysis/           paper figures and tables as CLI scripts
notebooks/          exploration only
tests/              env reference/equivalence tests, training smoke tests
docs/               cluster.md, diagrams/
```

## Train

```bash
# one run: an experiment, one variant, one seed
python scripts/train.py --config configs/experiments/ppo_doorkey8x8.yaml --variant bp_obs --seed 3
# quick local check, no wandb
python scripts/train.py --algo ppo --set env_id=MiniGrid-DoorKey-6x6-v0 total_timesteps=20000 wandb_mode=disabled
# print the resolved config without training
python scripts/train.py --config configs/experiments/ppo_unlock.yaml --variant bp_obs_original --print-config
```

Variants (`configs/variants.yaml`): `original`, `frame_stack`, `rppo`, `original_strategies`, `bp_obs`,
`bp_obs_original`, `bp_obs_original_strategies`.

On the cluster, `scripts/sweep.py` expands an experiment into one `sbatch` job per variant and seed (dry run
by default; `--submit` sends them). See [docs/cluster.md](docs/cluster.md).

## Analysis

```bash
python analysis/fetch_runs.py history --algo PPO A2C       # cache wandb histories under BPM_OUTPUT_DIR/cache
python analysis/plot_learning_curves.py --algo PPO
python analysis/make_tables.py summary --algo PPO
python analysis/make_tables.py performance --algo PPO
python analysis/make_tables.py env-tables --envs PPO_UP PPO_BUP
python analysis/fetch_runs.py configs --algo PPO A2C         # needed for --exclude-mislabeled
python analysis/make_tables.py summary --algo PPO --exclude-mislabeled   # outputs get an _excl suffix
python analysis/bp_feature_analysis.py --model_path <model.zip> --env_id MiniGrid-DoorKey-8x8-v0
```

## Test

```bash
pytest                # env reference + equivalence tests, training smoke tests
```

`tests/reference/` holds recorded env trajectories from the code the paper used; `tests/test_env_reference.py`
checks the envs still reproduce them exactly.
