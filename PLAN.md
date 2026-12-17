# Reorganization plan (branch `reorg`)

Status: **proposal, waiting for approval.** No files have been moved yet.

## 0. What exists today

There are three diverged copies of the code:

| Copy | Where | State |
|---|---|---|
| **main** (GitHub, 2025-08-05) | `origin/main`, this clone | Cleaned-up for publication. **Newest env/b-thread code** (Jul 2025: object/map b-thread fixes, `BPwrapper` step loop, `MAX_BTHREAD_VALUE = 3`). PPO + A2C launchers only. |
| **feature/bpgym-training** (GitHub, 2025-09-24) | `origin/feature/bpgym-training`, also checked out in `C:\Users\ronto\Teza\Minigrid_BP_implementation` | Branched from the "finished for paper AAAI" commit. Holds DQN/SAC folders, YAML configs, `train_single_config.py`, `tests/utils.py`, LaTeX-table scripts, diagrams. Also commits ~400 tfevents files, model zips and pickles. |
| **old cluster copy** | `~/BPMiniGrid/Minigrid_BP_implementation` (not a git repo) | **Newest training code** (Jan 2026): `symbolic_obs`, `BPObsAndBPStratsNoOriginalObsEnv`, one `train_general_agent.py` covering A2C/DQN/PPO/SAC/RecurrentPPO, best-model checkpoint callback, `normalize_advantage` for A2C. Its env/b-thread code is **older than main** (Jun 2025, `MAX_BTHREAD_VALUE = 10`). |

Other facts that shape the plan:
- Internal imports are absolute top-level names (`minigrid_implementation.*`, `train.*`, `minigrid_bpstrats_gym.*`). They only work from the repo root or with `PYTHONPATH=/sise/home/rontoh/tmp`.
- `feature_extractors/minigrid_features_extractor.py` is not imported anywhere in main. In the cluster copy only `train_general_agent.py` imports it.
- `minigrid_events.ExternalEvent` duplicates `minigrid_bpstrats_gym/bp_events.ExternalEvent`.
- `requirements.txt` is a Windows `pip freeze`: it includes `pywin32` and `ace_tools`, and its versions are newer than the cluster env.
- Cluster `BPM` env: Python 3.11.9, torch 2.0.1, SB3/sb3-contrib 2.0.0, gymnasium 0.28.1, minigrid 2.3.0, bppy 1.0.2, tyro 0.9.1, wandb **0.16.6**, no pytest.
- Paper figures come from `visualize_wandb_graphs.ipynb` (local folder). It reads wandb projects `rontoh1/{PPO,A2C}_*` with 7 observation variants (Original, BP-observation, Original+Strategies, BP-obs+Original, BP-obs+Original+Strategies, Frame-Stack, RPPO) and maps run-config flags to labels with `interpret_label`.

### Reproducibility risk (needs your answer, see §7)
The paper runs were launched with the cluster sbatch scripts, so they most likely ran the **cluster copy's env code** (old b-threads, `MAX_BTHREAD_VALUE = 10`), not main's. Main's env may therefore not reproduce the paper exactly. I will measure this instead of guessing: reference outputs are recorded from **both** versions (step 5.1), and a one-off report lists where they differ.

## 1. Target layout

```
bp-minigrid/
├── pyproject.toml              # pip install -e .  → `import bpminigrid` anywhere, no PYTHONPATH
├── README.md                   # install, train, reproduce figures
├── CLAUDE.md                   # layout, commands, cluster rules (for agents and humans)
├── .env.example                # BPM_OUTPUT_DIR=..., WANDB_ENTITY=...  (.env is gitignored)
├── src/bpminigrid/
│   ├── common.py               # constants, actions, orientations (from utilities.py + minigrid_constants.py)
│   ├── paths.py                # resolves the outputs dir from env var / .env (single source)
│   ├── bp/                     # BP machinery
│   │   ├── events.py           # minigrid events + ExternalEvent (one copy)
│   │   ├── ess.py              # MinigridCustomeESS
│   │   ├── program_wrapper.py  # BPwrapperMinigrid (bthreads-state observation)
│   │   ├── strategies.py       # strategy b-threads + create_strategies
│   │   ├── strategy_runner.py  # BPwrapper (strategies runner)
│   │   ├── observation_inference.py
│   │   └── gym.py              # BPGymEnv (strategies as observation)
│   ├── bthreads/               # agent.py, door.py, key.py, map.py, object.py
│   ├── envs/
│   │   ├── base.py             # MapArguments, BPMinigridBaseEnv, BP obs/strats wrappers
│   │   ├── programs.py         # get_*_bp_program builders
│   │   ├── minigrid_bp.py      # DoorKeyBPEnv, UnlockBPEnv, EmptyBPEnv, (Blocked)UnlockPickupBPEnv
│   │   ├── wrappers.py         # ChangeAxis*, ObjectsLocation, BPObs wrappers
│   │   └── factory.py          # make_env(EnvConfig) → replaces the 3 create_* functions
│   ├── features/extractors.py  # BPMinigridFeatureExtractor, BPObsOnlyFeatureExtractor, MinigridFeaturesExtractor
│   └── training/
│       ├── config.py           # EnvConfig, TrainConfig, per-algo dataclasses (PPO/A2C/DQN/SAC, rppo flag)
│       ├── algos.py            # name → SB3 class + policy selection
│       ├── callbacks.py        # wandb best-model / checkpoint callbacks
│       └── train.py            # ONE generic train(cfg) loop
├── configs/                    # YAML only
│   ├── algo/{ppo,a2c,dqn,sac}.yaml           # defaults
│   ├── env/{doorkey6x6,doorkey8x8,unlock,unlock_pickup,blocked_unlock_pickup,empty6x6rand}.yaml
│   ├── variants.yaml           # the 7 observation variants as named flag sets (Original, BP-obs, …)
│   └── experiments/            # one file per paper result, e.g. ppo_doorkey8x8.yaml:
│                               #   algo + env + hyperparameters + variants + seeds + wandb project
├── scripts/
│   ├── train.py                # python scripts/train.py --config configs/experiments/X.yaml [--variant bp_obs] [--seed 3] [key=value ...]
│   ├── sweep.py                # expands experiment × variants × seeds → sbatch (prints first; --submit to send)
│   └── slurm/
│       ├── train.sbatch        # one template: module load anaconda; source activate BPM; outputs → $BPM_OUTPUT_DIR/slurm
│       └── test.sbatch         # pytest on cpu partition, small mem/time
├── analysis/                   # paper figures/tables as scripts with CLI flags
│   ├── fetch_runs.py           # wandb histories → local cache (parquet/pickle) under outputs dir
│   ├── labels.py               # interpret_label + canonical project mapping + step limits (single copy)
│   ├── plot_learning_curves.py # notebook cell "plot per project" → --algo --env --smooth
│   ├── make_tables.py          # mean±std / AUC / t-tests / LaTeX (notebook cells + create_latex_tables.py + table_processing.py)
│   ├── bp_feature_analysis.py  # paper_analysis.py + run_paper_analysis.py (BP-obs usage, PCA, ablation)
│   ├── env_images.py           # save_minigrid_env_images.py
│   ├── env_speed.py            # timing helpers from bp_env_comparisons/utils.py
│   └── notebooks/              # exploration only, import from bpminigrid
├── tests/
│   ├── reference/              # recorded .npz trajectories from the ORIGINAL code (small, committed)
│   ├── record_reference.py     # how the references were produced (kept for provenance)
│   ├── test_env_reference.py   # new code == recorded original outputs, fixed seeds + action sequences
│   ├── test_env_equivalence.py # BP-implemented env == plain MiniGrid (ported check_envs_same, no plotting)
│   └── test_train_smoke.py     # ~2k steps per algo × key variants, wandb mode=disabled
└── docs/cluster.md             # SSH alias, VPN, sbatch templates, squeue/sacct/jobstats, scp results back
```

**Outputs live outside the repo.** `BPM_OUTPUT_DIR` (from `.env` or the environment) holds `wandb/`, `models/<run_id>/`, `tensorboard/`, `slurm/`, `cache/` and `figures/`. Defaults: `~/bpminigrid_outputs` on the cluster (until `/groups/achiya_group` is available) and `%USERPROFILE%\bpminigrid_outputs` locally. Nothing under the repo is written at runtime.

**Configs are the source of truth.** No more pulling configs from a wandb run (`train_single_config.py`) and no more commenting lines in launchers. wandb still logs everything, including the resolved config and the git commit.

## 2. Old path → new path

Legend: **M** move (+ import fixes), **P** port from another copy, **R** rewrite/merge, **A** archive (git history only, removed from tree), **D** delete (generated/irrelevant).

### Library code (from main unless noted)
| Old | New | Action |
|---|---|---|
| minigrid_implementation/utilities.py | src/bpminigrid/common.py | M (keep `MAX_BTHREAD_VALUE` per §7 decision) |
| minigrid_implementation/minigrid_constants.py | src/bpminigrid/common.py | R (merged) |
| minigrid_implementation/minigrid_events.py | src/bpminigrid/bp/events.py | M |
| minigrid_bpstrats_gym/bp_events.py | src/bpminigrid/bp/events.py | R (duplicate `ExternalEvent` removed) |
| minigrid_implementation/custome_ess.py | src/bpminigrid/bp/ess.py | M |
| minigrid_implementation/bp_wrapper_minigrid.py | src/bpminigrid/bp/program_wrapper.py | M |
| minigrid_bpstrats_gym/bp_strategies.py | src/bpminigrid/bp/strategies.py | M |
| minigrid_bpstrats_gym/bp_wrapper.py | src/bpminigrid/bp/strategy_runner.py | M |
| minigrid_bpstrats_gym/bp_gym.py | src/bpminigrid/bp/gym.py | M |
| minigrid_bp_strategies/observation_inference.py | src/bpminigrid/bp/observation_inference.py | M |
| minigrid_implementation/component_bthreads/{agent,door,key,map,object}_bthreads.py | src/bpminigrid/bthreads/{agent,door,key,map,object}.py | M |
| minigrid_implementation/minigrid_bp_environments/bp_minigrid_base_env.py | src/bpminigrid/envs/base.py | M + P (`BPObsAndBPStratsNoOriginalObsEnv` from cluster copy) |
| minigrid_implementation/minigrid_bp_environments/utils.py | src/bpminigrid/envs/programs.py | M |
| minigrid_implementation/minigrid_bp_environments/bp_minigrid_environments.py | src/bpminigrid/envs/minigrid_bp.py | M |
| minigrid_implementation/environment_initilization.py (wrappers) | src/bpminigrid/envs/wrappers.py | M |
| minigrid_implementation/environment_initilization.py (create_*) | src/bpminigrid/envs/factory.py | R (one `make_env`; old names kept as thin aliases until tests pass) + P (`symbolic_obs` from cluster copy) |
| minigrid_implementation/bp_minigrid_feature_extractor.py | src/bpminigrid/features/extractors.py | M |
| feature_extractors/minigrid_features_extractor.py | src/bpminigrid/features/extractors.py | R (merged; cluster version, which is the one in use) |

### Training
| Old | New | Action |
|---|---|---|
| train/configurations/base_configuration.py | src/bpminigrid/training/config.py | R (split into EnvConfig + TrainConfig; cluster fields `add_general_BT`, `use_only_bp_obs`, `symbolic_obs`) |
| train/configurations/{ppo,a2c,dqn,sac}_configuration.py | src/bpminigrid/training/config.py | R (cluster versions: A2C `normalize_advantage`, DQN `train_freq` rename) |
| train/configurations/load_config_file.py | src/bpminigrid/training/config.py (`load_yaml`) | R (also reads old wandb `config.yaml` format, for importing past runs) |
| train/train_general_agent.py (main + **cluster**) | src/bpminigrid/training/{train,algos,callbacks}.py | R from the cluster version (multi-algo, best-model callback), with `tensorboard_log`/model paths moved to outputs dir |
| train/{ppo,a2c}_training/train_agent.py, cluster train/{dqn,sac}_training/train_agent.py | scripts/train.py | R (one CLI) |
| train/{ppo,a2c}_training/run_*_configs.py, cluster run_{dqn,sac}_configs.py, run_dqn_configs_ranges.py | scripts/sweep.py + configs/experiments/*.yaml | R (param spaces become YAML) |
| cluster train/train_single_config.py, run_*_single_config.py | scripts/sweep.py `--from-wandb-run entity/project/id` | R (optional import helper; writes a YAML you then commit) |
| cluster train/dqn_training/train_dqn.py | — | A (older standalone DQN, superseded by generic loop; confirm) |
| cluster train/*/config_files/*.yaml (7 files, wandb-format) | configs/experiments/legacy/*.yaml | P (converted to new format) |
| cluster train.sh, run_agent_configs.sh, run_agent_single_config_file.sh | scripts/slurm/train.sbatch | R (no PYTHONPATH, account `achiya`, outputs dir, right-sized resources) |
| cluster interactive.sh | scripts/slurm/interactive.sh | P (as-is, documented in docs/cluster.md) |

### Tests
| Old | New | Action |
|---|---|---|
| cluster tests/utils.py (`check_envs_same`, `extract_map_args_from_minigrid_env`) | tests/test_env_equivalence.py + src/bpminigrid/envs/base.py (`map_args_from_minigrid`) | R (no plotting/tqdm; assertions) |
| — | tests/test_env_reference.py, tests/record_reference.py, tests/reference/*.npz | new |
| — | tests/test_train_smoke.py | new |

### Analysis
| Old | New | Action |
|---|---|---|
| local visualize_wandb_graphs.ipynb (download/cache cells) | analysis/fetch_runs.py | R |
| local visualize_wandb_graphs.ipynb (label rules, project maps, step limits) | analysis/labels.py | R |
| local visualize_wandb_graphs.ipynb (curve plots, legend export) | analysis/plot_learning_curves.py | R |
| local visualize_wandb_graphs.ipynb (tables, t-tests, AUC) + create_latex_tables.py + table_processing.py | analysis/make_tables.py | R |
| local minigrid_implementation/paper_analysis.py + run_paper_analysis.py | analysis/bp_feature_analysis.py | R |
| local train_and_save_for_analysis.py | scripts/train.py `--save-model` (+ docs) | R |
| save_minigrid_env_images.py | analysis/env_images.py | M |
| bp_env_comparisons/utils.py | analysis/env_speed.py + tests/test_env_equivalence.py | R |
| bp_env_comparisons/compare_envs.ipynb, compare_envs_*.ipynb | analysis/notebooks/compare_envs.ipynb (one, fixed imports) | R |
| visualize_wandb_graphs.ipynb | analysis/notebooks/visualize_wandb_graphs.ipynb | M (exploration copy; scripts are canonical) |
| wandb_vis_note copy/backup, `visualize_wandb_graphs copy.ipynb` | — | A |

### Repo hygiene
| Old | New | Action |
|---|---|---|
| figures/*.png (main, 13 files) | regenerated into `$BPM_OUTPUT_DIR/figures` | D from tree (in git history; see §7 Q3) |
| requirements.txt | pyproject.toml | R (versions matching cluster env; drop pywin32/ace_tools; extras `[analysis]`, `[dev]`) |
| .idea/, .vscode/ | — | D + gitignore |
| .gitignore | .gitignore | R (+ outputs, wandb/, models/, *.out, .env) |
| README.md | README.md | R |
| bpgym-training: diagrams/ | docs/diagrams/ (only .drawio + exported .pdf; no `.$*.bkp`) | P (if you want them in the repo, §7 Q4) |
| bpgym-training/cluster: random_code_stuff/, gilad_code.py, minigrid_bpgym_previous_version/ (renamed copy of minigrid_bpstrats_gym) | — | A |
| bpgym-training: wandb logs, tfevents, working_models/, figures/pickles, final_tables/ | — | not ported (outputs; stay where they are) |
| cluster job-*.out, wandb/, wandb_logs/, models/ | — | untouched on cluster |

## 3. Paper experiments → configs

One YAML per result. Hyperparameters come from the wandb run configs of the runs the figures use. `fetch_runs.py --export-configs` reads them, and I check them against the paper.

| Experiment file | wandb projects feeding the figure | Steps |
|---|---|---|
| ppo_empty6x6rand.yaml | PPO_empty6x6Rand, PPO_Empty6x6Rand_final | 250k |
| ppo_doorkey6x6.yaml | PPO_doorkey_6x6, PPO_Doorkey6x6_final | 1M |
| ppo_doorkey8x8.yaml | PPO_doorkey_8x8, PPO_Doorkey8x8_final | 3M |
| ppo_unlock.yaml | PPO_unlock, PPO_Unlock_final | 1M |
| ppo_unlock_pickup.yaml | PPO_UP, PPO_UnlockPickup_final | 5M |
| ppo_blocked_unlock_pickup.yaml | PPO_BUP, PPO_BlockedUnlockPickup_final | 5M |
| a2c_{empty6x6rand,doorkey6x6,doorkey8x8,unlock,unlock_pickup}.yaml | A2C_* | from configs |

Each experiment lists the variants it ran (`original`, `bp_obs`, `original_strategies`, `bp_obs_original`, `bp_obs_original_strategies`, `frame_stack`, `rppo`). `variants.yaml` defines each variant as the same flag set that `interpret_label` decodes, so old and new runs get the same labels.

## 4. Environments and tooling

- **Local:** no usable env exists (base Python 3.12 lacks minigrid/SB3/bppy). I propose a local conda env `bpm` with Python 3.11 and the cluster's package versions (torch CPU). That makes `pip install -e .` and `pytest` run in seconds locally. It's optional: everything can also run as sbatch jobs.
- **Cluster:** `pip install -e .` into `BPM` from the pull-only clone, run once as a tiny sbatch job, plus `pip install pytest`. Your OK is needed because it changes the env.
- **wandb:** the login is present (`~/.netrc`). The client is 0.16.6. Very old clients fail against the current wandb server, which fits the `CommError ... 'NoneType' object has no attribute 'get'` at `wandb.init`. Proposal: upgrade wandb in `BPM` (same job as above), then run a 1-minute `wandb.init` smoke job. If it still fails, set `WANDB_ENTITY`/`WANDB_PROJECT` explicitly and debug from the log.
- **Outputs:** `/groups/achiya_group` is `drwxrws---` for group `achiya-group`, and you're not a member. Ask Achiya/IT to add you (or to create `/groups/achiya_group/rontoh`). Until then, `~/bpminigrid_outputs`.
- **Slurm:** account `achiya`, QoS `achiya`/`normal`. Tests go to the `cpu` partition (e.g. 2 CPUs, 4G, 30 min). Training gets 1 GPU, mem sized from `sacct MaxRSS` of past runs (old scripts asked for 24G).

## 5. Migration steps (each commit imports and runs)

1. **Reference outputs first.** Add `tests/record_reference.py`. As an sbatch job on the cluster, it records obs/reward/terminated/truncated/info for fixed seeds × fixed action sequences (~300 steps, several resets) for every factory path: plain MiniGrid, `create_minigrid_bp_env`, and `create_minigrid_custome_bp_env` × {bthreads state on/off, strategies on/off, bp-obs-only, frame stack} × the 6 envs. Run it on **main** (canonical `tests/reference/`) and on the **cluster copy** (report only). Commit the main references and a short `tests/reference/README.md` noting where the two differ.
2. **Packaging without moves.** Add `pyproject.toml`, `.gitignore` cleanup, drop `.idea/.vscode`. Add `tests/test_env_reference.py` against the *current* layout. It must pass.
3. **Move library code** into `src/bpminigrid/` (bp, bthreads, envs, features, common) with `git mv` so history follows, and fix imports. Old training scripts keep working through updated imports. Reference test must pass.
4. **Port cluster-only env features**: `symbolic_obs`, `BPObsAndBPStratsNoOriginalObsEnv`, `MinigridFeaturesExtractor`, applied as reviewed diffs with new reference cases.
5. **Training package**: config dataclasses + generic `train()` (from the cluster `train_general_agent.py`) + `scripts/train.py` + outputs dir. Add `test_train_smoke.py` (PPO/A2C/DQN/RPPO, a few variants, 2k steps, wandb disabled).
6. **Remove old `train/`** once `scripts/train.py` covers it. Add `scripts/sweep.py`, `scripts/slurm/*.sbatch`, `configs/algo|env|variants`.
7. **Experiment configs** (§3) from exported wandb configs. `sweep.py --dry-run` prints the jobs for one experiment.
8. **Equivalence test** ported from `check_envs_same` (BP env vs plain MiniGrid via `map_args_from_minigrid`).
9. **Analysis scripts** (fetch → labels → curves/tables → BP feature analysis). Check: regenerated tables match `final_tables/*.csv` from the local folder.
10. **Cleanup**: archive/delete per table, figures out of tree, README, CLAUDE.md, docs/cluster.md.
11. **Cluster test job**: push `reorg`, `git pull --ff-only` in the cluster clone, `sbatch scripts/slurm/test.sbatch`, report pass/fail with the log. Then open a PR to main (not merged).

## 6. Not in scope
- Changing env/b-thread **behavior** (except where you decide in §7 Q1/Q2).
- Rerunning paper experiments (only smoke/test jobs unless you ask).
- Touching anything in the old cluster copy, the old local folder, or the wandb/model dirs.

## 7. Decisions I need from you
1. **Canonical env code:** main's env/b-threads (newer, my default), or the cluster copy's (likely what produced the paper runs)? Step 5.1 will show whether they actually differ in outputs. I can also report that first and let you decide then.
2. **`MAX_BTHREAD_VALUE`:** 3 (main) or 10 (cluster copy)? It changes the b-thread-state observation scale.
3. **Committed figures:** delete main's `figures/*.png` from the tree (regenerable, kept in history), or keep the final paper figures under `paper/figures/`?
4. **Diagrams** (`diagrams/*.drawio` + pdf from bpgym-training): put them in `docs/diagrams/`, or leave them out of the repo?
5. **Local env:** create a local conda env `bpm` (Python 3.11, ~2 GB with CPU torch)? Or run everything on the cluster?
6. **Cluster env changes:** OK to `pip install -e .`, `pytest`, and upgrade `wandb` in `BPM` with a small sbatch job? (Alternative: a new env `BPM2`, leaving `BPM` untouched.)

## 8. As implemented: deviations from this plan

- `bp/bp_gym.py` keeps its name (not `gym.py`, which would shadow `gymnasium`-style imports in tooling).
- `constants.py` stays separate from `common.py` (the old `minigrid_constants` / `utilities` split).
- The MiniGrid CNN is in `features/minigrid_cnn.py` instead of being merged into `features/extractors.py`.
- No `configs/algo/` or `configs/env/`: each paper experiment is one full YAML in `configs/experiments/`,
  plus `configs/variants.yaml` for the observation variants. Every experiment x variant was checked field by
  field against the wandb configs of the paper runs (`PPO_*_final`, `A2C_*`).
- The canonical code is the old cluster copy (decision in §7), not GitHub main: main diverged on drop actions in
  DoorKey/Unlock and its BP observations differ. `bp/bppy_compat.py` vendors the `BProgram.super_step` patch the
  cluster's bppy had.
- Diagrams in `docs/diagrams/` include `.jpg` renders for diagrams that have no PDF.
- Found while checking configs: in each `PPO_*_final` project, 3 of 16 runs labeled "BP-observation + Original"
  and 3 labeled "BP-obs + Original + Strategies" ran with `custom_bp_env=false` (no b-thread state). The
  analysis labels runs by flags, so these count toward the BP variants. The analysis code is ported unchanged
  (default output identical to the paper's); `--exclude-mislabeled` drops these runs, writing `_excl` outputs.
