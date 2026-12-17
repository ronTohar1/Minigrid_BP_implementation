"""Download paper runs from wandb into a local cache (read-only on wandb).

    python analysis/fetch_runs.py history --algo PPO            # learning curves -> <out>/cache/history/*.pickle
    python analysis/fetch_runs.py configs --algo PPO A2C        # full run configs -> <out>/cache/configs/*.json
    python analysis/fetch_runs.py summarize-configs             # per project x label: distinct hyperparameters

History pickles keep the notebook's format (columns: _step, rollout/ep_rew_mean, global_step, step,
cfg_group, run_id, run_name, project, run_state), so cached files from the old local_data/ folder
can be copied into <out>/cache/history/ and used as-is.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import labels as L  # noqa: E402

from bpminigrid.paths import output_dir  # noqa: E402

# keys that differ between runs but are not hyperparameters
IGNORED_KEYS = {"seed", "exp_name", "feature_extractor_cnn_architecture", "logdir", "_wandb", "verbose", "save_model"}


def cache_dir(kind: str) -> Path:
    d = output_dir() / "cache" / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


def history_path(project: str) -> Path:
    return cache_dir("history") / f"{L.full(project).replace('/', '_')}_data.pickle"


def projects_for(algos):
    return [p for a in algos for ps in L.PROJECTS[a].values() for p in ps]


def fetch_history(project: str, api):
    import pandas as pd
    from tqdm import tqdm
    frames = []
    for run in tqdm(api.runs(L.full(project)), desc=project):
        try:
            df = run.history(keys=[L.METRIC, "global_step"], pandas=True).dropna(subset=[L.METRIC, "global_step"])
        except Exception as e:  # noqa: BLE001 - keep going, like the notebook
            print(f"skip {run.name}: {e}")
            continue
        if df.empty:
            continue
        df["step"] = df.index
        df["cfg_group"] = [L.config_flags(run.config)] * len(df)
        df["run_id"], df["run_name"], df["project"], df["run_state"] = run.id, run.name, L.full(project), run.state
        frames.append(df)
    if frames:
        out = pd.concat(frames, ignore_index=True)
        with open(history_path(project), "wb") as f:
            pickle.dump(out, f)
        print(f"saved {len(out)} rows ({out['run_id'].nunique()} runs) -> {history_path(project)}")


def fetch_configs(project: str, api):
    runs = [{"id": r.id, "name": r.name, "state": r.state, "created_at": r.created_at,
             "summary_global_step": r.summary.get("global_step"),
             "config": {k: v for k, v in r.config.items() if not k.startswith("_")}}
            for r in api.runs(L.full(project))]
    path = cache_dir("configs") / f"{L.short(project)}.json"
    path.write_text(json.dumps(runs, indent=1, default=str))
    print(f"{project}: {len(runs)} runs -> {path}")


def summarize_configs(_args):
    """Per project and label: run counts and the value distribution of every varying key."""
    for path in sorted(cache_dir("configs").glob("*.json")):
        runs = json.loads(path.read_text())
        by_label = defaultdict(list)
        for r in runs:
            by_label[L.interpret_label(L.config_flags(r["config"]))].append(r)
        print(f"\n### {path.stem}  ({len(runs)} runs)")
        for label, rs in sorted(by_label.items()):
            states = Counter(r["state"] for r in rs)
            values = defaultdict(Counter)
            for r in rs:
                for k, v in r["config"].items():
                    if k not in IGNORED_KEYS:
                        values[k][json.dumps(v, default=str)] += 1
            fixed = {k: json.loads(next(iter(c))) for k, c in values.items() if len(c) == 1}
            varying = {k: dict(c) for k, c in values.items() if len(c) > 1}
            print(f"  [{label}] n={len(rs)} states={dict(states)}")
            print(f"     fixed:   {json.dumps(fixed, sort_keys=True, default=str)}")
            if varying:
                print(f"     varying: {json.dumps(varying, sort_keys=True)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["history", "configs", "summarize-configs"])
    p.add_argument("--algo", nargs="+", default=["PPO", "A2C"], choices=list(L.PROJECTS))
    p.add_argument("--project", nargs="*", help="explicit project names instead of --algo")
    args = p.parse_args()
    if args.what == "summarize-configs":
        return summarize_configs(args)
    import wandb
    api = wandb.Api(timeout=60)
    fn = fetch_history if args.what == "history" else fetch_configs
    for project in args.project or projects_for(args.algo):
        fn(project, api)


if __name__ == "__main__":
    main()
