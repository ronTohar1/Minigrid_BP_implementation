"""Load cached wandb histories (written by fetch_runs.py history) with the notebook's cleaning rules."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import labels as L  # noqa: E402
from fetch_runs import history_path  # noqa: E402


def remove_crashed_runs_below_limit(df: pd.DataFrame, global_step_limit: int, frac: float = 0.9) -> pd.DataFrame:
    """Drop runs that crashed before reaching frac * global_step_limit (notebook: 0.9)."""
    info = df.groupby("run_id").agg(run_state=("run_state", "first"), max_global_step=("global_step", "max"))
    bad = info[(info.run_state == "crashed") & (info.max_global_step < frac * global_step_limit)].index
    return df[~df["run_id"].isin(bad)].copy()


def load_project(project: str) -> pd.DataFrame | None:
    path = history_path(project)
    if not path.exists():
        print(f"no cached history for {project} at {path}; run: python analysis/fetch_runs.py history --project {L.short(project)}")
        return None
    with open(path, "rb") as f:
        df = pickle.load(f)
    return remove_crashed_runs_below_limit(df, L.GLOBAL_STEP_LIMITS[L.short(project)])


def load_canonical_env(algo: str, env: str) -> pd.DataFrame:
    """Merge all projects of one canonical env. As in the notebook, the crash filter is re-applied with
    the limit of the LAST project in the list."""
    projects = L.PROJECTS[algo][env]
    dfs = []
    for p in projects:
        df = load_project(p)
        if df is not None and not df.empty:
            dfs.append(df.assign(source_project=L.full(p)))
    if not dfs:
        return pd.DataFrame()
    return remove_crashed_runs_below_limit(pd.concat(dfs, ignore_index=True), L.GLOBAL_STEP_LIMITS[projects[-1]])


def with_labels(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(label=df["cfg_group"].apply(L.interpret_label))
