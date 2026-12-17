"""Load cached wandb histories (written by fetch_runs.py history) with the notebook's cleaning rules."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import labels as L  # noqa: E402
from fetch_runs import cache_dir, history_path  # noqa: E402


def remove_crashed_runs_below_limit(df: pd.DataFrame, global_step_limit: int, frac: float = 0.9) -> pd.DataFrame:
    """Drop runs that crashed before reaching frac * global_step_limit (notebook: 0.9)."""
    info = df.groupby("run_id").agg(run_state=("run_state", "first"), max_global_step=("global_step", "max"))
    bad = info[(info.run_state == "crashed") & (info.max_global_step < frac * global_step_limit)].index
    return df[~df["run_id"].isin(bad)].copy()


def mislabeled_run_ids(project: str) -> set[str]:
    """Runs whose flags say BP-observation (use_bthreads_state=True) but that ran without the BP env
    (custom_bp_env=False), so they trained without the b-thread state. interpret_label counts them as
    BP-obs variants. Needs the run-config cache: python analysis/fetch_runs.py configs --project <p>."""
    import json
    path = cache_dir("configs") / f"{L.short(project)}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run: python analysis/fetch_runs.py configs --project {L.short(project)}")
    runs = json.loads(path.read_text())
    return {r["id"] for r in runs
            if (r.get("config") or {}).get("use_bthreads_state") and not (r.get("config") or {}).get("custom_bp_env")}


def drop_mislabeled(df: pd.DataFrame, project: str) -> pd.DataFrame:
    bad = mislabeled_run_ids(project)
    n = df.loc[df["run_id"].isin(bad), "run_id"].nunique()
    if n:
        print(f"{L.short(project)}: excluding {n} mislabeled run(s)")
    return df[~df["run_id"].isin(bad)]


def load_project(project: str, exclude_mislabeled: bool = False) -> pd.DataFrame | None:
    path = history_path(project)
    if not path.exists():
        print(f"no cached history for {project} at {path}; run: python analysis/fetch_runs.py history --project {L.short(project)}")
        return None
    with open(path, "rb") as f:
        df = pickle.load(f)
    df = remove_crashed_runs_below_limit(df, L.GLOBAL_STEP_LIMITS[L.short(project)])
    return drop_mislabeled(df, project) if exclude_mislabeled else df


def load_canonical_env(algo: str, env: str, exclude_mislabeled: bool = False) -> pd.DataFrame:
    """Merge all projects of one canonical env. As in the notebook, the crash filter is re-applied with
    the limit of the LAST project in the list."""
    projects = L.PROJECTS[algo][env]
    dfs = []
    for p in projects:
        df = load_project(p, exclude_mislabeled)
        if df is not None and not df.empty:
            dfs.append(df.assign(source_project=L.full(p)))
    if not dfs:
        return pd.DataFrame()
    return remove_crashed_runs_below_limit(pd.concat(dfs, ignore_index=True), L.GLOBAL_STEP_LIMITS[projects[-1]])


def with_labels(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(label=df["cfg_group"].apply(L.interpret_label))
