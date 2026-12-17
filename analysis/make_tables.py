"""Paper tables from cached wandb histories.

    python analysis/make_tables.py summary --algo PPO            # final reward mean +- std per env x variant (LaTeX)
    python analysis/make_tables.py performance --algo PPO        # AUC / steps-to-threshold / reward@step per project
    python analysis/make_tables.py env-tables --envs PPO_UP PPO_BUP   # formatted CSV/TXT/LaTeX per env

Outputs go to <BPM_OUTPUT_DIR>/tables/. Ported from visualize_wandb_graphs.ipynb (cells 3 and 14),
table_processing.py and create_latex_tables.py with the same formulas.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import labels as L  # noqa: E402
from data import load_canonical_env, load_project, with_labels  # noqa: E402

from bpminigrid.paths import sub_dir  # noqa: E402

PM = " ± "


# ---------------------------------------------------------------- summary (notebook cell 3)
def summary_table(algo: str, last_n: int = 10, exclude_mislabeled: bool = False) -> pd.DataFrame:
    mean_t, std_t = pd.DataFrame(index=L.LABELS), pd.DataFrame(index=L.LABELS)
    for env, projects in L.PROJECTS[algo].items():
        df = load_canonical_env(algo, env, exclude_mislabeled)
        if df.empty:
            continue
        df = with_labels(df)
        limit = L.STEP_LIMITS.get(projects[0])
        if limit:
            df = df[df["step"] <= limit]
        final = df.groupby(["label", "run_id"])[L.METRIC].apply(lambda s: s.tail(last_n).mean()).reset_index(name="final_rew")
        g = final.groupby("label")["final_rew"].agg(["mean", "std"]).reindex(L.LABELS)
        mean_t[L.short(projects[0])], std_t[L.short(projects[0])] = g["mean"], g["std"]
    table = pd.DataFrame(index=L.LABELS)
    for col in mean_t.columns:
        table[col] = mean_t[col].round(3).astype(str) + PM + std_t[col].round(3).astype(str)
    if len(table.columns) >= 2:  # notebook swaps the last two env columns
        cols = table.columns.tolist()
        cols[-2], cols[-1] = cols[-1], cols[-2]
        table = table[cols]
    return table.reindex(L.TABLE_ORDER)


def bold_max(col):
    means = [float(re.split(r"\s*[±+]\s*", str(x))[0]) if str(x) != "nan" + PM + "nan" else -np.inf for x in col]
    best = int(np.nanargmax(means))
    return [f"\\textbf{{{v}}}" if i == best else v for i, v in enumerate(col)]


# ---------------------------------------------------------------- performance (notebook cell 14)
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.8, 0.9]
PERF_STEPS = {"100k": 100_000, "300k": 300_000, "500k": 500_000, "800k": 800_000, "1M": 1_000_000,
              "1_5M": 1_500_000, "2M": 2_000_000, "3M": 3_000_000, "4M": 4_000_000, "5M": 5_000_000 - 50_000}


def slope(x, y):
    """Notebook's 'Early Slope': despite the name, a linear fit over the whole normalized curve."""
    x_norm = (x - np.min(x)) / (np.max(x) - np.min(x))
    return stats.linregress(x_norm, y).slope


def steps_to(x, y, thr):
    idx = np.flatnonzero(y >= thr)
    return x[idx[0]] if len(idx) else "Never"


def perf_at(steps: pd.Series, mean: pd.Series, target):
    if target <= steps.min():
        return mean.iloc[0]
    if target >= steps.max():
        return mean.iloc[-1]
    return mean.iloc[int(np.argmin(np.abs(steps.values - target)))]


def performance_table(algo: str, exclude_mislabeled: bool = False) -> pd.DataFrame:
    rows = []
    for project in [p for ps in L.PROJECTS[algo].values() for p in ps[:1]]:
        df = load_project(project, exclude_mislabeled)
        if df is None or df.empty:
            continue
        limit = L.STEP_LIMITS.get(L.short(project))
        if limit is not None:
            df = df[(df["step"] <= limit) & (df["step"] < 100_000)]
        agg = df.groupby(["cfg_group", "global_step"])[L.METRIC].agg(["mean", "std", "count"]).reset_index()
        agg["label"] = agg["cfg_group"].apply(L.interpret_label)
        for label in agg["label"].unique():
            c = agg[agg["label"] == label].sort_values("global_step")
            if len(c) < 2:
                continue
            x, y = c["global_step"].values, c["mean"].values
            runs_max = df[df["cfg_group"] == c["cfg_group"].iloc[0]].groupby("run_id")[L.METRIC].max()
            row = {"Environment": L.short(project), "Config": label, "AUC": np.trapz(y, x), "Early Slope": slope(x, y)}
            row.update({f"Steps to {t}": steps_to(x, y, t) for t in THRESHOLDS})
            row.update({f"Perf @ {k}": perf_at(c["global_step"], c["mean"], v) for k, v in PERF_STEPS.items()})
            row["Max Reward"] = y.max()
            row["Runs > 0.8"] = 100 * (runs_max >= 0.8).sum() / len(runs_max) if len(runs_max) else 0
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- env tables (table_processing.py + create_latex_tables.py)
ENV_COLUMNS = {"Config": "Observation Type", "Early Slope": "Early Slope", "Steps to 0.2": "Steps to 0.2",
               "Steps to 0.3": "Steps to 0.3", "Steps to 0.4": "Steps to 0.4", "Steps to 0.5": "Steps to 0.5",
               "Steps to 0.9": "Steps to 0.9", "Perf @ 1M": "Performance @ 1M", "Perf @ 3M": "Performance @ 3M",
               "Perf @ 5M": "Performance @ 5M", "Runs > 0.8": "Percent Runs > 0.8"}
# which threshold columns each env's LaTeX table shows (from create_latex_tables.py)
LATEX_STEP_COLS = {"PPO_BUP": ["Steps to 0.3", "Steps to 0.4"], "PPO_UP": ["Steps to 0.5", "Steps to 0.9"]}
DEFAULT_STEP_COLS = ["Steps to 0.2", "Steps to 0.3", "Steps to 0.4", "Steps to 0.5", "Steps to 0.9"]
CAPTIONS = {"PPO_BUP": "PPO BUP", "PPO_UP": "PPO UP"}


def format_steps(x):
    if x == "Never":
        return "∞"
    v = float(x)
    if v >= 100_000:
        return f"{v / 1e5:.1f}e5"
    if v >= 1000:
        return f"{v / 1e3:.1f}e3"
    return f"{int(v)}" if v > 0 else str(x)


def env_table(perf: pd.DataFrame, env: str) -> pd.DataFrame:
    t = perf[perf["Environment"] == env][list(ENV_COLUMNS)].rename(columns=ENV_COLUMNS).copy()
    for c in [c for c in t.columns if c.startswith("Steps to")]:
        t[c] = t[c].apply(format_steps)
    for c in ["Performance @ 1M", "Performance @ 3M", "Performance @ 5M", "Early Slope"]:
        t[c] = t[c].apply(lambda v: f"{v:.3f}")
    t["Percent Runs > 0.8"] = t["Percent Runs > 0.8"].apply(lambda v: f"{v:.1f}%")
    return t


def _num(v):
    s = str(v)
    if s in ("∞", "Never"):
        return float("inf")
    for suf, mul in (("e5", 1e5), ("e3", 1e3)):
        if s.endswith(suf):
            return float(s[:-2]) * mul
    try:
        return float(s.rstrip("%"))
    except ValueError:
        return float("inf")


def env_latex(csv_path: Path, env: str) -> str:
    """LaTeX for one env table. Reads the CSV back (as create_latex_tables.py did), so performance
    values print as parsed floats (0.15, 0). Faithful to the original rules: values > 0.9 print as
    $>0.9$ and are never bold; otherwise the column maximum is bold; minimum steps are bold."""
    t = pd.read_csv(csv_path)
    step_cols = LATEX_STEP_COLS.get(env, DEFAULT_STEP_COLS)
    perf_cols = ["Performance @ 1M", "Performance @ 3M", "Performance @ 5M"]
    cols = ["Observation Type", *step_cols, *perf_cols, "Percent Runs > 0.8"]
    head = {c: c.replace("Steps to", "S to").replace("Performance @", "R @") for c in cols}
    head["Percent Runs > 0.8"] = "\\% Runs $>$ 0.8"
    best_min = {c: t[c].map(_num).min() for c in step_cols}
    best_max = {c: t[c].astype(float).max() for c in perf_cols}
    best_max["Percent Runs > 0.8"] = t["Percent Runs > 0.8"].str.replace("%", "").astype(float).max()

    def cell(v, c):
        if isinstance(v, (int, float)) and v == 0:
            v = 0  # -0.0 / 0.0 -> "0"
        if c in step_cols:
            n = _num(v)
            s = "$\\infty$" if str(v) == "∞" else str(v)
            return f"\\textbf{{{s}}}" if n == best_min[c] and n != float("inf") else s
        if c in perf_cols:
            if float(v) > 0.9:
                return "$>0.9$"
            return f"\\textbf{{{v}}}" if float(v) == best_max[c] else str(v)
        if c == "Percent Runs > 0.8":
            s = str(v).replace("%", "\\%")
            return f"\\textbf{{{s}}}" if float(str(v).rstrip("%")) == best_max[c] else s
        return str(v)

    lines = ["\\begin{table}[h]", "\\centering", "\\resizebox{\\textwidth}{!}{%",
             f"\\begin{{tabular}}{{l{'r' * (len(cols) - 1)}}}", "\\toprule",
             " & ".join(head[c] for c in cols) + " \\\\", "\\midrule"]
    for _, row in t.iterrows():
        lines.append(" & ".join(cell(row[c], c) for c in cols) + " \\\\")
    name = CAPTIONS.get(env, env.replace("_", " "))
    shown = "/".join(c.split()[-1] for c in step_cols)
    caption = (f"{name} Performance Analysis across observation types. S to {shown}: number of steps to reach mean "
               f"reward of {shown}. R @ 1M/3M/5M: mean reward at 1M/3M/5M steps. \\% Runs $>$ 0.8: percentage of "
               "runs that achieved mean reward $>$ 0.8.")
    lines += ["\\bottomrule", "\\end{tabular}%", "}", f"\\caption{{{caption}}}",
              f"\\label{{tab:{env.lower().replace('_', '')}}}", "\\end{table}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["summary", "performance", "env-tables"])
    ap.add_argument("--algo", default="PPO", choices=list(L.PROJECTS))
    ap.add_argument("--envs", nargs="*", default=["PPO_UP", "PPO_BUP"], help="env-tables: projects to tabulate")
    ap.add_argument("--exclude-mislabeled", action="store_true",
                    help="drop runs labeled BP-obs that ran without the b-thread state (see analysis/data.py)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    x = a.exclude_mislabeled
    suffix = "_excl" if x else ""
    out = a.out or sub_dir("tables")
    out.mkdir(parents=True, exist_ok=True)

    if a.what == "summary":
        t = summary_table(a.algo, exclude_mislabeled=x)
        print(t.to_string())
        tex = t.apply(bold_max, axis=0, result_type="expand").to_latex(
            index=True, escape=False, column_format="l" + "c" * len(t.columns),
            caption="Mean ± Std reward across environments, with improvement over Original.",
            label="tab:obs_perf_summary")
        t.to_csv(out / f"{a.algo}_summary{suffix}.csv")
        (out / f"{a.algo}_summary{suffix}.tex").write_text(tex, encoding="utf-8")
        print(f"wrote {out / f'{a.algo}_summary.csv'} and .tex")
    elif a.what == "performance":
        t = performance_table(a.algo, exclude_mislabeled=x)
        print(t.to_string(index=False))
        t.to_csv(out / f"{a.algo}_performance_analysis{suffix}.csv", index=False)
        print(f"wrote {out / f'{a.algo}_performance_analysis{suffix}.csv'}")
    else:
        algo = a.envs[0].split("_")[0]
        perf_path = out / f"{algo}_performance_analysis{suffix}.csv"
        perf = pd.read_csv(perf_path) if perf_path.exists() else performance_table(algo, exclude_mislabeled=x)
        for env in a.envs:
            t = env_table(perf, env)
            if t.empty:
                print(f"no rows for {env}")
                continue
            t.to_csv(out / f"{env}_table{suffix}.csv", index=False)
            (out / f"{env}_table{suffix}.txt").write_text(f"{env} Performance Analysis\n{'=' * 50}\n\n{t.to_string(index=False)}",
                                                  encoding="utf-8")
            (out / f"{env}_table{suffix}.tex").write_text(env_latex(out / f"{env}_table{suffix}.csv", env), encoding="utf-8")
            print(f"wrote {env}_table{suffix}.csv/.txt/.tex in {out}")


if __name__ == "__main__":
    main()
