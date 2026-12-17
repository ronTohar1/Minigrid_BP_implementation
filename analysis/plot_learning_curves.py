"""Paper learning-curve figures (mean episode reward +- stderr per observation variant).

    python analysis/plot_learning_curves.py --algo A2C                 # one figure per A2C project
    python analysis/plot_learning_curves.py --projects PPO_UP PPO_BUP --format png

Writes <BPM_OUTPUT_DIR>/figures/<project>_results.<fmt> and <project>_legend.<fmt>.
Smoothing rules are the notebook's: A2C, RPPO and PPO "Original" curves are smoothed (window 20;
150 for A2C 8x8/UP and RPPO). Use --no-smooth to disable.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import labels as L  # noqa: E402
from data import load_project, with_labels  # noqa: E402

from bpminigrid.paths import sub_dir  # noqa: E402


def smooth(series, window):
    return series.rolling(window=window, min_periods=1, center=True).mean()


def smoothing_window(project, label):
    if label == L.RPPO:
        return 150
    if "A2C" in project and ("8x8" in project or "UP" in project):
        return 150
    return 20


def should_smooth(project, label):
    return "A2C" in project or label == L.RPPO or ("PPO" in project and label == L.ORIGINAL)


def save_legend(handles, names, path, fmt):
    custom = [Line2D([0], [0], color=h.get_color(), linestyle=h.get_linestyle(), marker=h.get_marker(), linewidth=5,
                     markersize=18 if h.get_marker() not in (None, "None", "") else 0) for h in handles]
    fig = plt.figure(figsize=(len(custom) * 1.2, 2.5))
    fig.legend(custom, names, loc="center", ncol=(len(custom) + 1) // 2, fontsize=50, frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", format=fmt)
    plt.close(fig)


def plot_project(project, out_dir, fmt="pdf", use_smoothing=True, exclude_mislabeled=False):
    df = load_project(project, exclude_mislabeled)
    suffix = "_excl" if exclude_mislabeled else ""
    if df is None or df.empty:
        return None
    agg = df.groupby(["cfg_group", "global_step"])[L.METRIC].agg(["mean", "std", "count"]).reset_index()
    agg["stderr"] = agg["std"] / agg["count"].pow(0.5)
    agg["label"] = agg["cfg_group"].apply(L.interpret_label)
    agg["dashed"] = agg["cfg_group"].apply(lambda c: not (c[0] or c[1]))  # no strategies and no BP-obs

    labels = sorted(agg["label"].unique())
    palette = sns.color_palette("colorblind", len(labels))
    colors = {lab: palette[i] for i, lab in enumerate(labels)}
    plt.figure(figsize=(12, 8))
    for (label, dashed), g in agg.groupby(["label", "dashed"]):
        if label == L.SYMBOLIC:
            continue
        g = g.sort_values("global_step")
        mean, err = g["mean"], g["stderr"]
        if use_smoothing and should_smooth(project, label):
            w = smoothing_window(project, label)
            mean, err = smooth(mean, w), smooth(err, w)
        style = dict(label=label, color=colors[label], linestyle="--" if dashed else "-")
        if label == L.BP_OBS:
            style.update(linewidth=3, marker="^", markersize=15, markevery=max(1, len(g) // 20))
        elif label == L.RPPO:
            style.update(linewidth=3, marker="o", markersize=8, markevery=max(1, len(g) // 20))
        plt.plot(g["global_step"], mean, **style)
        plt.fill_between(g["global_step"], mean - err, mean + err, alpha=0.3, color=colors[label])

    name = L.short(project)
    plt.xlabel("Step", fontsize=30)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    handles, names = plt.gca().get_legend_handles_labels()
    if handles:
        save_legend(handles, names, out_dir / f"{name}_legend{suffix}.{fmt}", fmt)
    limit = L.STEP_LIMITS.get(name)
    if limit is not None and (df["step"] <= limit).any():
        plt.xlim(0, df.loc[df["step"] <= limit, "global_step"].max())
    plt.gca().yaxis.get_offset_text().set_fontsize(50)
    plt.tight_layout()
    path = out_dir / f"{name}_results{suffix}.{fmt}"
    plt.savefig(path, bbox_inches="tight", format=fmt)
    plt.close()
    print(f"wrote {path}")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=list(L.PROJECTS))
    ap.add_argument("--projects", nargs="*", help="project names (default: first project of each env of --algo)")
    ap.add_argument("--format", default="pdf", choices=["pdf", "png", "svg"])
    ap.add_argument("--no-smooth", action="store_true")
    ap.add_argument("--exclude-mislabeled", action="store_true",
                    help="drop runs labeled BP-obs that ran without the b-thread state (see analysis/data.py)")
    ap.add_argument("--out", type=Path, default=None, help="default <BPM_OUTPUT_DIR>/figures")
    a = ap.parse_args()
    projects = a.projects or [ps[0] for ps in L.PROJECTS[a.algo or "A2C"].values()]
    out = a.out or sub_dir("figures")
    out.mkdir(parents=True, exist_ok=True)
    for p in projects:
        plot_project(p, out, a.format, not a.no_smooth, a.exclude_mislabeled)


if __name__ == "__main__":
    main()
