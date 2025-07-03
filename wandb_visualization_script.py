import wandb
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

# --- SETTINGS ---
api = wandb.Api()
projects = ["your-entity/project1", "your-entity/project2"]  # <== Your wandb projects here
metric_name = "rollout/ep_rew_mean"
group_keys = ["use_bp", "use_bthreads_state", "add_general_BT", "frame_stack", "use_only_bp_obs"]

# --- HELPERS ---
def extract_config_flags(run, keys):
    return tuple(run.config.get(k, None) for k in keys)

# --- COLLECT DATA ---
all_data = []
for proj in projects:
    runs = api.runs(proj)
    for run in runs:
        try:
            cfg_flags = extract_config_flags(run, group_keys)
            df = run.history(keys=[metric_name], pandas=True)
            df = df[~df[metric_name].isna()]
            df["step"] = df.index
            df["cfg_group"] = cfg_flags
            df["run_id"] = run.id
            all_data.append(df)
        except Exception as e:
            print(f"Skipping run {run.name} due to error: {e}")

if not all_data:
    print("No valid data found.")
    exit()

df_all = pd.concat(all_data, ignore_index=True)

# --- AGGREGATE BY STEP + CONFIG GROUP ---
# Mean + standard error (std / sqrt(n))
agg = (
    df_all.groupby(["cfg_group", "step"])[metric_name]
    .agg(['mean', 'std', 'count'])
    .reset_index()
)
agg["stderr"] = agg["std"] / agg["count"].pow(0.5)

# --- PLOTTING ---
plt.figure(figsize=(12, 8))
palette = sns.color_palette("tab10", len(agg["cfg_group"].unique()))
color_map = {cfg: palette[i] for i, cfg in enumerate(sorted(agg["cfg_group"].unique()))}

for cfg, group in agg.groupby("cfg_group"):
    label = ", ".join(f"{k}={v}" for k, v in zip(group_keys, cfg))
    color = color_map[cfg]
    plt.plot(group["step"], group["mean"], label=label, color=color)
    plt.fill_between(group["step"], group["mean"] - group["stderr"], group["mean"] + group["stderr"], alpha=0.3, color=color)

plt.title(f"{metric_name} (mean ± std err)")
plt.xlabel("Step")
plt.ylabel(metric_name)
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.show()
