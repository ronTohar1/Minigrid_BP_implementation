"""Single source for paper wandb projects, step limits and run labels.

Ported from visualize_wandb_graphs.ipynb (setup cell). Labels are derived from run-config flags,
so runs launched with the new configs/variants.yaml get the same labels as the paper runs.
"""
from __future__ import annotations

ENTITY = "rontoh1"
METRIC = "rollout/ep_rew_mean"
GROUP_KEYS = ["use_bp", "use_bthreads_state", "frame_stack", "use_only_bp_obs", "rppo", "symbolic_obs"]

ORIGINAL = "Original"
BP_OBS = "BP-observation"
ORIGINAL_STRATEGIES = "Original + Strategies"
BP_OBS_ORIGINAL = "BP-observation + Original"
BP_OBS_ORIGINAL_STRATEGIES = "BP-obs + Original + Strategies"
FRAME_STACK = "Frame-Stack"
RPPO = "RPPO"
SYMBOLIC = "Symbolic-obs"
LABELS = [ORIGINAL, BP_OBS, ORIGINAL_STRATEGIES, BP_OBS_ORIGINAL, BP_OBS_ORIGINAL_STRATEGIES, FRAME_STACK, RPPO]
# row order used in the paper tables (notebook: new_order = [0,5,6,2,1,3,4])
TABLE_ORDER = [ORIGINAL, FRAME_STACK, RPPO, ORIGINAL_STRATEGIES, BP_OBS, BP_OBS_ORIGINAL, BP_OBS_ORIGINAL_STRATEGIES]

# canonical env -> projects whose runs are merged for that env
PPO_PROJECTS = {
    "Empty6x6Rand": ["PPO_empty6x6Rand", "PPO_Empty6x6Rand_final"],
    "Unlock": ["PPO_unlock", "PPO_Unlock_final"],
    "DoorKey6x6": ["PPO_doorkey_6x6", "PPO_Doorkey6x6_final"],
    "DoorKey8x8": ["PPO_doorkey_8x8", "PPO_Doorkey8x8_final"],
    "BlockedUnlockPickup": ["PPO_BUP", "PPO_BlockedUnlockPickup_final"],
    "UnlockPickup": ["PPO_UP", "PPO_UnlockPickup_final"],
}
A2C_PROJECTS = {
    "Empty6x6Rand": ["A2C_empty6x6Rand"],
    "Unlock": ["A2C_unlock"],
    "DoorKey6x6": ["A2C_doorkey6x6"],
    "DoorKey8x8": ["A2C_doorkey8x8"],
    "UnlockPickup": ["A2C_UP"],
}
PROJECTS = {"PPO": PPO_PROJECTS, "A2C": A2C_PROJECTS}

# rollout-index limit per project (tables use rows with step <= limit)
STEP_LIMITS = {
    "PPO_empty6x6Rand": 15, "PPO_doorkey_6x6": 50, "PPO_doorkey_8x8": 183, "PPO_unlock": 60,
    "PPO_UP": 243, "PPO_BUP": 244, "A2C_doorkey6x6": 441, "A2C_doorkey8x8": 300, "A2C_empty6x6Rand": 150,
}
# global-step budget per project (crashed runs below 90% of it are dropped)
GLOBAL_STEP_LIMITS = {
    "PPO_empty6x6Rand": 250_000, "PPO_doorkey_6x6": 1_000_000, "PPO_doorkey_8x8": 3_000_000,
    "PPO_unlock": 1_000_000, "PPO_UP": 5_000_000, "PPO_BUP": 5_000_000,
    "PPO_Empty6x6Rand_final": 250_000, "PPO_Unlock_final": 1_000_000, "PPO_Doorkey6x6_final": 1_000_000,
    "PPO_Doorkey8x8_final": 3_000_000, "PPO_BlockedUnlockPickup_final": 5_000_000,
    "PPO_UnlockPickup_final": 5_000_000,
    "A2C_doorkey6x6": 2_750_000, "A2C_doorkey8x8": 6_500_000, "A2C_empty6x6Rand": 1_000_000,
    "A2C_unlock": 3_000_000, "A2C_UP": 10_000_000,
}


def short(project: str) -> str:
    """'rontoh1/PPO_UP' or 'PPO_UP' -> 'PPO_UP'"""
    return project.split("/")[-1]


def full(project: str) -> str:
    return project if "/" in project else f"{ENTITY}/{project}"


def config_flags(config: dict) -> tuple:
    return tuple(config.get(k, None) for k in GROUP_KEYS)


def interpret_label(cfg: tuple) -> str:
    """Flags tuple (GROUP_KEYS order) -> paper label. Same rule order as the notebook."""
    use_bp, use_bthreads_state, frame_stack, use_only_bp_obs, rppo, symbolic_obs = cfg
    if symbolic_obs:
        return SYMBOLIC
    if rppo:
        return RPPO
    if use_only_bp_obs:
        return BP_OBS
    if all(x in (False, None) for x in cfg):
        return ORIGINAL
    if use_bthreads_state and not use_bp:
        return BP_OBS_ORIGINAL
    if use_bthreads_state and use_bp:
        return BP_OBS_ORIGINAL_STRATEGIES
    if not use_bthreads_state and use_bp:
        return ORIGINAL_STRATEGIES
    if frame_stack:
        return FRAME_STACK
    return "other"
