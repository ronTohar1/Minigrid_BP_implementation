"""BP-implemented env vs real MiniGrid: same layout, same actions -> same obs/reward/done?

Ported from the old cluster copy's tests/utils.py (check_envs_same /
extract_map_args_from_minigrid_env), without plotting. Works on both code layouts.

    python tests/equivalence_check.py [--code-root CHECKOUT] [--episodes 30]
"""
from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np

ENV_IDS = ["MiniGrid-Empty-Random-6x6-v0", "MiniGrid-DoorKey-6x6-v0", "MiniGrid-DoorKey-8x8-v0",
           "MiniGrid-Unlock-v0", "MiniGrid-UnlockPickup-v0", "MiniGrid-BlockedUnlockPickup-v0"]
MAX_STEPS = 100


def _imports():
    try:
        from bpminigrid.envs import factory
        from bpminigrid.envs.base import MapArguments
        from bpminigrid.common import INT_TO_DIR
    except ImportError:
        from minigrid_implementation import environment_initilization as factory
        from minigrid_implementation.minigrid_bp_environments.bp_minigrid_base_env import MapArguments
        from minigrid_implementation.utilities import INT_TO_DIR
    return factory, MapArguments, INT_TO_DIR


def map_args_from_minigrid(env, MapArguments, INT_TO_DIR):
    env = env.unwrapped
    objs = [(i, j, e) for i in range(env.grid.width) for j in range(env.grid.height)
            if (e := env.grid.get(i, j)) is not None and e.type != "wall"]

    def first(t):
        loc = [(i, j) for i, j, e in objs if e.type == t]
        return loc[0] if loc else None

    def color(loc):
        return env.grid.get(*loc).color if loc is not None else None

    key, door, goal, ball, box = first("key"), first("door"), first("goal"), first("ball"), first("box")
    # colors only when the object exists; otherwise keep MapArguments defaults (as a normal reset does)
    colors = {name: color(loc) for name, loc in
              (("key_color", key), ("door_color", door), ("ball_color", ball), ("box_color", box)) if loc is not None}
    return MapArguments(rows=env.grid.height, cols=env.grid.width,
                        agent_direction=INT_TO_DIR[env.agent_dir], agent_location=env.agent_pos,
                        key_location=key, door_location=door, goal_location=goal,
                        split_idx=door[0] if door is not None else None,
                        blocking_object_location=ball, pickup_goal_object_location=box, **colors)


def _innermost(env):
    while hasattr(env, "env"):
        env = env.env
    return env


def _reset_pair(ref, bp, seed, MapArguments, INT_TO_DIR):
    obs_ref, _ = ref.reset(seed=seed)
    inner = _innermost(bp)
    raw, _ = inner.reset(seed=seed, default_map_args=map_args_from_minigrid(ref, MapArguments, INT_TO_DIR))
    return obs_ref, bp.observation(raw)


def check_env(env_id: str, episodes: int, seed: int = 0) -> tuple[int, list[str]]:
    factory, MapArguments, INT_TO_DIR = _imports()
    ref = factory.create_minigrid_env(env_id, max_episode_steps=MAX_STEPS)
    bp = factory.create_minigrid_custome_bp_env(env_id, max_episode_steps=MAX_STEPS)
    rng = np.random.default_rng(seed)
    random.seed(seed)
    failures, steps_ok = [], 0
    for ep in range(episodes):
        o1, o2 = _reset_pair(ref, bp, seed + ep, MapArguments, INT_TO_DIR)
        if not np.array_equal(o1, o2):
            failures.append(f"ep{ep} reset obs differ ({int((o1 != o2).sum())} cells)")
            continue
        for t in range(MAX_STEPS + 5):
            a = int(rng.integers(0, 7))
            o1, r1, te1, tr1, _ = ref.step(a)
            o2, r2, te2, tr2, _ = bp.step(a)
            bad = [n for n, ok in (("obs", np.array_equal(o1, o2)), ("reward", np.isclose(r1, r2)),
                                   ("terminated", te1 == te2), ("truncated", tr1 == tr2)) if not ok]
            if bad:
                failures.append(f"ep{ep} step{t + 1} action{a}: {','.join(bad)} (r {r1:.3f}/{r2:.3f})")
                break
            steps_ok += 1
            if te1 or tr1:
                break
    return steps_ok, failures


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code-root")
    p.add_argument("--episodes", type=int, default=30)
    a = p.parse_args()
    if a.code_root:
        sys.path.insert(0, os.path.expanduser(a.code_root))
    for env_id in ENV_IDS:
        try:
            ok, fails = check_env(env_id, a.episodes)
            print(f"{env_id}: {a.episodes - len(fails)}/{a.episodes} episodes equivalent, {ok} steps ok", flush=True)
            for f in fails[:5]:
                print("   ", f)
        except Exception as e:
            print(f"{env_id}: ERROR {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
