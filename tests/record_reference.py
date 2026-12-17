"""Record (or replay) reference trajectories for every environment factory path.

Used once on the ORIGINAL code to produce tests/reference/*.npz, and by
tests/test_env_reference.py to replay the same seeds/actions on the current code.

    python tests/record_reference.py --out tests/reference              # current code
    python tests/record_reference.py --code-root ~/old_copy --out /tmp/x  # another checkout

Seeding: BPGymEnv.reset() ignores its seed argument (original behavior, kept on purpose),
so before each episode we seed python `random`, numpy's global RNG and the innermost env.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

ENV_IDS = [
    "MiniGrid-Empty-Random-6x6-v0",
    "MiniGrid-DoorKey-6x6-v0",
    "MiniGrid-DoorKey-8x8-v0",
    "MiniGrid-Unlock-v0",
    "MiniGrid-UnlockPickup-v0",
    "MiniGrid-BlockedUnlockPickup-v0",
]
MAX_EPISODE_STEPS = 60
N_STEPS = 300
SEED = 1234

# (case name, factory name, kwargs)
VARIANTS = [
    ("plain", "minigrid", {}),
    ("plain_framestack3", "minigrid", {"frame_stack": 3}),
    ("bpgym_strats", "bp", {"add_general_BT": True}),
    ("custom", "custom", {}),
    ("custom_bthreads", "custom", {"use_bthreads_state": True}),
    ("custom_strats", "custom", {"add_strategies": True, "add_general_BT": True}),
    ("custom_bthreads_strats", "custom", {"use_bthreads_state": True, "add_strategies": True, "add_general_BT": True}),
    ("custom_bp_obs_only", "custom", {"use_bthreads_state": True, "bp_obs_only": True}),
]


def get_factories():
    """Return {name: callable(env_id, max_episode_steps, **kw)} from whichever layout is importable."""
    try:
        from bpminigrid.envs import factory as f  # new layout
    except ImportError:
        from minigrid_implementation import environment_initilization as f  # original layout
    return {
        "minigrid": f.create_minigrid_env,
        "bp": f.create_minigrid_bp_env,
        "custom": f.create_minigrid_custome_bp_env,
    }


def _flatten_obs(obs) -> dict[str, np.ndarray]:
    if isinstance(obs, dict):
        return {k: np.asarray(v) for k, v in sorted(obs.items())}
    return {"obs": np.asarray(obs)}


def _innermost(env):
    while hasattr(env, "env"):
        env = env.env
    return env


def _seed_all(seed: int, env) -> None:
    random.seed(seed)
    np.random.seed(seed)
    inner = _innermost(env)
    inner.reset(seed=seed)


def run_case(factory, env_id: str, kwargs: dict, seed: int = SEED, n_steps: int = N_STEPS) -> dict[str, np.ndarray]:
    """Run a fixed action sequence with deterministic resets; return stacked arrays."""
    env = factory(env_id, max_episode_steps=MAX_EPISODE_STEPS, **kwargs)
    actions = np.random.default_rng(seed).integers(0, env.action_space.n, size=n_steps)
    obs_log: dict[str, list] = {}
    rewards, terms, truncs, is_reset = [], [], [], []

    def log_obs(o, reset_flag):
        for k, v in _flatten_obs(o).items():
            obs_log.setdefault(k, []).append(v)
        is_reset.append(reset_flag)

    episode = 0
    _seed_all(seed + episode, env)
    obs, _ = env.reset(seed=seed + episode)
    log_obs(obs, True)
    rewards.append(0.0); terms.append(False); truncs.append(False)
    for a in actions:
        obs, r, term, trunc, _ = env.step(int(a))
        log_obs(obs, False)
        rewards.append(float(r)); terms.append(bool(term)); truncs.append(bool(trunc))
        if term or trunc:
            episode += 1
            _seed_all(seed + episode, env)
            obs, _ = env.reset(seed=seed + episode)
            log_obs(obs, True)
            rewards.append(0.0); terms.append(False); truncs.append(False)
    env.close()
    out = {f"obs/{k}": np.stack(v) for k, v in obs_log.items()}
    out.update(actions=actions, rewards=np.array(rewards), terminated=np.array(terms),
               truncated=np.array(truncs), is_reset=np.array(is_reset))
    return out


def all_cases():
    for env_id in ENV_IDS:
        short = env_id.replace("MiniGrid-", "").replace("-v0", "")
        for name, factory_name, kwargs in VARIANTS:
            yield f"{short}__{name}", env_id, factory_name, kwargs


def digest(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        h.update(k.encode()); h.update(np.ascontiguousarray(arrays[k]).tobytes())
    return h.hexdigest()[:16]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code-root", help="prepend this checkout to sys.path (original layout)")
    p.add_argument("--out", required=True)
    p.add_argument("--only", default=None, help="substring filter on case names")
    args = p.parse_args()
    if args.code_root:
        sys.path.insert(0, os.path.expanduser(args.code_root))
    factories = get_factories()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    index = {}
    for case, env_id, fname, kwargs in all_cases():
        if args.only and args.only not in case:
            continue
        try:
            arrays = run_case(factories[fname], env_id, kwargs)
        except Exception as e:  # record that the original code fails for this combination
            index[case] = {"env_id": env_id, "factory": fname, "kwargs": kwargs,
                           "error": f"{type(e).__name__}: {e}"}
            print(f"[error] {case}: {type(e).__name__}: {e}", flush=True)
            continue
        np.savez_compressed(out / f"{case}.npz", **arrays)
        index[case] = {"env_id": env_id, "factory": fname, "kwargs": kwargs, "digest": digest(arrays),
                       "steps": int(len(arrays["rewards"])), "episodes": int(arrays["is_reset"].sum()),
                       "reward_sum": float(arrays["rewards"].sum())}
        print(f"[ok] {case}: {index[case]['digest']} eps={index[case]['episodes']} R={index[case]['reward_sum']:.3f}", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
