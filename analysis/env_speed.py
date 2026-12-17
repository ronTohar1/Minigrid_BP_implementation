"""Steps-per-second of a plain MiniGrid env vs its BP version (random actions).

    python analysis/env_speed.py --env MiniGrid-DoorKey-8x8-v0 --steps 5000
    python analysis/env_speed.py --env MiniGrid-Unlock-v0 --bthreads-state --strategies

Ported from bp_env_comparisons/utils.py (measure_time_for_steps / compare_envs_times).
"""
import argparse
from time import perf_counter

from bpminigrid.envs.factory import create_minigrid_custome_bp_env, create_minigrid_env


def steps_per_second(env, num_steps, seed):
    env.reset(seed=seed)
    env.action_space.seed(seed)
    done = False
    start = perf_counter()
    for _ in range(num_steps):
        if done:
            env.reset()
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        done = terminated or truncated
    return num_steps / (perf_counter() - start)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="MiniGrid-DoorKey-8x8-v0")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--max-episode-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bthreads-state", action="store_true", help="add the b-thread state observation")
    ap.add_argument("--strategies", action="store_true", help="add the BP strategy channels")
    a = ap.parse_args()
    plain = create_minigrid_env(a.env, max_episode_steps=a.max_episode_steps)
    bp = create_minigrid_custome_bp_env(a.env, max_episode_steps=a.max_episode_steps, add_strategies=a.strategies,
                                        use_bthreads_state=a.bthreads_state)
    p, b = steps_per_second(plain, a.steps, a.seed), steps_per_second(bp, a.steps, a.seed)
    print(f"{a.env}: plain {p:,.0f} steps/s, BP {b:,.0f} steps/s, BP is {p / b:.2f}x slower")


if __name__ == "__main__":
    main()
