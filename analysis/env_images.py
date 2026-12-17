"""Save fully observed renders of the MiniGrid envs used in the paper.

    python analysis/env_images.py                       # paper envs, seed from MiniGrid default
    python analysis/env_images.py --envs MiniGrid-Unlock-v0 --seed 3

Ported from save_minigrid_env_images.py. Writes <BPM_OUTPUT_DIR>/figures/env_images/<name>.png.
"""
import argparse
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401  (registers the envs)
from minigrid.wrappers import FullyObsWrapper, ImgObsWrapper
from PIL import Image

from bpminigrid.paths import sub_dir

PAPER_ENVS = {
    "MiniGrid-Empty-6x6-v0": "empty6x6",
    "MiniGrid-DoorKey-6x6-v0": "doorkey6x6",
    "MiniGrid-BlockedUnlockPickup-v0": "blockedunlockpickup",
    "MiniGrid-DoorKey-8x8-v0": "doorkey8x8",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envs", nargs="*", default=list(PAPER_ENVS))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or sub_dir("figures") / "env_images"
    out.mkdir(parents=True, exist_ok=True)
    for env_id in a.envs:
        env = ImgObsWrapper(FullyObsWrapper(gym.make(env_id, render_mode="rgb_array")))
        env.reset(seed=a.seed)
        name = PAPER_ENVS.get(env_id, env_id.replace("MiniGrid-", "").lower())
        Image.fromarray(env.render()).save(out / f"{name}.png")
        env.close()
        print(f"wrote {out / f'{name}.png'}")


if __name__ == "__main__":
    main()
