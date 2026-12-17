"""Train one agent.

    python scripts/train.py --config configs/experiments/ppo_doorkey8x8.yaml --variant bp_obs --seed 3
    python scripts/train.py --algo ppo --set env_id=MiniGrid-DoorKey-6x6-v0 total_timesteps=20000 wandb_mode=disabled
    python scripts/train.py --config X.yaml --variant original --print-config      # show the resolved config only

--set takes key=value pairs for any config field (see bpminigrid/training/config.py).
"""
import argparse
import json

from bpminigrid.training.config import make_config, resolve_run, to_dict


def parse_sets(pairs):
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"--set expects key=value, got {p!r}")
        k, v = p.split("=", 1)
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", help="experiment or run YAML")
    src.add_argument("--algo", choices=["ppo", "a2c", "dqn", "sac"], help="start from the algorithm defaults")
    ap.add_argument("--variant", help="observation variant name from configs/variants.yaml")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override config fields")
    ap.add_argument("--print-config", action="store_true")
    a = ap.parse_args()

    overrides = parse_sets(a.set)
    if a.config:
        cfg = resolve_run(a.config, variant=a.variant, seed=a.seed, overrides=overrides)
    else:
        if a.variant:
            from bpminigrid.training.config import load_variants
            overrides = {**load_variants()[a.variant]["flags"], **overrides}
        if a.seed is not None:
            overrides["seed"] = a.seed
        cfg = make_config(a.algo, overrides)

    print(json.dumps(to_dict(cfg), indent=1, default=str))
    if a.print_config:
        return
    from bpminigrid.training.train import train
    train(cfg)


if __name__ == "__main__":
    main()
