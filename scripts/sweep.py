"""Expand an experiment (variants x seeds) into Slurm jobs. Prints the sbatch commands; --submit sends them.

    python scripts/sweep.py configs/experiments/ppo_doorkey8x8.yaml                     # dry run, all variants/seeds
    python scripts/sweep.py configs/experiments/ppo_doorkey8x8.yaml --variants bp_obs original --seeds 3 --submit
    python scripts/sweep.py --from-wandb-run rontoh1/PPO_Doorkey8x8_final/abc123 --out configs/experiments/legacy/x.yaml

Run it on the cluster login node from the repo clone (it only calls sbatch).
Experiment YAML: `seeds:` is a list of seeds or an int N (seeds 0..N-1).
"""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

from bpminigrid.paths import sub_dir
from bpminigrid.training.config import CONFIG_CLASSES, load_variants, load_yaml, resolve_run

REPO = Path(__file__).resolve().parents[1]


def seeds_of(spec, override=None):
    spec = override if override is not None else spec
    if spec is None:
        return [1]
    if isinstance(spec, int):
        return list(range(spec))
    return list(spec)


def jobs(exp_path, variants=None, seeds=None, sets=()):
    exp = load_yaml(exp_path)
    known = load_variants()
    for v in variants or exp.get("variants") or [None]:
        if v is not None and v not in known:
            raise SystemExit(f"unknown variant {v!r}; known: {sorted(known)}")
        for s in seeds_of(exp.get("seeds"), seeds):
            args = ["--config", str(exp_path), "--seed", str(s)]
            if v:
                args += ["--variant", v]
            if sets:
                args += ["--set", *sets]
            # resolve now so config errors surface before anything is submitted
            resolve_run(exp_path, variant=v, seed=s, overrides=dict(x.split("=", 1) for x in sets))
            yield v, s, args


def from_wandb_run(path, out):
    """Write an experiment YAML from a past wandb run's config (replaces train_single_config.py)."""
    import wandb
    run = wandb.Api().run(path)
    cfg = dict(run.config)
    algo = str(cfg.get("algo", "ppo")).lower()
    names = set(CONFIG_CLASSES[algo].__dataclass_fields__)
    config = {k: v for k, v in sorted(cfg.items()) if k in names and k not in ("algo", "seed")}
    doc = {"description": f"imported from wandb run {path}", "algo": algo, "config": config, "seeds": 5}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(yaml.safe_dump(doc, sort_keys=False))
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", nargs="?")
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--seeds", type=int, nargs="*", help="explicit seed list")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--submit", action="store_true", help="actually call sbatch")
    ap.add_argument("--sbatch-args", default="", help='extra sbatch flags, e.g. "--time=3-00:00:00"')
    ap.add_argument("--from-wandb-run")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.from_wandb_run:
        return from_wandb_run(a.from_wandb_run, a.out or "configs/experiments/legacy/imported.yaml")
    if not a.experiment:
        ap.error("experiment YAML required")

    log_dir = sub_dir("slurm")
    name = Path(a.experiment).stem
    cmds = []
    for v, s, args in jobs(a.experiment, a.variants, a.seeds, a.set):
        cmd = ["sbatch", f"--job-name={name}-{v or 'run'}-s{s}", f"--output={log_dir}/%x-%j.out",
               *shlex.split(a.sbatch_args), "scripts/slurm/train.sbatch", *args]
        cmds.append(cmd)
        print(shlex.join(cmd))
    print(f"# {len(cmds)} job(s)", "submitting" if a.submit else "(dry run; add --submit)", file=sys.stderr)
    if a.submit:
        for cmd in cmds:
            subprocess.run(cmd, cwd=REPO, check=True)


if __name__ == "__main__":
    main()
