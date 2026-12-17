"""Training configuration: one dataclass per algorithm, YAML loading, experiment expansion.

Field names are unchanged from the original train/configurations/*.py: they are logged to wandb
and the analysis labels runs by them (analysis/labels.py).
"""
from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, Optional, Union

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "configs"


@dataclass
class BaseConfiguration:
    algo: str = "ppo"
    """ppo | a2c | dqn | sac (ppo + rppo=True -> RecurrentPPO)"""
    exp_name: str = "experiment"
    """wandb project name"""
    logdir: Optional[str] = None
    """TensorBoard dir; default <BPM_OUTPUT_DIR>/tensorboard"""
    seed: int = 1
    save_model: bool = False
    """save the final model to <BPM_OUTPUT_DIR>/models/<run_id>/final_model.zip"""
    verbose: int = 0
    env_id: str = "MiniGrid-DoorKey-5x5-v0"
    total_timesteps: int = 3_000_000
    num_envs: int = 6
    network_architecture: str = "[64]"
    """policy/value MLP after the feature extractor, as a python list literal"""
    feature_extractor_final_dim: int = 128
    policy: str = "CnnPolicy"
    max_steps_per_episode: int = 500
    bp_hidden_layer: int = 256
    bp_features_dim: int = 128
    custom_bp_env: bool = False
    """use the BP-implemented environment (bpminigrid.envs.minigrid_bp)"""
    use_bthreads_state: bool = False
    """add b-thread states to the observation (BP-observation)"""
    use_bp: bool = False
    """add BP strategies to the observation"""
    frame_stack: Optional[int] = None
    add_general_BT: bool = False
    """add general b-threads to the BP strategies"""
    use_only_bp_obs: bool = False
    """observation = b-thread states only"""
    symbolic_obs: bool = False
    """kept for wandb-config compatibility; not used by the env factory (as in the original code)"""
    # --- run plumbing (new; not hyperparameters) ---
    eval_freq: int = 10_000
    """EvalCallback frequency (calls per env); best model saved to the outputs dir"""
    wandb_mode: str = "online"
    """online | offline | disabled"""
    progress_bar: bool = True


@dataclass
class PPOConfiguration(BaseConfiguration):
    learning_rate: Union[float, str] = 3e-4
    n_steps: int = 2048
    batch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: Union[float, str] = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: Optional[float] = None
    policy: str = "MlpPolicy"
    n_epochs: int = 10
    use_sde: bool = False
    sde_sample_freq: int = -1
    rppo: bool = False
    """use sb3_contrib.RecurrentPPO"""


@dataclass
class A2CConfiguration(BaseConfiguration):
    algo: str = "a2c"
    learning_rate: float = 7e-4
    n_steps: int = 5
    gamma: float = 0.99
    gae_lambda: float = 1.0
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    rms_prop_eps: float = 1e-5
    use_rms_prop: bool = True
    use_sde: bool = False
    sde_sample_freq: int = -1
    policy: str = "CnnPolicy"
    normalize_advantage: bool = True


@dataclass
class DQNConfiguration(BaseConfiguration):
    algo: str = "dqn"
    env_id: str = "MiniGrid-DoorKey-5x5-v0"
    total_timesteps: int = 100_000
    learning_rate: float = 0.0001
    num_envs: int = 6
    buffer_size: int = 10000
    gamma: float = 0.99
    tau: float = 0.8
    batch_size: int = 128
    exploration_fraction: float = 0.5
    learning_starts: int = 10000
    train_freq: int = 10


@dataclass
class SACConfiguration(BaseConfiguration):
    """SB3 SAC needs a continuous action space; MiniGrid's is discrete. Kept for completeness."""
    algo: str = "sac"
    learning_rate: float = 3e-4
    buffer_size: int = 100_000
    batch_size: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    train_freq: int = 1
    gradient_steps: int = 1
    ent_coef: Literal["auto"] = "auto"
    target_update_interval: int = 1
    target_entropy: Optional[float] = None
    use_sde: bool = False
    sde_sample_freq: int = -1
    policy: str = "CnnPolicy"


CONFIG_CLASSES = {"ppo": PPOConfiguration, "a2c": A2CConfiguration, "dqn": DQNConfiguration, "sac": SACConfiguration}
BASE_FIELDS = {f.name for f in fields(BaseConfiguration)}


def algo_kwargs(cfg: BaseConfiguration) -> dict:
    """Constructor kwargs for the SB3 algorithm: everything the algo dataclass adds to the base."""
    return {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.name not in BASE_FIELDS and f.name != "rppo"}


def _parse_scalar(text: str) -> Any:
    """'1e-4' -> 1e-4 (PyYAML would keep it a string), 'null' -> None, 'true' -> True, else str."""
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    parsed = yaml.safe_load(text)
    return parsed if isinstance(parsed, (bool, type(None))) else text


def _coerce(value: Any, tp) -> Any:
    """Convert CLI/YAML values to the field's type. Strings stay strings for str fields."""
    if tp is str:
        return value if value is None else str(value)
    if isinstance(value, str):
        value = _parse_scalar(value)
    args = typing.get_args(tp) if typing.get_origin(tp) is Union else (tp,)
    if float in args and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def make_config(algo: str, values: dict) -> BaseConfiguration:
    """Build the algo's dataclass from a dict; unknown keys are an error (no silent typos)."""
    cls = CONFIG_CLASSES[algo.lower()]
    hints = typing.get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise KeyError(f"unknown config keys for {algo}: {sorted(unknown)}")
    kw = {k: _coerce(v, hints[k]) for k, v in values.items()}
    kw["algo"] = algo.lower()
    return cls(**kw)


def load_yaml(path: Union[str, Path]) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_variants(path: Union[str, Path] = CONFIG_DIR / "variants.yaml") -> dict:
    return load_yaml(path)["variants"]


def resolve_run(config_path: Union[str, Path], variant: Optional[str] = None, seed: Optional[int] = None,
                overrides: Optional[dict] = None) -> BaseConfiguration:
    """Experiment YAML (+ variant, seed, overrides) -> config dataclass.

    Experiment YAML keys: algo, config (dict of fields), variants (list of names from
    configs/variants.yaml, optional), variant_config ({variant: {field: value}}, optional, applied after
    the variant's flags), seeds (optional). A plain run YAML is just algo + config.
    """
    exp = load_yaml(config_path)
    values = dict(exp.get("config", {}))
    if variant is not None:
        allowed = exp.get("variants")
        if allowed is not None and variant not in allowed:
            raise KeyError(f"variant {variant!r} not in {config_path} (has {allowed})")
        values.update(load_variants()[variant]["flags"])
        values.update((exp.get("variant_config") or {}).get(variant, {}))
    if seed is not None:
        values["seed"] = seed
    values.update(overrides or {})
    return make_config(exp["algo"], values)


def load_wandb_config_file(config_class, config_path) -> BaseConfiguration:
    """Read a wandb-exported config.yaml ({key: {value: ...}}), keeping only known fields."""
    data = load_yaml(config_path)
    names = {f.name for f in fields(config_class)}
    values = {k: v["value"] for k, v in data.items() if isinstance(v, dict) and "value" in v and k in names}
    return config_class(**values)


def to_dict(cfg: BaseConfiguration) -> dict:
    return dataclasses.asdict(cfg)
