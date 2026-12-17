"""One generic training loop for every algorithm and observation variant.

Ported from the cluster copy's train/train_general_agent.py. Behavior kept: env construction,
feature-extractor and policy selection, the wandb run config, EvalCallback + best-model upload.
Changed: all outputs go under BPM_OUTPUT_DIR; the algorithm comes from cfg.algo.
"""
from __future__ import annotations

import ast
import os
import subprocess

from stable_baselines3 import A2C, DQN, PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
from stable_baselines3.common.env_util import make_vec_env

from bpminigrid.envs.factory import create_minigrid_bp_env, create_minigrid_custome_bp_env, create_minigrid_env
from bpminigrid.features.extractors import BPMinigridFeatureExtractor, BPObsOnlyFeatureExtractor
from bpminigrid.paths import REPO_ROOT, sub_dir
from bpminigrid.training.config import BaseConfiguration, algo_kwargs, to_dict

ALGOS = {"ppo": PPO, "a2c": A2C, "dqn": DQN, "sac": SAC}


def algo_class(cfg: BaseConfiguration):
    if cfg.algo == "ppo" and getattr(cfg, "rppo", False):
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO
    return ALGOS[cfg.algo]


def select_policy(cfg: BaseConfiguration) -> str:
    policy = cfg.policy
    if cfg.use_bthreads_state:
        policy = "MultiInputPolicy"
    if getattr(cfg, "rppo", False):
        policy = "MultiInputLstmPolicy" if cfg.use_bthreads_state else "MlpLstmPolicy"
    return policy


def env_factory(cfg: BaseConfiguration, render_mode="rgb_array"):
    """Return a no-arg env constructor (same branching as the original make_env)."""
    def make():
        if cfg.use_bp and not cfg.custom_bp_env:
            return create_minigrid_bp_env(env_name=cfg.env_id, max_episode_steps=cfg.max_steps_per_episode,
                                          frame_stack=cfg.frame_stack, add_general_BT=cfg.add_general_BT,
                                          render_mode=render_mode)
        if cfg.custom_bp_env:
            return create_minigrid_custome_bp_env(env_name=cfg.env_id, max_episode_steps=cfg.max_steps_per_episode,
                                                  add_strategies=cfg.use_bp, add_general_BT=cfg.add_general_BT,
                                                  use_bthreads_state=cfg.use_bthreads_state,
                                                  frame_stack=cfg.frame_stack, bp_obs_only=cfg.use_only_bp_obs)
        return create_minigrid_env(env_name=cfg.env_id, max_episode_steps=cfg.max_steps_per_episode,
                                   frame_stack=cfg.frame_stack, render_mode=render_mode)
    return make


def policy_kwargs_for(cfg: BaseConfiguration, observation_space):
    fe_kwargs = dict(features_dim=cfg.feature_extractor_final_dim)
    if cfg.custom_bp_env and cfg.use_bthreads_state:
        fe_kwargs.update(bp_hidden_layer=cfg.bp_hidden_layer, bp_features_dim=cfg.bp_features_dim)
    fe_class = BPObsOnlyFeatureExtractor if cfg.use_only_bp_obs else BPMinigridFeatureExtractor
    kwargs = dict(features_extractor_class=fe_class, features_extractor_kwargs=fe_kwargs,
                  net_arch=ast.literal_eval(cfg.network_architecture))
    return kwargs, str(fe_class(observation_space, **fe_kwargs))


def _shapes(obj):
    if isinstance(obj, dict):
        return {k: _shapes(v) for k, v in obj.items()}
    return str(obj.shape) if hasattr(obj, "shape") else str(type(obj))


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


class WandbSaveBestModelCallback(BaseCallback):
    def __init__(self, save_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path

    def _on_step(self) -> bool:
        import wandb
        path = os.path.join(self.save_path, "best_model.zip")
        if self.verbose > 0:
            print(f"Uploading new best model to WandB: {path}")
        wandb.save(path, base_path=self.save_path)
        return True


def train(cfg: BaseConfiguration):
    import wandb
    from wandb.integration.sb3 import WandbCallback

    os.environ.setdefault("WANDB_DIR", str(sub_dir("wandb")))
    logdir = cfg.logdir or str(sub_dir("tensorboard"))
    make_env = env_factory(cfg)
    env = make_vec_env(make_env, n_envs=cfg.num_envs, seed=cfg.seed)
    policy_kwargs, fe_repr = policy_kwargs_for(cfg, make_env().observation_space)

    config = to_dict(cfg)
    config["feature_extractor_cnn_architecture"] = fe_repr
    config["git_commit"] = _git_commit()
    run = wandb.init(project=cfg.exp_name, config=config, mode=cfg.wandb_mode,
                     sync_tensorboard=True, monitor_gym=False)

    obs, _ = env.envs[0].reset()
    run.log({"first_image": wandb.Image(env.envs[0].render())})
    run.log({"Observation space": _shapes(obs)})
    print(f"observation shape {_shapes(obs)}")

    model = algo_class(cfg)(select_policy(cfg), env, **algo_kwargs(cfg), policy_kwargs=policy_kwargs,
                            verbose=cfg.verbose, tensorboard_log=logdir)

    save_path = str(sub_dir("models") / run.id)
    eval_callback = EvalCallback(make_vec_env(make_env, n_envs=1, seed=cfg.seed), best_model_save_path=save_path,
                                 log_path=save_path, eval_freq=cfg.eval_freq, deterministic=True, render=False,
                                 callback_on_new_best=WandbSaveBestModelCallback(save_path, verbose=1))
    model.learn(cfg.total_timesteps, log_interval=1, tb_log_name=f"{cfg.algo}_{run.name}",
                progress_bar=cfg.progress_bar,
                callback=CallbackList([WandbCallback(gradient_save_freq=100, verbose=0, log="all"), eval_callback]))
    if cfg.save_model:
        model.save(os.path.join(save_path, "final_model.zip"))
    run.finish()
    return model
