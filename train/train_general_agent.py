from typing import Union
from feature_extractors.minigrid_features_extractor import MinigridFeaturesExtractor
from minigrid_implementation.environment_initilization import create_minigrid_bp_env, create_minigrid_env, create_minigrid_custome_bp_env
from stable_baselines3 import A2C, DQN, PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
import tyro
from train.configurations.dqn_configuration import DQNConfiguration
# from wandb.integration.sb3 import WandbCallback
import wandb
from stable_baselines3.common.vec_env import DummyVecEnv, VecVideoRecorder
from dataclasses import asdict
import time
from wandb.integration.sb3 import WandbCallback
from train.configurations import *
from minigrid_implementation.bp_minigrid_feature_extractor import BPMinigridFeatureExtractor, BPObsOnlyFeatureExtractor

from sb3_contrib import RecurrentPPO
import json
from stable_baselines3.common.callbacks import EvalCallback, CallbackList, BaseCallback
import os

def get_shape_str(obj):
    if isinstance(obj, dict):
        return {k: get_shape_str(v) for k, v in obj.items()}
    elif hasattr(obj, 'shape'):
        return str(obj.shape)
    else:
        return str(type(obj))  # fallback for non-shape objects
    
def shape_to_str(obj):
    if isinstance(obj, dict):
        return {k: shape_to_str(v) for k, v in obj.items()}
    elif hasattr(obj, 'shape'):
        return str(obj.shape)
    else:
        return str(obj)

class WandbSaveBestModelCallback(BaseCallback):
    def __init__(self, save_path: str, verbose: int = 0):
        super().__init__(verbose)
        self.save_path = save_path

    def _on_step(self) -> bool:
        path = os.path.join(self.save_path, "best_model.zip")
        if self.verbose > 0:
            print(f"Uploading new best model to WandB: {path}")
        wandb.save(path, base_path=self.save_path)
        return True

def train(agent, args: BaseConfiguration):

    print("training function initiated")
    # wandb.require("core")
    net_arch = eval(args.network_architecture)
    agent_args = {key: value for key, value in vars(args).items() if key not in vars(BaseConfiguration).keys() and key != "rppo"}
    def make_env(args: BaseConfiguration):
        
        def make_env_func():
            if args.use_bp and not args.custom_bp_env:
                print("using bp")
                return create_minigrid_bp_env(env_name=args.env_id, max_episode_steps=args.max_steps_per_episode, frame_stack=args.frame_stack, add_general_BT=args.add_general_BT, render_mode="rgb_array")
            else:
                if args.custom_bp_env:
                    print("using custom")
                    return create_minigrid_custome_bp_env(env_name=args.env_id, max_episode_steps=args.max_steps_per_episode, add_strategies=args.use_bp, add_general_BT=args.add_general_BT, use_bthreads_state=args.use_bthreads_state, frame_stack=args.frame_stack, bp_obs_only=args.use_only_bp_obs)
                return create_minigrid_env(env_name=args.env_id, max_episode_steps=args.max_steps_per_episode, frame_stack=args.frame_stack, render_mode="rgb_array")
        return make_env_func
        
    
    env = make_vec_env(make_env(args), n_envs=args.num_envs, seed=args.seed)

    features_extractor_kwargs = dict(features_dim=args.feature_extractor_final_dim)
    if args.custom_bp_env and args.use_bthreads_state:
        features_extractor_kwargs["bp_hidden_layer"] = args.bp_hidden_layer
        features_extractor_kwargs["bp_features_dim"] = args.bp_features_dim


    config = asdict(args)

    


    if args.use_only_bp_obs:
        policy_kwargs = dict(
            features_extractor_class=BPObsOnlyFeatureExtractor,
            features_extractor_kwargs=features_extractor_kwargs,
            net_arch=net_arch,
        )
        config["feature_extractor_cnn_architecture"] = str(BPObsOnlyFeatureExtractor(make_env(args)().observation_space,**features_extractor_kwargs))
        print("using only bp obs")
    else:
        policy_kwargs = dict(
            features_extractor_class=BPMinigridFeatureExtractor,
            features_extractor_kwargs=features_extractor_kwargs,
            net_arch=net_arch,
        )
        config["feature_extractor_cnn_architecture"] = str(BPMinigridFeatureExtractor(make_env(args)().observation_space,**features_extractor_kwargs))

    run = wandb.init(
        # mode="disabled",
        project=args.exp_name,
        config=config,
        sync_tensorboard=True,  # auto-upload sb3's tensorboard metrics
        monitor_gym=False,  # auto-upload the videos of agents playing the game
    )
    # env = VecVideoRecorder(
    #     env,
    #     f"videos/{run.id}",
    #     record_video_trigger=lambda x: x % 2000 == 0,
    #     video_length=200,
    # )

    # print(env.reset().shape)
    obs, info = env.envs[0].reset()
    run.log({"first_image": wandb.Image(env.envs[0].render())})
    shape_dict_str = shape_to_str(get_shape_str(obs))
    run.log({"Observation space": shape_dict_str})
    print(f"observation shape , {shape_dict_str}")

    policy = args.policy
    if args.use_bthreads_state:
        policy = "MultiInputPolicy"
    if "rppo" in vars(args).keys() and args.rppo:
        if args.use_bthreads_state:
            policy = "MultiInputLstmPolicy"
        else:
            policy = "MlpLstmPolicy"
    agent = agent(policy, 
                env,
                **agent_args,
                policy_kwargs=policy_kwargs,
                verbose=args.verbose,
                tensorboard_log=f"{args.logdir}", 
                )
    
    print("Starting training of agent")
    # model_name = agent.get_parameters()
    
    save_path = f"models/{run.id}"
    eval_env = make_vec_env(make_env(args), n_envs=1, seed=args.seed)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_path,
        log_path=save_path,
        eval_freq=10000,
        deterministic=True,
        render=False,
        callback_on_new_best=WandbSaveBestModelCallback(save_path, verbose=1)
    )

    agent.learn(args.total_timesteps, 
                log_interval=1, 
                tb_log_name=f"dqn_{run.name}", 
                progress_bar=True,
                callback=CallbackList([WandbCallback(
                        gradient_save_freq=100,
                        # model_save_path=f"models/{run.id}",
                        verbose=0,
                        log="all"
                    ), eval_callback]),
                )
    
    run.finish()


if __name__ == '__main__':
    train(PPO, PPOConfiguration(custom_bp_env=True, use_bthreads_state=True, use_only_bp_obs=True))