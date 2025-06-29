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
from minigrid_implementation.bp_minigrid_feature_extractor import BPMinigridFeatureExtractor

from sb3_contrib import RecurrentPPO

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
                    return create_minigrid_custome_bp_env(env_name=args.env_id, max_episode_steps=args.max_steps_per_episode, add_strategies=args.use_bp, add_general_BT=args.add_general_BT, use_bthreads_state=args.use_bthreads_state, frame_stack=args.frame_stack)
                return create_minigrid_env(env_name=args.env_id, max_episode_steps=args.max_steps_per_episode, frame_stack=args.frame_stack, render_mode="rgb_array")
        return make_env_func
        
    
    env = make_vec_env(make_env(args), n_envs=args.num_envs, seed=args.seed)

    features_extractor_kwargs = dict(features_dim=args.feature_extractor_final_dim)
    if args.custom_bp_env and args.use_bthreads_state:
        features_extractor_kwargs["bp_hidden_layer"] = args.bp_hidden_layer
        features_extractor_kwargs["bp_features_dim"] = args.bp_features_dim


    config = asdict(args)
    config["feature_extractor_cnn_architecture"] = str(BPMinigridFeatureExtractor(make_env(args)().observation_space,**features_extractor_kwargs))

    run = wandb.init(
        # mode="disabled",
        project=args.exp_name,
        config=config,
        sync_tensorboard=True,  # auto-upload sb3's tensorboard metrics
        monitor_gym=False,  # auto-upload the videos of agents playing the game
    )



    policy_kwargs = dict(
        features_extractor_class=BPMinigridFeatureExtractor,
        features_extractor_kwargs=features_extractor_kwargs,
        net_arch=net_arch,
    )

    # env = VecVideoRecorder(
    #     env,
    #     f"videos/{run.id}",
    #     record_video_trigger=lambda x: x % 2000 == 0,
    #     video_length=200,
    # )

    env.reset()
    run.log({"first_image": wandb.Image(env.envs[0].render())})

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
    agent.learn(args.total_timesteps, 
                log_interval=1, 
                tb_log_name=f"dqn_{run.name}", 
                progress_bar=True,
                callback=WandbCallback(
                        gradient_save_freq=100,
                        # model_save_path=f"models/{run.id}",
                        verbose=0,
                        log="all"
                    ),
                )
    
    run.finish()


if __name__ == '__main__':
    train(RecurrentPPO, PPOConfiguration(custom_bp_env=True, use_bthreads_state=True, rppo=True))