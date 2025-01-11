from feature_extractors.minigrid_features_extractor import MinigridFeaturesExtractor
from minigrid_implementation.environment_initilization import create_minigrid_env
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
import tyro
from train.configurations.dqn_configuration import DQNConfiguration
# from wandb.integration.sb3 import WandbCallback
import wandb
from stable_baselines3.common.vec_env import DummyVecEnv, VecVideoRecorder
from dataclasses import asdict
import time
from wandb.integration.sb3 import WandbCallback

def train():

    print("training function initiated")
    # wandb.require("core")
    args = tyro.cli(DQNConfiguration)
    net_arch = eval(args.network_architecture)
    
    def make_env():
        # return create_minigrid_env(env_name=args.env_id, render_mode="rgb_array")
        return create_minigrid_env(env_name=args.env_id, max_episode_steps=200)
    
    env = make_vec_env(make_env, n_envs=args.num_envs, seed=args.seed)


    config = asdict(args)

    run = wandb.init(
        project=args.exp_name,
        config=config,
        sync_tensorboard=True,  # auto-upload sb3's tensorboard metrics
        monitor_gym=True,  # auto-upload the videos of agents playing the game
    )

    policy_kwargs = dict(
        features_extractor_class=MinigridFeaturesExtractor,
        features_extractor_kwargs=dict(features_dim=args.feature_extractor_final_dim),
        net_arch=net_arch,
    )

    # env = VecVideoRecorder(
    #     env,
    #     f"videos/{run.id}",
    #     record_video_trigger=lambda x: x % 2000 == 0,
    #     video_length=200,
    # )

    agent = DQN(args.policy, 
                env, 
                verbose=args.verbose, 
                tensorboard_log=f"{args.logdir}", 
                policy_kwargs=policy_kwargs, 
                seed=args.seed, 
                learning_rate=args.learning_rate,
                tau=args.tau,
                batch_size=args.batch_size,
                learning_starts=args.learning_rate,
                gamma=args.gamma,
                train_freq=args.train_frequency,
                buffer_size=args.buffer_size,
                target_update_interval=args.target_network_frequency,
                exploration_initial_eps=args.start_e,
                exploration_final_eps=args.end_e,
                exploration_fraction=args.exploration_fraction,                

                )
    
    print("Starting training of agent")
    # model_name = agent.get_parameters()
    agent.learn(args.total_timesteps, 
                log_interval=1, 
                tb_log_name=f"dqn_{run.name}", 
                progress_bar=True,
                callback=WandbCallback(
                        gradient_save_freq=100,
                        model_save_path=f"models/{run.id}",
                        verbose=2,
                    ),
                )
    
    run.finish()
    

if __name__ == '__main__':
    train()