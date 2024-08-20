from feature_extractors.minigrid_features_extractor import MinigridFeaturesExtractor
from minigrid_implementation.environment_initilization import create_minigrid_env
from stable_baselines3 import DQN

from stable_baselines3.common.env_util import make_vec_env
import argparse

import tyro


def train():

    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir",'-l', type=str, default="./tensorboard/", help="Directory to store the logs in")
    parser.add_argument("--num_episodes",'-n', type=int, default=3_000_000, help="Number of episodes to train for")
    parser.add_argument("--learning_rate",'-lr', type=float, default=0.0001, help="Learning rate of the agent")
    parser.add_argument("--network_architecture",'-na', type=str, default="[128,128]", help="Network architecture of the agent")
    parser.add_argument("--features_dim",'-fd', type=int, default=512, help="Dimension of the features extracted from the image")
    parser.add_argument("--seed",'-s', type=int, default=0, help="Seed for the agent")
    args = parser.parse_args()


    tensorlog = args.logdir
    num_episodes = args.num_episodes
    lr = args.learning_rate
    net_arch = eval(args.network_architecture)
    features_dim = args.features_dim
    seed = args.seed
    policy = "CnnPolicy" 

    env_name = "MiniGrid-DoorKey-6x6"
                 
    verbose=0
    num_cpus = 6
    env = make_vec_env(create, n_envs=num_cpus, seed=50)
    
    def create():
        return create_minigrid_env(env_name=env_name)
    
    # env = make_vec_env(create, n_envs=num_cpus, seed=50)
    env = create_minigrid_env(env_name)

    policy_kwargs = dict(
        features_extractor_class=MinigridFeaturesExtractor,
        features_extractor_kwargs=dict(features_dim=features_dim),
        net_arch=net_arch,
    )

    agent = DQN(policy, 
                env, 
                verbose=verbose, 
                tensorboard_log=tensorlog, 
                policy_kwargs=policy_kwargs, 
                seed=seed, 
                learning_rate=lr) 
    
    model_name = agent.get_parameters()
    print(model_name.keys())
    
    # agent.learn(num_episodes, log_interval=1, tb_log_name=model_name)

if __name__ == '__main__':
    train()