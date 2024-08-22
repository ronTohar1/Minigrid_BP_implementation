from dataclasses import dataclass
import tyro
# from minigrid_implementation.environment_initilization import create_minigrid_env, EnvironmentsNames
from stable_baselines3 import DQN
# from feature_extractors.minigrid_features_extractor import MinigridFeaturesExtractor
import minigrid
from minigrid.wrappers import ImgObsWrapper, FullyObsWrapper
import gymnasium as gym


from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch
import torch.nn as nn
import gymnasium as gym

class MinigridFeaturesExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.Space, features_dim: int = 512, normalized_image: bool = False) -> None:
        super().__init__(observation_space, features_dim)
        n_input_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 16, (2, 2)),
            nn.ReLU(),
            nn.Conv2d(16, 32, (2, 2)),
            nn.ReLU(),
            nn.Conv2d(32, 64, (2, 2)),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            n_flatten = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))
    

class MinigridFeaturesExtractorCustome(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.Space, conv_layers_sizes ,features_dim: int = 512, normalized_image: bool = False) -> None:
        super().__init__(observation_space, features_dim)
        n_input_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 16, (2, 2)),
            nn.ReLU(),
            nn.Conv2d(16, 32, (2, 2)),
            nn.ReLU(),
            nn.Conv2d(32, 64, (2, 2)),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            n_flatten = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))

def create_minigrid_env(env_name, max_episode_steps=500, render_mode=None, partially_observable=False):
    env = gym.make(env_name, max_episode_steps=max_episode_steps, render_mode=render_mode)
    if not partially_observable:
        env = FullyObsWrapper(env) 
    env = ImgObsWrapper(env)
    return env

@dataclass
class SomeConfig:
    a:int = 5
    b:int = 3

def kaka():
    args = tyro.cli(SomeConfig)
    print(args)
    print(args.a)
    # env = create_minigrid_env(env_name="MiniGrid-DoorKey-6x6-v0")
    # policy = "CnnPolicy"
    # policy_kwargs = dict(
    #     features_extractor_class=MinigridFeaturesExtractor,
    #     features_extractor_kwargs=dict(features_dim=256),
    #     net_arch=[64,64],
    # )
    # print(DQN(policy, env, policy_kwargs=policy_kwargs).device)


if __name__ == "__main__":
    kaka()
