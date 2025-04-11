from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch
import torch.nn as nn
from stable_baselines3.common.type_aliases import TensorDict
import gymnasium as gym

from minigrid_implementation.utilities import BTHREADS_STATE_NAME, ENV_STATE_NAME
# from minigrid_implementation.utilities import BTHREADS_STATE_NAME, ENV_STATE_NAME

class BPMinigridFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 512, bp_features_dim=8, normalized_image: bool = False) -> None:
        super().__init__(observation_space, features_dim)
        # I assume CxHxW images (channels first)
        n_input_channels = observation_space[ENV_STATE_NAME].shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 64, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            
            nn.Conv2d(64, 128, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.BatchNorm2d(128),

            nn.Conv2d(128, 512, kernel_size=3, padding="same"),
            nn.ReLU(),
            nn.BatchNorm2d(512),

            nn.MaxPool2d(kernel_size=2),
            nn.Flatten()
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            n_flatten = self.cnn(torch.as_tensor(observation_space[ENV_STATE_NAME].sample()[None]).float()).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())
        num_bthreads = observation_space[BTHREADS_STATE_NAME].shape[0]
        self.bp_linear = nn.Sequential(nn.Linear(num_bthreads, bp_features_dim), nn.ReLU())
        # self.bp_linear = nn.Identity()
        self.extractor = nn.Sequential(
            nn.Linear(features_dim + bp_features_dim, features_dim),
            nn.ReLU()
        )

    def forward(self, observations: TensorDict) -> torch.Tensor:
        env_observation = observations["env_state"]
        bp_obs = observations["bthreads_state"]
        env_features = self.linear(self.cnn(env_observation))
        bp_features = self.bp_linear(bp_obs)
        combined_features = torch.cat((env_features, bp_features), dim=1)
        return self.extractor(combined_features)