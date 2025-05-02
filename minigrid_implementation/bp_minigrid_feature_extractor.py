from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, CombinedExtractor
import torch
import torch.nn as nn
from stable_baselines3.common.type_aliases import TensorDict
import gymnasium as gym

from minigrid_implementation.utilities import BTHREADS_STATE_NAME, ENV_STATE_NAME
# BTHREADS_STATE_NAME = "bthreads_state"
# ENV_STATE_NAME = "env_state"


class BPMinigridFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Space, features_dim: int = 512, bp_hidden_layer: int = 256, bp_features_dim=128, add_batch_norm: bool=False) -> None:
        super().__init__(observation_space, features_dim)
        # I assume CxHxW images (channels first)
        self.observation_space = observation_space
        self.is_dict = isinstance(observation_space, gym.spaces.Dict)
        if self.is_dict:
            n_input_channels = observation_space[ENV_STATE_NAME].shape[0]
        else:
            n_input_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 64, kernel_size=3, padding="same"),
            nn.ReLU(),
            # nn.BatchNorm2d(64),
            
            nn.Conv2d(64, 128, kernel_size=3, padding="same"),
            nn.ReLU(),
            # nn.BatchNorm2d(128),

            nn.Conv2d(128, 256, kernel_size=3, padding="same"),
            nn.ReLU(),
            # nn.BatchNorm2d(256),

            nn.MaxPool2d(kernel_size=2),
            nn.Flatten()
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            if self.is_dict:
                n_flatten = self.cnn(torch.as_tensor(observation_space[ENV_STATE_NAME].sample()[None]).float()).shape[1]
            else:
                n_flatten = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[1]

        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())
        if self.is_dict:
            num_features = features_dim + bp_features_dim
            bp_features_shape_flatten = torch.tensor(observation_space[BTHREADS_STATE_NAME].sample()).flatten().shape[0]
            self.bp_linear = nn.Sequential(nn.Flatten(), nn.Linear(bp_features_shape_flatten, bp_hidden_layer), nn.Linear(bp_hidden_layer, bp_features_dim), nn.ReLU())
            self._features_dim = num_features
        else:
            self._features_dim = features_dim
        

    def forward(self, observations: TensorDict) -> torch.Tensor:
        if self.is_dict:
            env_observation = observations["env_state"]
            env_observation = env_observation / 255.0  # Normalize the image to [0, 1]
            bp_obs = observations["bthreads_state"]

            env_features = self.linear(self.cnn(env_observation))

            bp_features = self.bp_linear(torch.tensor(bp_obs))
            
            combined_features = torch.cat((env_features, bp_features), dim=1)
            return combined_features
        else:
            observations = observations / 255.0
            return self.linear(self.cnn(observations))