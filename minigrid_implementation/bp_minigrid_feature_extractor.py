# from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, CombinedExtractor
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from stable_baselines3.common.type_aliases import TensorDict
# import gymnasium as gym

# from minigrid_implementation.utilities import BTHREADS_STATE_NAME, ENV_STATE_NAME
# # BTHREADS_STATE_NAME = "bthreads_state"
# # ENV_STATE_NAME = "env_state"

# class ResidualBlock(nn.Module):
#     def __init__(self, channels):
#         super().__init__()
#         self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
#         self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
#         self.relu = nn.ReLU()

#     def forward(self, x):
#         residual = x
#         x = self.relu(self.conv1(x))
#         x = self.conv2(x)
#         return self.relu(x + residual)

# class ImpalaBlock(nn.Module):
#     def __init__(self, in_channels, out_channels):
#         super().__init__()
#         self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
#         self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
#         self.res1 = ResidualBlock(out_channels)
#         self.res2 = ResidualBlock(out_channels)

#     def forward(self, x):
#         x = self.pool(x)
#         x = self.conv(x)
#         x = self.res1(x)
#         x = self.res2(x)
#         return x


# class BPMinigridFeatureExtractor(BaseFeaturesExtractor):
#     def __init__(self, observation_space: gym.spaces.Space, features_dim: int = 512, bp_hidden_layer: int = 256, bp_features_dim=128, add_batch_norm: bool=False) -> None:
#         # TODO we do not know features-dim here before going over all the items, so put something there. This is dirty!
#         super().__init__(observation_space, features_dim)
#         # I assume CxHxW images (channels first)
#         self.observation_space = observation_space
#         n_input_channels = observation_space.shape[0]

#         c, h, w = observation_space.shape

#         self.block1 = nn.Sequential(
#             nn.Conv2d(c, 16, kernel_size=3, padding="same"),
#             nn.ReLU(),
#             ResidualBlock(16),
#             ResidualBlock(16)
#         )

#         self.block2 = nn.Sequential(
#             nn.Conv2d(16, 32, kernel_size=3, padding="same"),
#             nn.ReLU(),
#             ResidualBlock(32),
#             ResidualBlock(32)
#         )

#         self.final_fc = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(32 * h * w, features_dim),
#             nn.ReLU()
#         )


#         # Update the features dim manually
#         self._features_dim = features_dim
        

#     def forward(self, observation: TensorDict) -> torch.Tensor:
        
#         observation_normalized = observation / 255.0
#         x = self.block1(observation_normalized)
#         x = self.block2(x)
#         x = self.final_fc(x)
#         return x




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
        self.is_frame_stack = False
        if self.is_dict:
            n_input_channels = observation_space[ENV_STATE_NAME].shape[0]
        else:
            n_input_channels = observation_space.shape[0]
            if len(observation_space.shape) > 3:
                n_input_channels = observation_space.shape[1]
                self.is_frame_stack = True
            
        conv_layer = nn.Conv2d
        max_pool_layer = nn.MaxPool2d
        if self.is_frame_stack:
            conv_layer = nn.Conv3d
            max_pool_layer = nn.MaxPool3d
        self.cnn = nn.Sequential(
            conv_layer(n_input_channels, 64, kernel_size=3, padding="same"),
            nn.ReLU(),

            conv_layer(64, 128, kernel_size=3, padding="same"),
            nn.ReLU(),
            
            conv_layer(128, 256, kernel_size=3, padding="same"),
            nn.ReLU(),

            conv_layer(256, 512, kernel_size=3, padding="same"),
            nn.ReLU(),

            max_pool_layer(kernel_size=2),
            nn.Flatten()
        )

        # Compute shape by doing one forward pass
        with torch.no_grad():
            if self.is_dict:
                n_flatten = self.cnn(torch.as_tensor(observation_space[ENV_STATE_NAME].sample()[None]).float()).shape[1]
            else:
                if self.is_frame_stack:
                    sampled_tensor = torch.as_tensor(observation_space.sample()[None]).float()
                    sampled_tensor = sampled_tensor.permute(0, 2, 1, 3, 4) # this is stupid... just take shape[2]
                    n_flatten = self.cnn(sampled_tensor).shape[1]
                else:
                    n_flatten = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[1]

                # if self.is_frame_stack:
                # n_flatten = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[3]


        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())
        if self.is_dict:
            num_features = features_dim + bp_features_dim
            bp_features_shape_flatten = torch.tensor(observation_space[BTHREADS_STATE_NAME].sample()).flatten().shape[0]
            self.bp_linear = nn.Sequential(nn.Flatten(), nn.Linear(bp_features_shape_flatten, bp_hidden_layer),nn.ReLU() , nn.Linear(bp_hidden_layer, bp_features_dim), nn.ReLU())
            self._features_dim = num_features
        else:
            self._features_dim = features_dim
        

    def forward(self, observations: TensorDict) -> torch.Tensor:
        if self.is_dict:
            env_observation = observations["env_state"]
            # env_observation = env_observation / 255.0  # Normalize the image to [0, 1]
            bp_obs = observations["bthreads_state"]

            env_features = self.linear(self.cnn(env_observation))

            bp_features = self.bp_linear(bp_obs.clone().detach())
            
            combined_features = torch.cat((env_features, bp_features), dim=1)
            return combined_features
        else:
            # observations = observations / 255.0
            if self.is_frame_stack:
                observations = observations.permute(0, 2, 1, 3, 4)
            return self.linear(self.cnn(observations))
        
# I leave bp_features dim just because training function gives it and I dont have the power to chnage it
class BPObsOnlyFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 512, bp_hidden_layer: int = 256, bp_features_dim: int = -1) -> None:
        super().__init__(observation_space, features_dim)
        # I assume CxHxW images (channels first)
        bp_features_shape_flatten = torch.tensor(observation_space.sample()).flatten().shape[0]
        self.linear = nn.Sequential(
            nn.Flatten(), 
            nn.Linear(bp_features_shape_flatten, bp_hidden_layer),
            nn.ReLU(),
            nn.Linear(bp_hidden_layer, bp_hidden_layer),
            nn.ReLU(),
            nn.Linear(bp_hidden_layer, features_dim),
            nn.ReLU())
        

    def forward(self, observations: TensorDict) -> torch.Tensor:
        return self.linear(observations)
        

