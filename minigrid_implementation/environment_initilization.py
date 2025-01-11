import minigrid
from minigrid.wrappers import ImgObsWrapper, FullyObsWrapper
import numpy as np
# from stable_baselines3.common.monitor import Monitor
import gymnasium as gym

def create_minigrid_env(env_name, max_episode_steps=500, render_mode=None, partially_observable=False, monitored=True):
    env = gym.make(env_name, max_episode_steps=max_episode_steps, render_mode=render_mode)
    if not partially_observable:
        env = FullyObsWrapper(env) 
    env = ImgObsWrapper(env) # Dont use languag/mission description (only the image of the board)
    # env = Monitor(env)
    env = ChangeAxisWrapper(env)
    return env


def create_minigrid_bp_env(env_name, max_episode_steps=500, render_mode=None):
    env = gym.make(env_name, max_episode_steps=max_episode_steps, render_mode=render_mode)
    # env = 1
    env = minigrid.wrappers.ImgObsWrapper(env)
    return env

# environments_names =
#     ["DoorKey-6x6-v0",
#                  "DoorKey-8x8-v0",
#                  "BlockedUnlockPickup-v0",
#                  "KeyCorridorS3R2-v0",
#                  "KeyCorridorS3R3-v0",
#                  "Unlock-v0",
#                  "UnlockPickup-v0",
#                  ]

# This is if we want the channels to be the first in the shape of the observation
# The feature extractor assumes CxHxW, and the observation is actually WxHxC after applying ImgObsWrapper
class ChangeAxisWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, **kwargs):
        super().__init__(env,**kwargs)
        old_shape = self.observation_space.shape
        new_shape = (old_shape[2],old_shape[1],old_shape[0])
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=new_shape, dtype=np.uint8)
        self.action_space = env.action_space

    def observation(self, observation):
        return np.swapaxes(observation, 0 , 2)
    