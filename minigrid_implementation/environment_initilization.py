import minigrid
from minigrid.wrappers import ImgObsWrapper, FullyObsWrapper
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym

def create_minigrid_env(env_name, max_episode_steps=500, render_mode=None, partially_observable=False, monitored=True):
    env = gym.make(env_name, max_episode_steps=max_episode_steps, render_mode=render_mode)
    if not partially_observable:
        env = FullyObsWrapper(env) 
    env = ImgObsWrapper(env)
    env = Monitor(env)
    return env

def create_minigrid_bp_env(env_name, max_episode_steps=500, render_mode=None):
    env = gym.make(env_name, max_episode_steps=max_episode_steps, render_mode=render_mode)
    env = 1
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

class EnvironmentsNames:
    doorkey_6x6 = "MiniGrid-DoorKey-6x6-v0"