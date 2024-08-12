import minigrid
from minigrid.wrappers import ImgObsWrapper
import gymnasium as gym

def create_minigrid_environment(env_name, max_episode_steps=500, render_mode=None):
    env = gym.make(env_name, max_episode_steps=max_episode_steps, render_mode=render_mode)
    env = minigrid.wrappers.ImgObsWrapper(env)
    return env