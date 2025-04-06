import minigrid
from minigrid.manual_control import ManualControl
import gymnasium as gym

from minigrid_implementation.utilities import ACTIONS_INDICES

env = gym.make("MiniGrid-DoorKey-6x6-v0", max_episode_steps=200, render_mode="human")
env = minigrid.wrappers.FullyObsWrapper(env)
env = minigrid.wrappers.ImgObsWrapper(env)

# env = ManualControl(env)
obs, _ = env.reset()
while True:
    print("actions", ACTIONS_INDICES)
    action = int(input("action: "))
    # obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    obs, reward, terminated, truncated, info = env.step(action)
    