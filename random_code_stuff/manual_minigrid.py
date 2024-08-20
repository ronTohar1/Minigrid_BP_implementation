import minigrid
from minigrid.manual_control import ManualControl
import gymnasium as gym

env = gym.make("MiniGrid-DoorKey-6x6", max_episode_steps=200, render_mode="human")

env = ManualControl(env)
while True:
    env.reset()
    x = input("bla")