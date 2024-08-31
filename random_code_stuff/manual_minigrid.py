import minigrid
from minigrid.manual_control import ManualControl
import gymnasium as gym

env = gym.make("MiniGrid-Empty-5x5-v0", max_episode_steps=200, render_mode="human")
env = minigrid.wrappers.FullyObsWrapper(env)
env = minigrid.wrappers.ImgObsWrapper(env)

# env = ManualControl(env)
while True:
    obs, _ = env.reset()
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

    print(obs.shape)
    print(obs)
    break    