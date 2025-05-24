import gymnasium as gym
from stable_baselines3 import PPO
from minigrid_implementation.environment_initilization import create_minigrid_env, create_minigrid_custome_bp_env

# Load the environment
# env = gym.make("MiniGrid-Empty-5x5-v0", render_mode="human")

# Load the trained PPO model
model = PPO.load("working_models\\model.zip")  # path to your trained model
# model = PPO.load("C:\\Users\\ronto\\Teza\\Minigrid_BP_implementation\\working_models\\model.zip")  # path to your trained model


# obs, _ = env.reset()

# done = False
# while not done:
#     action, _ = model.predict(obs, deterministic=True)
#     obs, reward, done, truncated, info = env.step(action)
#     env.render()

# env.close()
