import bppy as bp
from bppy.gym import *
import numpy as np
import random
from utilities import *
from minigrid_events import *
from component_bthreads import *
from component_bthreads.map_bthreads import *
from component_bthreads.agent_bthreads import *
from minigrid_implementation.state_bthreads.empty_env_state import *
import gymnasium as gym

def get_empty_environment(map_size=3):
    rows, cols = map_size, map_size
    initial_orientation = Orientation.UP
    walls_bthreads = get_walls_bthreads(rows, cols)
    agent_bthreads = [move_forward_only(initial_orientation), rotate_90_deg_only(initial_orientation)]
    
    empty_state = EmptyEnvState((map_size-2, map_size-2), (1,1), initial_orientation, rows, cols)

    
    bp.BProgram(bthreads=[start(1,1), goal(map_size-2 ,map_size-2), limit_num_steps()] + 
                walls_bthreads + 
                agent_bthreads +
                agent_state(empty_state),
                event_selection_strategy=bp.SimpleEventSelectionStrategy(),
                listener=bp.PrintBProgramRunnerListener())


class EmptyObservationSpace(gym.spaces.Space):
    

# class EmptyObservationSpace(BPObservationSpace):
#     def __init__(self, dim):
#         super().__init__([dim], np.int64, None)
#     def bp_state_to_gym_space(self, bthreads_states):
#         agent_bthread_statement = [x for x in bthreads_states if "current_location" in x.get("locals", {})][0]
#         current_location = agent_bthread_statement["locals"]["current_location"]
#         return np.asarray([current_location[0]*COLS + current_location[1]], dtype=self.dtype)


# # initialize environment with the defined b-program generator, observation space, and reward function
# env = BPEnv(bprogram_generator=init_bprogram,
#             action_list=agent_actions,  # all program events are considered as possible actions for the agent
#             observation_space=FrozenLakeObservationSpace(ROWS*COLS),
#             reward_function=lambda rewards: sum(filter(None, rewards)))

# # reset environment and print initial state
# state, _ = env.reset()
# print(state)
# terminated = False
# while not terminated:  # loop until the environment (b-program) terminates
#     action_id = env.action_space.sample()  # sample an action
#     state, reward, terminated, _, info = env.step(action_id)  # take a step with the sampled action
#     print(agent_actions[action_id].name, state, reward, terminated, info)
# print("finished sampling")

# # importing stable_baselines3 and initializing a PPO model
# from stable_baselines3 import PPO
# model = PPO("MlpPolicy", env, verbose=1)
# model.learn(total_timesteps=100000, progress_bar=True)

# # running the environment again with the trained model
# state, _ = env.reset()
# print(state)
# terminated = False
# while not terminated:
#     action_id, _states = model.predict(state)
#     state, reward, terminated, _, info = env.step(action_id)
#     print(agent_actions[action_id].name, state, reward, terminated, info)

