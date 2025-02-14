import bppy as bp
from bppy.gym import *
import numpy as np
import random
# from utilities import *
from minigrid_implementation.component_bthreads import *
from minigrid_implementation.component_bthreads.map_bthreads import *
from minigrid_implementation.component_bthreads.agent_bthreads import *
# from minigrid_implementation.state_bthreads.empty_env_state import EmptyEnv
import gymnasium as gym

from minigrid_implementation.minigrid_events import agent_actions_event_set
from minigrid_implementation.utilities import *
from minigrid_implementation.minigrid_constants import *
from minigrid.core.grid import Grid
from minigrid.core.world_object import Goal

from gymnasium.spaces import Box, Discrete

from minigrid_implementation.bp_wrapper_new import BPwrapper

class EmptyEnvBP(gym.Env):
    def __init__(self, rows=5, cols=5, goal_location: tuple = None, agent_location:tuple = None, initial_direction: Orientation = Orientation.RIGHT, max_steps=100):
        super().__init__()
        self.goal_location = goal_location if goal_location else (rows-2, cols-2)
        
        self.agent_location = agent_location if agent_location else (1, 1)
        self.agent_direction = initial_direction

        self.step_count = 0
        self.max_steps = max_steps

        self.agent_initial_location = self.agent_location
        self.agent_initial_direction = self.agent_direction
        
        self.rows = rows
        self.cols = cols

        self.observation_space = Box(0, 255, (cols,rows,3), dtype=np.uint8)
        self.action_space = Discrete(3) # left, right, forward

        self.grid : Grid = self.initialize_grid()

        self.bprogram = None

    def reset(self):
        self.agent_location = self.agent_initial_location
        self.agent_direction = self.agent_initial_direction
        self.step_count = 0

        self.grid : Grid = self.initialize_grid()

        bprogram_instance = get_empty_env_bprogram(self)
        self.bprogram = BPwrapper()
        self.bprogram.reset(bprogram_instance)
        self.bprogram.advance_randomly() # Initial move event (to the starting location)

        return self._get_observation(), {}

    def step(self, action: int):
        if action not in ACTIONS.values():
            raise ValueError(f"Invalid action {action}")
        bp_action = convert_action_to_bp_action(action, self.agent_location, self.agent_direction)
        if type(bp_action) is list:
            self.bprogram.choose_valid_event_from_list(bp_action)
        else:
            x = self.bprogram.choose_event(bp_action) # choose one event, no need for super step because there are no requests that matter in the environment defining bthreads
            print("event chosen", x)
        self.step_count += 1

        # rewards = self.bprogram.get_bthreads_rewards()
        # reward = sum(rewards)
        reward = 0
        # terminated, truncated = self.bprogram.is_terminated(), self.bprogram.is_truncated()
        terminated, truncated = self.bprogram.is_terminated(), self._is_truncated()
        info = {}

        if terminated:
            reward = self._calculate_final_reward()

        return self._get_observation(), reward, terminated, truncated, info
    
    def _calculate_final_reward(self):
        steps = self.step_count
        return 1 - 0.9 * (steps / MAX_STEPS)

    def _is_truncated(self):
        return self.step_count >= self.max_steps

    def initialize_grid(self):
        grid = Grid(self.cols, self.rows)
        grid.wall_rect(0,0,self.cols, self.rows)
        grid.set(*self.goal_location, Goal())
        return grid
    
    def update_agent_location(self, x, y):
        self.agent_location = np.array((x, y))
    
    def update_agent_direction(self, new_direction:Orientation):
        self.agent_direction = new_direction

    def _get_observation(self):
        state = self.grid.encode()
        x,y = self.agent_location
        curr_agent_state = (AGENT_STATE[0], AGENT_STATE[1], DIR_TO_INT[self.agent_direction])
        state[x,y] = curr_agent_state
        return state
    
    def render(self):
        if self.bprogram is None:
            raise Exception("Cannot render before environment reset")
        return self.grid.render(TILE_PIXELS, self.agent_location, DIR_TO_INT[self.agent_direction])

def get_empty_env_bprogram(empty_env: EmptyEnvBP):
    initial_orientation = empty_env.agent_initial_direction
    walls_bthreads = get_walls_bthreads(empty_env.rows, empty_env.cols)
    agent_bthreads = [move_forward_only(initial_orientation), rotate_90_deg_only(initial_orientation), ]
    
    # empty_state = EmptyEnv((map_size-2, map_size-2), (1,1), initial_orientation, rows, cols)

    
    bprogram = bp.BProgram(
                bthreads=[start(1,1), goal(*(empty_env.goal_location)), limit_num_steps()] + 
                walls_bthreads + 
                agent_bthreads +
                [agent_location_updater(empty_env), agent_orientation_updater(empty_env)]+
                [empty_env_requester(empty_env.rows, empty_env.cols)],
                event_selection_strategy=bp.SimpleEventSelectionStrategy(),
                # listener=bp.PrintBProgramRunnerListener()
                )
    
    return bprogram

@bp.thread
def agent_location_updater(env: EmptyEnvBP):
    while True:
        e = yield bp.sync(waitFor=move_event)

        env.update_agent_location(e.data["i"], e.data["j"])

@bp.thread
def agent_orientation_updater(env: EmptyEnvBP):
    while True:
        e = yield bp.sync(waitFor=rotate_event)
        env.update_agent_direction(e.data["orientation"])

@bp.thread
def empty_env_requester(rows, cols):
    all_move_events = [Move(i,j) for i in range(rows) for j in range(cols)]
    all_rotate_events = [Rotate(orientation) for i in range(rows) for j in range(cols) for orientation in orientations_ordered]
    all_events = all_move_events + all_rotate_events
    while True:
        e = yield bp.sync(request=all_events)


    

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

