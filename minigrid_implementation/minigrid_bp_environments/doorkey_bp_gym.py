import bppy as bp
from bppy.gym import *
import numpy as np
import random
from utilities import *
from minigrid_events import *
from component_bthreads import *
from component_bthreads.key_bthreads import *
from component_bthreads.door_bthreads import *
from component_bthreads.map_bthreads import *
from component_bthreads.agent_bthreads import *


def get_key_bthreads(key_location, initial_orientation):
    key_bthread=[
                 key(*key_location), 
                 key_drop_pickup_alternate(), 
                 key_picked_up(*key_location), 
                 key_pickup_only(*key_location), 
                 key_pickup_if_infront(*key_location, initial_orientation)
                ]
    
def get_door_bthreads(door_location, initial_orientation):
    door_bthread=[
                   door(*door_location), 
                  door_at(*door_location), 
                  door_alternate_open_close(*door_location), 
                  door_open_if_infront(*door_location, initial_orientation),
                  door_open_with_key(*door_location)
                ]
    
def get_walls_bthreads(rows, cols, interior_locations):
    walls =  [wall(i, j) for (i, j) in interior_locations] 
    walls += [wall(-1, j) for j in range(cols)] 
    walls += [wall(rows, j) for j in range(cols)] 
    walls += [wall(i, -1) for i in range(rows)] 
    walls += [wall(i, cols) for i in range(rows)]
    return walls

def get_door_location(rows, cols):
    door_row = random.choice([range(1, rows-1)])
    door_col = random.choice([range(1, cols-1)])
    return (door_row, door_col)

# all cells in the column of the door, except the door ofcourse
def get_interior_walls(rows, door_location):
    return [(i, door_location[1]) for i in range(rows) if i != door_location[0]]


def get_doorkey_environment(map_size=3):
    rows, cols = map_size, map_size
    initial_orientation = Orientation.UP
    door_location = get_door_location(rows, cols)
    interior_walls = get_interior_walls(rows, door_location)
    key_location = random.choice([(0,0), (1,0), (2,0)])
    agent_location = random.choice([(i,0) for i in range(cols) if (i,0)!=key_location])
    goal_location = (map_size-1, map_size-1)
    
    door_bthread = get_door_bthreads(door_location, initial_orientation)
    key_bthread = get_key_bthreads(key_location, initial_orientation)
    walls = get_walls_bthreads(rows, cols, interior_walls)

    bp.BProgram(bthreads=
                        [start(0,0), ] +
                                    door_bthread +
                                    key_bthread + 
                                    map_bthread +
                                    # additional_bthreads +
                                    [goal(i,j) for (i, j) in goals_location] +
                                    
                        #    event_selection_strategy=bp.SimpleEventSelectionStrategy(),
                        event_selection_strategy=bp.PriorityBasedEventSelectionStrategy(),
                        listener=bp.PrintBProgramRunnerListener())


# defining the observation space for the environment based on the current_location variable of the agent b-thread
class DoorKeyObservationSpace(BPObservationSpace):
    def __init__(self, dim):
        super().__init__([dim], np.int64, None)
    def bp_state_to_gym_space(self, bthreads_states):
        agent_bthread_statement = [x for x in bthreads_states if "current_location" in x.get("locals", {})][0]
        current_location = agent_bthread_statement["locals"]["current_location"]
        return np.asarray([current_location[0]*COLS + current_location[1]], dtype=self.dtype)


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

