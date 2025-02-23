import bppy as bp
from bppy.gym import *
import numpy as np
import random
# from utilities import *
from minigrid_implementation.component_bthreads import *
from minigrid_implementation.component_bthreads.map_bthreads import *
from minigrid_implementation.component_bthreads.agent_bthreads import *
from minigrid_implementation.component_bthreads.key_bthreads import *
from minigrid_implementation.component_bthreads.door_bthreads import *
# from minigrid_implementation.state_bthreads.empty_env_state import EmptyEnv
import gymnasium as gym

from minigrid_implementation.minigrid_events import agent_actions_event_set
from minigrid_implementation.utilities import *
from minigrid_implementation.minigrid_constants import *
from minigrid.core.grid import Grid
from minigrid.core.world_object import Goal

from gymnasium.spaces import Box, Discrete

from minigrid_implementation.bp_wrapper_new import BPwrapper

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
    if rows != cols:
        raise Exception("Rows and columns should be the same for now")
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


class DoorKeyEnvBP(gym.Env):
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
        self.action_space = Discrete(7)

        self.grid : Grid = self.initialize_grid()
        self.grid.set(*self.goal_location, Goal())
        self.grid.set(*door_location, Door())
        self.grid.set(*key_location, Key())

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


def get_doorkey_bp_program(env: DoorKeyEnvBP):
    rows, cols = env.rows, env.cols
    key_location = random.choice([(0,0), (1,0), (2,0)])
    agent_location = random.choice([(i,0) for i in range(cols) if (i,0)!=key_location])
    goal_location = env.goal_location 
    
    door_bthread = get_door_bthreads(door_location, initial_orientation)
    key_bthread = get_key_bthreads(key_location, initial_orientation)
    walls = get_walls_bthreads(rows, cols, interior_walls)

    initial_orientation = env.agent_initial_direction
    door_location = get_door_location(rows, cols)
    walls_bthreads = get_walls_bthreads(empty_env.rows, empty_env.cols)
    interior_walls = get_interior_walls(rows, door_location)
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