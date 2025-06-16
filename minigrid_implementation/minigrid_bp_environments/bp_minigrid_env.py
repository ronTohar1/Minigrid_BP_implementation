import bppy as bp
from bppy.gym import *
import numpy as np
import random
# from utilities import *
from minigrid_implementation.bp_wrapper_minigrid import BPwrapperMinigrid
from minigrid_implementation.component_bthreads import *
from minigrid_implementation.component_bthreads.map_bthreads import *
from minigrid_implementation.component_bthreads.agent_bthreads import *
from minigrid_implementation.component_bthreads.key_bthreads import *
from minigrid_implementation.component_bthreads.door_bthreads import *
# from minigrid_implementation.state_bthreads.empty_env_state import EmptyEnv
import gymnasium as gym

from minigrid_implementation.custome_ess import MinigridCustomeESS
from minigrid_implementation.minigrid_events import agent_actions_event_set
from minigrid_implementation.utilities import *
from minigrid_implementation.minigrid_constants import *
from minigrid.core.grid import Grid
from minigrid.core.world_object import Goal, Door, Key

from gymnasium.spaces import Box, Discrete

from minigrid_implementation.bp_wrapper_new import BPwrapper
from time import time

from dataclasses import dataclass
@dataclass
class map_arguments:
    rows: int
    cols: int
    goal_location: tuple = None
    max_steps: int = 100
    key_location: tuple = None
    door_location: tuple = None
    agent_location: tuple = None
    agent_direction: Orientation = None
    

    def assert_in_map(self, location: tuple):
        x,y = location
        if x < 0 or x >= self.cols or y < 0 or y >= self.rows:
            raise ValueError(f"Location {location} is out of map bounds (rows: {self.rows}, cols: {self.cols})")
        
    
    def update_key_location(self, key_location: tuple):
        self.assert_in_map(key_location)
        self.key_location = key_location
    def update_door_location(self, door_location: tuple):
        self.assert_in_map(door_location)
        self.door_location = door_location
    def update_agent_location(self, agent_location: tuple):
        self.assert_in_map(agent_location)
        self.agent_location = agent_location
    def update_agent_direction(self, agent_direction: Orientation):
        self.agent_direction = agent_direction



class BPMinigridBaseEnv(gym.Env):
    def __init__(self, 
                 get_bthreads_func: callable,
                 rows=5, 
                 cols=5,
                 goal_location: tuple = None,
                 has_goal: bool = True,
                 has_door: bool = True,
                 has_key: bool = True,
                 max_steps=100, 
                 use_bthreads_state: bool = False):
        super().__init__()
        if has_goal and goal_location is None:
            self.goal_location = goal_location if goal_location else (rows-2, cols-2)
        else:
            self.goal_location = None

        self.has_goal = has_goal
        self.has_door = has_door
        self.has_key = has_key
        
        self.map_args = map_arguments(rows=rows, 
                                      cols=cols, 
                                      goal_location=goal_location, 
                                      max_steps=max_steps)

        self.use_bthreads_state = use_bthreads_state

        self.action_space = Discrete(7)

        self._called_reset = False
        self.step_count = 0

        
        self.reset(bthreads_func=get_bthreads_func)
        obs_space = Box(0, 255, (cols,rows,3), dtype=np.uint8)
        if use_bthreads_state:
            bp_state_shape = self.bprogram.get_current_states().shape
            self.observation_space = gym.spaces.Dict({ENV_STATE_NAME: obs_space, 
                                                      BTHREADS_STATE_NAME: Box(low=0, high=1, shape=bp_state_shape, dtype=np.int32)})
        else:
            self.observation_space = obs_space

        self.bprogram = None

    def reset(self, seed=None, options=None, **kwargs):
        if seed is None:
            seed = random.randint(0, 2**31 - 1)
        super().reset(seed=seed, options=options)

        self._called_reset = True
        self.agent_direction = None
        self.agent_location = None
        self.step_count = 0

        self.initialize_grid()

        bthreads_func = kwargs.get('bthreads_func')
        if bthreads_func is None:
            raise ValueError("bthreads_func must be provided in kwargs")

        bprogram_instance = bthreads_func(self)

        self.bprogram = BPwrapperMinigrid()
        self.bprogram.reset(bprogram_instance)

        # This should be for the starting move.
        self.bprogram.advance_randomly() 

        return self._get_observation(), {}

    def step(self, action: int):
        if not self._called_reset:
            raise Exception("Cannot call step before calling reset")
        # start_time = time()
        self.step_count += 1
        if action not in ACTIONS.values():
            raise ValueError(f"Invalid action {action}")

        self._apply_action(action)
        reward = 0
        terminated, truncated = self.bprogram.is_terminated(), self._is_truncated()
        info = {}

        if terminated:
            reward = self._calculate_final_reward()

        obs = self._get_observation()
       
        # print("total took", time()-start_time, "seconds")
        return obs, reward, terminated, truncated, info
    
    def _apply_action(self, action) -> bool:
        """ Applies the given action to the BP environment.
        Returns True if the action was successfully applied, False otherwise (meaning that it did nothing - blocked).
        """
        bevent = convert_action_to_bevent(action, self.agent_location, self.agent_direction)
        if type(bevent) is list:
            success = self.bprogram.choose_valid_event_from_list(bevent)
        else:
            success = self.bprogram.choose_event(bevent) # choose one event, no need for super step because there are no requests that matter in the environment defining bthreads
        return success
    
    def _calculate_final_reward(self):
        steps = self.step_count
        return 1 - 0.9 * (steps / self.max_steps)

    def _is_truncated(self):
        return self.step_count >= self.max_steps
    
    def _rand_int(self, low, high):
        value = self._np_random.integers(low, high)
        return value

    def initialize_grid(self):
        """ Initializes the grid with walls, agent, goal, door, and key.
        The grid is used for encoding and decoding the environment state. (like minigrid does)"""
        height, width = self.rows, self.cols

        self.grid = Grid(self.cols, self.rows)
        self.grid.wall_rect(0,0,self.cols, self.rows)
        
        if self.has_goal:
            self.grid.set(*self.goal_location, Goal())

        if self.has_door:
            self.split_idx = self._rand_int(2, width - 2)
            self.grid.vert_wall(self.split_idx, 0) # put a splitting wall and leave a column gap for the agent/door
        else:
            self.split_idx = width - 1

        # Place the agent at a random position and orientation
        # on the left side of the splitting wall (if there is, or just left to the last column otherwise)
        self.place_agent(size=(self.split_idx, height))
        
        if self.has_door:
            # Place a door in the wall
            doorIdx = self._rand_int(1, height - 2)
            self.door_location = self.put_obj(self.split_idx, doorIdx, Door("yellow", is_locked=True, is_open=False))

            # Place a yellow key on the left side
            self.key_location = self.place_obj_with_limit(obj=Key("yellow"), top=(0, 0), size=(self.split_idx, height))
    
    def place_agent(self, size):
        # Sample an orientation
        self.agent_direction = INT_TO_DIR[self._rand_int(0, 4)]
        self.agent_location = self.place_obj_with_limit(obj=None, top=(0,0), size=size)

    # def place_obj(self, obj, top, size):
    #     while True:
    #         pos = self._rand_pos(top, size)
    #         if self.grid.get(*pos) is None:
    #             self.grid.set(*pos, obj)
    #             break
    #     return pos

    def place_obj_with_limit(self, obj, top, size, max_tries=10000):
        for i in range(max_tries):
            pos = self._rand_pos(top, size)
            if self.grid.get(*pos) is None:
                if self.agent_location is not None and np.array_equal(pos, self.agent_location):
                    continue
                self.grid.set(*pos, obj)
                return pos
        
        raise RecursionError(f"Failed to place object after {max_tries} tries")
        
    def put_obj(self, i,j, obj):
        self.grid.set(i, j, obj)
        return i,j

    def _rand_pos(self, top, size):
        x = self._rand_int(top[0], top[0] + size[0])
        y = self._rand_int(top[1], top[1] + size[1])
        return (
            x,
            y
        )

    def update_agent_location(self, x, y):
        self.agent_location = np.array((x, y))
    
    def update_agent_direction(self, new_direction:Orientation):
        self.agent_direction = new_direction

    # Not needed for anything functional just good if need for tracing current state
    def update_key_location(self, x, y):
        self.key_location = (x,y)

    def _get_observation(self):
        env_state = self._get_env_state()
        if self.use_bthreads_state:
            bp_state = self.bprogram.get_current_states()
            state = {ENV_STATE_NAME: env_state, BTHREADS_STATE_NAME: bp_state}
        else:
            state = env_state
        return state

        
    def _get_env_state(self):
        state = self.grid.encode()
        x,y = self.agent_location
        curr_agent_state = (AGENT_STATE[0], AGENT_STATE[1], DIR_TO_INT[self.agent_direction]) # agent index, agent color, agent state
        state[x,y] = curr_agent_state
        
        return state
    
    def render(self):
        if self._called_reset is None:
            raise Exception("Cannot render before environment reset")
        return self.grid.render(TILE_PIXELS, self.agent_location, DIR_TO_INT[self.agent_direction])


def get_key_bthreads(key_location, initial_orientation):
    key_bthread=[
                 key(*key_location), 
                 key_drop_pickup_alternate(), 
                 key_picked_up(*key_location), 
                 key_pickup_only(*key_location), 
                 key_pickup_if_infront(*key_location, initial_orientation)
                ]
    return key_bthread
    
def get_door_bthreads(door_location, initial_orientation):
    door_bthread=[
                   door(*door_location), 
                  door_at(*door_location), 
                  door_alternate_open_close(*door_location), 
                  door_open_if_infront(*door_location, initial_orientation),
                  door_open_with_key(*door_location)
                ]
    return door_bthread


def get_doorkey_bp_program(env: DoorKeyEnvBP):
    key_location = env.key_location
    agent_location = env.agent_location
    agent_orientation = env.agent_direction
    goal_location = env.goal_location 
    door_location = env.door_location

    interior_walls = [(env.split_idx, y) for y in range(env.rows) if y != door_location[1]] # all walls except the door location


    door_bthreads = get_door_bthreads(door_location, agent_orientation)
    key_bthreads = get_key_bthreads(key_location, agent_orientation)
    map_bthreads = get_map_bthreads(env.rows, env.cols, goal_location, agent_location, interior_walls)
    agent_bthreads = get_agent_bthreads(agent_orientation)
    
    # empty_state = EmptyEnv((map_size-2, map_size-2), (1,1), initial_orientation, rows, cols)

    
    bprogram = bp.BProgram(
                bthreads= map_bthreads + 
                agent_bthreads +
                door_bthreads  + 
                key_bthreads   +
                [agent_location_updater(env), agent_orientation_updater(env)]+
                [key_place_updater(env)]+
                [door_state_updater(env)] 
                # + [doorkey_env_requester(env.rows, env.cols)]
                ,
                # event_selection_strategy=bp.SimpleEventSelectionStrategy(),
                event_selection_strategy=MinigridCustomeESS(),
                # listener=bp.PrintBProgramRunnerListener()
                )
    
    return bprogram
    


@bp.thread
def agent_location_updater(env: BPMinigridBaseEnv):
    while True:
        e = yield bp.sync(waitFor=move_event)
        env.update_agent_location(e.data["i"], e.data["j"])

@bp.thread
def agent_orientation_updater(env: BPMinigridBaseEnv):
    while True:
        e = yield bp.sync(waitFor=rotate_event)
        env.update_agent_direction(e.data["orientation"])

@bp.thread
def key_place_updater(env: BPMinigridBaseEnv):
    while True:
        e = yield bp.sync(waitFor=bp.EventSetList([pickup_event, drop_event]))
        if e in drop_event:
            env.grid.set(e.data["i"], e.data["j"], Key("yellow"))
            env.update_key_location(e.data["i"], e.data["j"])
        else:
            env.grid.set(e.data["i"], e.data["j"], None)
            env.update_key_location(-1,-1)


@bp.thread
def door_state_updater(env: BPMinigridBaseEnv):
    is_locked = True
    while True:
        e = yield bp.sync(waitFor=bp.EventSetList([open_event, close_event]))
        if e in open_event:
            is_locked = False
            env.grid.set(e.data["i"], e.data["j"], Door("yellow", is_open=True, is_locked=is_locked))
        else:
            env.grid.set(e.data["i"], e.data["j"], Door("yellow", is_open=False, is_locked=is_locked))

# @bp.thread
# def doorkey_env_requester(rows, cols):
#     all_move_events = [Move(i,j) for i in range(rows) for j in range(cols)]
#     all_rotate_events = [Rotate(orientation) for orientation in orientations_ordered]
#     all_open_events = [Open(i,j) for i in range(rows) for j in range(cols)]
#     all_close_events = [Close(i,j) for i in range(rows) for j in range(cols)]
#     all_pickup_events = [Pickup(i,j) for i in range(rows) for j in range(cols)]
#     all_drop_events = [Drop(i,j) for i in range(rows) for j in range(cols)]
#     all_events = all_move_events + all_rotate_events + all_open_events + all_close_events + all_pickup_events + all_drop_events
#     while True:
#         e = yield bp.sync(request=all_events)