from typing import Callable
import bppy as bp
from bppy.gym import *
import numpy as np
import random
# from utilities import *
from minigrid_bpstrats_gym.bp_gym import BPGymEnv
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
from minigrid.core.world_object import Goal, Door, Key, Ball
import minigrid.core.world_object as minigrid_objects

from gymnasium.spaces import Box, Discrete

from time import time

from dataclasses import dataclass

from pprint import pprint


@dataclass
class MapArguments:
    rows: int
    cols: int
    max_steps: int = 100
    goal_location: tuple = None
    key_location: tuple = None
    door_location: tuple = None
    agent_location: tuple = None
    agent_direction: Orientation = None
    blocking_object_location: tuple = None
    pickup_goal_object_location: tuple = None
    split_idx: int = None  # Used for split_idx_middle, the index of the splitting wall in the grid
    
    key_color: str = "yellow"  # Default key color
    door_color: str = "yellow"  # Default door color
    box_color: str = "blue"
    ball_color: str = "blue"
    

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
                 get_bthreads_func: Callable[[], bp.BProgram],
                 rows=5, 
                 cols=5,
                 has_goal: bool = True,
                 has_door: bool = True,
                 has_door_blocking_object: bool = False,
                 has_pickup_goal = False,
                 split_idx_middle: bool = False,
                 max_steps=100, 
                 use_bthreads_state: bool = False):
        super().__init__()

        self.has_goal = has_goal
        self.has_door = has_door
        self.has_door_blocking_object = has_door_blocking_object
        self.has_pickup_goal = has_pickup_goal
        self.split_idx_middle = split_idx_middle
        
        self._map_args = MapArguments(rows=rows, 
                                        cols=cols, 
                                        max_steps=max_steps)
        self._called_reset = False
        
        self.use_bthreads_state = use_bthreads_state

        self.action_space = Discrete(7)

        self.step_count = 0

        self.get_bthreads_func = get_bthreads_func
        self.bp_wrapper = BPwrapperMinigrid()

        self.reset()

        obs_space = Box(0, 255, (cols,rows,3), dtype=np.uint8)
        if use_bthreads_state:

            bp_state_shape = self.bp_wrapper.get_current_states().shape
            self.observation_space = gym.spaces.Dict({ENV_STATE_NAME: obs_space, 
                                                      BTHREADS_STATE_NAME: Box(low=0, high=1, shape=bp_state_shape, dtype=np.int32)})
        else:
            self.observation_space = obs_space


    def init_map_args(self):
        """ Initializes the map arguments for the environment."""
        self._map_args.agent_location = self.agent_location
        self._map_args.agent_direction = self.agent_direction

        self._map_args.goal_location = self.goal_location if self.has_goal else None
        self._map_args.key_location = self.key_location if self.has_door else None
        self._map_args.door_location = self.door_location if self.has_door else None
    
    @property
    def map_args(self) -> MapArguments:
        return self._map_args
    
    def __getattr__(self, name):
    # Only called if attribute is not found normally
        if hasattr(self._map_args, name):
            return getattr(self._map_args, name)
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")
    
    def __setattr__(self, name, value):
        # First try to set known attributes normally
        if name in self.__dict__ or name in getattr(type(self), '__annotations__', {}):
            super().__setattr__(name, value)
        elif '_map_args' in self.__dict__ and hasattr(self._map_args, name):
            setattr(self._map_args, name, value)
        else:
            super().__setattr__(name, value)

    def reset(self, seed=None, options=None, **kwargs):
        if seed is None:
            seed = random.randint(0, 2**32 - 1)
        super().reset(seed=seed, options=options)
        self._called_reset = True
        self.objects_initial_locations = []

        default_map_args: MapArguments = kwargs.get('default_map_args', None)
        if default_map_args is not None:
            self.init_grid_with_default_map_args(default_map_args)
        else:
            self.initialize_grid()
        self.init_map_args()

        self.step_count = 0
        self.bp_wrapper.reset(self.get_bthreads_func(self))

        # This should be for the starting move.
        self.bp_wrapper.advance_randomly() 

        return self._get_observation(), {}

    def step(self, action: int):
        # if not self._called_reset:
            # raise Exception("Cannot call step before calling reset")
        # start_time = time()
        self.step_count += 1
        if action not in ACTIONS.values():
            raise ValueError(f"Invalid action {action}")

        self._apply_action(action)
        reward = 0
        terminated, truncated = self.bp_wrapper.is_terminated(), self._is_truncated()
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
            success = self.bp_wrapper.choose_valid_event_from_list(bevent)
        else:
            success = self.bp_wrapper.choose_event(bevent) # choose one event, no need for super step because there are no requests that matter in the environment defining bthreads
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
        self.agent_location = None # Very important to reset this before placing the agent, so that the random seed will stay the same (you can look at place_obj_with_limit and understand that we check if this is None, and if it is not there is a problem.... because it is like the previous agent location is taken)

        self.grid = Grid(width, height)
        self.grid.wall_rect(0,0,self.cols, self.rows)
        
        if self.has_goal:
            self.goal_location = (self.cols - 2, self.rows - 2)
            self.grid.set(*self.goal_location, Goal())

        if self.has_door:
            if self.split_idx_middle:
                # Place a splitting wall in the middle of the grid
                # and leave a column gap for the agent/door
                # check width is uneven
                if width % 2 == 0:
                    raise ValueError("Width must be odd when split_idx_middle is True")
                self.split_idx = width // 2
            else:
                self.split_idx = self._rand_int(2, width - 2)
            self.grid.vert_wall(self.split_idx, 0) # put a splitting wall and leave a column gap for the agent/door
        else:
            self.split_idx = width - 1

        
        
        if self.has_door:
            # Place a door in the wall
            doorIdx = self._rand_int(1, height - 2)
            self.door_location = self.put_obj(self.split_idx, doorIdx, Door(self._map_args.door_color, is_locked=True, is_open=False))

            if self.has_door_blocking_object:
                self._map_args.blocking_object_location = (self.door_location[0]-1, self.door_location[1])
                self.grid.set(*self._map_args.blocking_object_location, Ball(self._map_args.ball_color))
                self.objects_initial_locations.append(self._map_args.blocking_object_location)
            if self.has_pickup_goal:
                self._map_args.pickup_goal_object_location = self.place_obj_with_limit(minigrid_objects.Box(self._map_args.box_color), top=(self.split_idx, 0), size=(width-self.split_idx, height))
                self.objects_initial_locations.append(self._map_args.pickup_goal_object_location)


            # Place a yellow key on the left side
            self.key_location = self.place_obj_with_limit(obj=Key(self._map_args.key_color), top=(0, 0), size=(self.split_idx, height))
            self.objects_initial_locations.append(self._map_args.key_location)

        # Place the agent at a random position and orientation
        # on the left side of the splitting wall (if there is, or just left to the last column otherwise)
        self.place_agent(size=(self.split_idx, height))

    def init_grid_with_default_map_args(self, default_map_args: MapArguments):
        """ Initializes the grid with the default map arguments.
        This is used to reset the environment with a specific map configuration."""
        rows, cols, max_steps = self.rows, self.cols, self.max_steps 
        self._map_args = default_map_args
        self._map_args.rows = rows
        self._map_args.cols = cols
        self._map_args.max_steps = max_steps

        assert self._map_args.agent_location is not None, "Agent location must be set in the map arguments"
        assert self._map_args.agent_direction is not None, "Agent direction must be set in the map arguments"

        self.grid = Grid(self._map_args.cols, self._map_args.rows)
        self.grid.wall_rect(0,0,self.cols, self.rows)

        self.grid.set(*self._map_args.agent_location, None)  # Set the agent state in the grid

        if self.has_door:
            assert self._map_args.agent_location != self.map_args.key_location, "Agent location cannot be the same as key location"
            assert self._map_args.agent_location != self.map_args.door_location, "Agent location cannot be the same as door location"
            assert self._map_args.door_location is not None, "Door location must be set in the map arguments"
            assert self._map_args.key_location is not None, "Key location must be set in the map arguments"
            assert self._map_args.split_idx is not None, "Split index must be set in the map arguments"
            assert self._map_args.split_idx == self._map_args.door_location[0], "Split index must be the same as door location x coordinate"

            self.grid.vert_wall(self.split_idx, 0)  # put a splitting wall and leave a column gap for the agent/door
            self.grid.set(*self._map_args.door_location, Door(self.door_color, is_locked=True, is_open=False))
            self.grid.set(*self._map_args.key_location, Key(self.key_color))
            self.objects_initial_locations.append(self._map_args.key_location)

            if self.has_pickup_goal:
                self.grid.set(*self._map_args.pickup_goal_object_location, minigrid_objects.Box(self._map_args.box_color))
                self.objects_initial_locations.append(self._map_args.pickup_goal_object_location)
            if self.has_door_blocking_object:
                self.grid.set(*self._map_args.blocking_object_location, minigrid_objects.Ball(self._map_args.ball_color))
                self.objects_initial_locations.append(self._map_args.blocking_object_location)
            
                

        if self.has_goal: 
            assert self._map_args.goal_location is not None, "Goal location must be set in the map arguments"
            self.grid.set(*self._map_args.goal_location, Goal())
        
        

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

    # place object wher the top left corner is top, and until size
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

    # # Not needed for anything functional just good if need for tracing current state
    # def update_key_location(self, location: tuple=None):
    #     if location is None:
    #         self.grid.set(self.key_location[0], self.key_location[1], None)
    #     else:
    #         self.grid.set(location[0], location[1], Key(self.key_color))
    #     self.key_location = location

    def update_object_location(self, location: tuple, object_type:str, remove:bool):
        if object_type == ObjectTypes.KEY.value:
            if remove:
                self.grid.set(self.key_location[0], self.key_location[1], None)
            else:
                self.grid.set(location[0], location[1], self.get_object(object_type))
            self.key_location = location

        elif object_type == ObjectTypes.BALL.value:
            if remove:
                self.grid.set(self._map_args.blocking_object_location[0], self._map_args.blocking_object_location[1], None)
            else:
                self.grid.set(location[0], location[1], self.get_object(object_type))
            self._map_args.blocking_object_location = location

        elif object_type == ObjectTypes.BOX.value:
            if remove:
                self.grid.set(self._map_args.pickup_goal_object_location[0], self._map_args.pickup_goal_object_location[1], None)
            else:
                self.grid.set(location[0], location[1], self.get_object(object_type))
            self._map_args.pickup_goal_object_location = location
        else:
            raise Exception("not a valid object type", object_type)
        
    def get_object(self, object_type: str=None):
        if object_type is None:
            return None
        if object_type == ObjectTypes.KEY.value:
            return Key(self._map_args.key_color)
        if object_type == ObjectTypes.BALL.value:
            return Ball(self._map_args.ball_color)
        if object_type == ObjectTypes.BOX.value:
            return minigrid_objects.Box(self._map_args.box_color)

    def update_door_state(self, is_open: bool, is_locked: bool):
        self.grid.set(self.door_location[0], self.door_location[1], Door(self.door_color, is_open=is_open, is_locked=is_locked))

    def _get_observation(self):
        env_state = self._get_env_state()
        if self.use_bthreads_state:
            bp_state = self.bp_wrapper.get_current_states()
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
    
    def render(self, mode=None):
        if self._called_reset is None:
            raise Exception("Cannot render before environment reset")
        return self.grid.render(TILE_PIXELS, self.agent_location, DIR_TO_INT[self.agent_direction])





class MinigridObsWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        assert isinstance(env.observation_space, gym.spaces.Dict), \
            "This wrapper only works with Dict observation spaces"
        assert ENV_STATE_NAME in env.observation_space.spaces, \
            "'bla' key not found in observation space"
        super().__init__(env)
        self.observation_space = env.observation_space.spaces[ENV_STATE_NAME]        

    def observation(self, observation):
        return observation[ENV_STATE_NAME]


# class BPObsEnvToBPGymAdapter(gym.Env):
#     def __init__(self, env_bpm: BPMinigridBaseEnv, add_strategies=False, as_image=False, axis=0, generalBT=True):
#         env_bpstrats = BPGymEnv(MinigridObsWrapper(env_bpm))
#         self.observation_space = gym.spaces.Dict({
#             ENV_STATE_NAME: env_bpstrats.observation_space,
#             BTHREADS_STATE_NAME: env_bpm.observation_space[BTHREADS_STATE_NAME]
#         })

class LastObservationWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.last_obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_obs = obs
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.last_obs = obs
        return obs, reward, terminated, truncated, info



class BPObsEnvToBPGymAdapter(BPGymEnv):
    def __init__(self, env_bpm: BPMinigridBaseEnv,add_strategies=False, as_image=False, axis=0, generalBT=True, **kwargs):
        self.env_bpm = LastObservationWrapper(env_bpm)
        super().__init__(MinigridObsWrapper(self.env_bpm), add_strategies=add_strategies, as_image=as_image, axis=axis,generalBT=generalBT)
        
    
class BPObsAndBPStratsEnv(gym.ObservationWrapper):
    def __init__(self, env_bpm: BPMinigridBaseEnv,add_strategies=False, as_image=False, axis=0, generalBT=True, **kwargs):
        bpgym_env = BPObsEnvToBPGymAdapter(env_bpm, add_strategies=add_strategies, as_image=as_image, axis=axis,generalBT=generalBT)
        super().__init__(bpgym_env)
        self.observation_space = gym.spaces.Dict({
            ENV_STATE_NAME: self.observation_space,
            BTHREADS_STATE_NAME: env_bpm.observation_space[BTHREADS_STATE_NAME]
        })
 

    def observation(self, observation):
        env_state_obs = observation
        bthreads_state_obs = self.env_bpm.last_obs[BTHREADS_STATE_NAME]
        # print("the last obs is", bthreads_state_obs)
        obs = {ENV_STATE_NAME: env_state_obs,
                BTHREADS_STATE_NAME: bthreads_state_obs}
        # print("the obs is", obs)
        return obs
    
class BPObsAndBPStratsNoOriginalObsEnv(gym.ObservationWrapper):
    def __init__(self, env_bpm: BPMinigridBaseEnv,add_strategies=False, as_image=False, axis=0, generalBT=True, **kwargs):
        bp_env = BPObsAndBPStratsEnv(env_bpm, add_strategies=add_strategies, as_image=as_image, axis=axis,generalBT=generalBT)
        super().__init__(bp_env)
        env_obs_space = self.observation_space[ENV_STATE_NAME]
        # env obs space is HxWxC, we want HxWx[3:C]
        env_obs_space = gym.spaces.Box(low=0, high=255, shape=(env_obs_space.shape[0], env_obs_space.shape[1], env_obs_space.shape[2]-3), dtype=np.uint8)

        self.observation_space = gym.spaces.Dict({
            ENV_STATE_NAME: env_obs_space,
            BTHREADS_STATE_NAME: self.observation_space[BTHREADS_STATE_NAME]
        })
 

    def observation(self, observation):
        env_state_obs = observation
        bthreads_state_obs = self.env_bpm.last_obs[BTHREADS_STATE_NAME]
        env_state_obs = env_state_obs[:, :, 3:]  # Remove the first 3 channels from the observation
        # print("the last obs is", bthreads_state_obs)
        obs = {ENV_STATE_NAME: env_state_obs,
                BTHREADS_STATE_NAME: bthreads_state_obs}
        # print("the obs is", obs)
        return obs