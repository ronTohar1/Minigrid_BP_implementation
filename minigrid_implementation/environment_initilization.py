import minigrid
from minigrid.wrappers import ImgObsWrapper, FullyObsWrapper
import numpy as np
# from stable_baselines3.common.monitor import Monitor
import gymnasium as gym
from minigrid.core.constants import OBJECT_TO_IDX
from gymnasium.wrappers.frame_stack import FrameStack
from minigrid_bpstrats_gym.bp_gym import BPGymEnv
from minigrid_implementation.minigrid_bp_environments.bp_minigrid_environments import *
from minigrid_implementation.minigrid_bp_environments.bp_minigrid_base_env import BPObsAndBPStratsEnv
from minigrid_implementation.utilities import BTHREADS_STATE_NAME, ENV_STATE_NAME
from minigrid.wrappers import SymbolicObsWrapper

" Regular minigrdi environments initialization functions"
def create_minigrid_env(env_name, max_episode_steps=500, render_mode=None, partially_observable=False, frame_stack=None):
    env = gym.make(env_name, max_steps=max_episode_steps, render_mode=render_mode)
    
    # env=SymbolicObsWrapper(env) # use symbolic observation wrapper
    if not partially_observable:
        env = FullyObsWrapper(env)
    env = ImgObsWrapper(env) # Dont use languag/mission description (only the image of the board)
    env = ChangeAxisWrapper(env) # for the feature extractor usage.
    
    if frame_stack:
        env = FrameStack(env, frame_stack)
        
    return env

" Minigrid environments with BProgram strategies initialization functions"
def create_minigrid_bp_env(env_name, max_episode_steps=500, render_mode=None, add_general_BT=False, frame_stack=None):
    """create a minigrid environment with bp strategies option"""
    
    env = gym.make(env_name, max_steps=max_episode_steps, render_mode=render_mode)
    
    print("Creating minigrid environment with symbolic obs wrapper")

    env = FullyObsWrapper(env)
    env = ObjectsLocationWrapper(env)
    env = ImgObsWrapper(env) # Dont use languag/mission description (only the image of the board)
    env = BPGymEnv(env, add_strategies=True, as_image=True, axis=2, generalBT=add_general_BT) # bp strats assume WxHxC so no need to change axis
    
    env = ChangeAxisWrapper(env) # for the feature extractor usage.

    if frame_stack is not None:
        env = FrameStack(env, frame_stack)
    return env

" Minigrid environments with BThreads observations initialization functions"
def create_minigrid_custome_bp_env(env_name, 
                                   max_episode_steps=500, 
                                   render_mode=None,
                                   add_strategies=False, 
                                   add_general_BT=False, 
                                   use_bthreads_state: bool = False,
                                   frame_stack=None,
                                   bp_obs_only: bool=False):
    """Create a minigrid environment that is based on a BProgram only"""
    name_parts = env_name.split("-")
    env_name = name_parts[1]
    if env_name == "Empty":
        env_size = int(name_parts[3][0]) # true for doorkey and (empty random) for now
        env = EmptyBPEnv(size=env_size, max_steps=max_episode_steps, use_bthreads_state=use_bthreads_state)
    elif env_name == "DoorKey":
        env_size = int(name_parts[2][0]) # true for doorkey and empty for now
        env = DoorKeyBPEnv(size=env_size, max_steps=max_episode_steps, use_bthreads_state=use_bthreads_state)
    elif env_name == "Unlock":
        env = UnlockBPEnv(max_steps=max_episode_steps, use_bthreads_state=use_bthreads_state)
    elif env_name == "BlockedUnlockPickup":
        env = BlockedUnlockPickupBPEnv(max_steps=max_episode_steps, use_bthreads_state=use_bthreads_state)
    elif env_name == "UnlockPickup":
        env = UnlockPickupBPEnv(max_steps=max_episode_steps, use_bthreads_state=use_bthreads_state)
    else:
        raise Exception(f"Currently {env_name} is not supported")
    
    if add_strategies:
        env = BPObsAndBPStratsEnv(env, add_strategies=True, as_image=True, axis=2, generalBT=add_general_BT)
    elif bp_obs_only:
        print("wrapping with bp obs only")
        env = BPObsWrapper(env)

    # env = ObjectsLocationWrapper(env)
    if not bp_obs_only:
        env = ChangeAxisWrapperCustomBPEnv(env) if use_bthreads_state else ChangeAxisWrapper(env)# for the feature extractor usage.

    if frame_stack is not None:
        env = FrameStack(env, frame_stack)

    return env
    


class BPObsWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        assert isinstance(env.observation_space, gym.spaces.Dict), \
            "This wrapper only works with Dict observation spaces"
        assert BTHREADS_STATE_NAME in env.observation_space.spaces, \
            "'bla' key not found in observation space"
        super().__init__(env)
        self.observation_space = env.observation_space.spaces[BTHREADS_STATE_NAME]        

    def observation(self, observation):
        return observation[BTHREADS_STATE_NAME]

# This is if we want the channels to be the first in the shape of the observation
# The feature extractor assumes CxHxW, and the observation is actually WxHxC after applying ImgObsWrapper and BPGymWrapper
class ChangeAxisWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, **kwargs):
        super().__init__(env,**kwargs)
        old_shape = self.observation_space.shape
        new_shape = (old_shape[2],old_shape[1],old_shape[0])
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=new_shape, dtype=np.uint8)
        self.action_space = env.action_space

    def observation(self, observation):
        return np.swapaxes(observation, 0 , 2)
    
# for the featrue extractor i replace the first and last channels so it is CxHxW instead of HxWxC
class ChangeAxisWrapperCustomBPEnv(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, **kwargs):
        super().__init__(env,**kwargs)
        old_shape = self.observation_space[ENV_STATE_NAME].shape
        new_shape = (old_shape[2],old_shape[1],old_shape[0])
        self.observation_space = gym.spaces.Dict({ENV_STATE_NAME: gym.spaces.Box(low=0, high=255, shape=new_shape, dtype=np.uint8),
                                                  BTHREADS_STATE_NAME: self.observation_space[BTHREADS_STATE_NAME]})
        self.action_space = env.action_space

    def observation(self, observation):
        env_obs = observation[ENV_STATE_NAME]
        env_obs = np.swapaxes(env_obs, 0 , 2)
        observation[ENV_STATE_NAME] = env_obs
        return observation
    
class ObjectsLocationWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, print_location=False, partially_observable=False ,**kwargs):
        super().__init__(env,**kwargs)
        self.print_location = print_location
        self.env = env
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.partially_observable = partially_observable

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info["objects_location"] = self._get_location_info(obs)
        info["agent_direction"] = self.get_agent_direction(obs)
        return obs, info
    
    def render(self, **kwargs):
        return self.env.render(**kwargs)
    
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["objects_location"] = self._get_location_info(obs)
        info["agent_direction"] = self.get_agent_direction(obs)
        if self.print_location:
            print(info["objects_location"])
        return obs, reward, terminated, truncated, info
    
    def get_agent_direction(self, obs):
        direction = obs["direction"]
        return direction
    
    def _get_location_info(self, obs):
        image = obs["image"]

        def get_object_location(image,object_name):
            object_idx = OBJECT_TO_IDX[object_name]
            object_loc = np.where(image[:,:,0] == object_idx)
            if len(object_loc[0]) == 0:
                object_loc = None
            else:
                object_loc = list(zip(object_loc[0],object_loc[1])) if object_loc else None
                if len(object_loc) == 1:
                    object_loc = object_loc[0]
        
            return object_loc
        
        def get_states(objects_locations):
            if objects_locations is None:
                return None
            if not isinstance(objects_locations,list):
                objects_locations = [objects_locations]
            states = [obs["image"][loc[0],loc[1],2] for loc in objects_locations]
            if len(states) == 1:
                    states = states[0]
            return states

        # make the locations a tuple of 2 elements
        key_loc = get_object_location(image,"key")
        box_loc = get_object_location(image,"box")
        agent_loc = get_object_location(image,"agent")
        ball_loc = get_object_location(image,"ball")
        door_loc = get_object_location(image,"door")

        door_state = get_states(door_loc)
        key_state = get_states(key_loc)

        goal_loc = get_object_location(image,"goal")
        return {"key": key_loc, 
                "box": box_loc,
                "agent": agent_loc, 
                "ball": ball_loc, 
                "door": door_loc, 
                "door_state": door_state,
                "goal": goal_loc,
                "key_state": key_state,}