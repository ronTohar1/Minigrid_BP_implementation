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

def get_walls_bthreads(rows, cols, interior_locations=None):
    if rows != cols:
        raise Exception("Rows and columns should be the same for now")
    height, width = rows, cols
    if interior_locations is None:
        interior_locations = []
    walls =  [wall(x,y) for (x,y) in interior_locations] 
    walls += [wall(x, 0) for x in range(width)] 
    walls += [wall(x, height-1) for x in range(width)] 
    walls += [wall(0, y) for y in range(height)] 
    walls += [wall(width-1, y) for y in range(height)]
    return walls

def get_map_bthreads( start_location=None, goal_location=None):
    bthreads = []
    if goal_location is not None:
        bthreads.append(goal(*goal_location))
    if start_location is not None:
        bthreads.append(start(*start_location))
    return bthreads


def get_agent_bthreads(initial_orientation):
    return [rotate_from_up(initial_orientation),
            rotate_from_down(initial_orientation),
            rotate_from_left(initial_orientation),
            rotate_from_right(initial_orientation), 
            move_forward_only(initial_orientation), 
            rotate_from_left(initial_orientation)
            ]