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
from minigrid_implementation.component_bthreads.object_bthreads import *
# from minigrid_implementation.state_bthreads.empty_env_state import EmptyEnv
import gymnasium as gym

from minigrid_implementation.custome_ess import MinigridCustomeESS
from minigrid_implementation.minigrid_bp_environments.bp_minigrid_base_env import BPMinigridBaseEnv
from minigrid_implementation.minigrid_events import agent_actions_event_set
from minigrid_implementation.utilities import *
from minigrid_implementation.minigrid_constants import *
from minigrid.core.grid import Grid
from minigrid.core.world_object import Goal, Door, Key

from gymnasium.spaces import Box, Discrete
from minigrid_implementation.minigrid_events import ObjectTypes
from time import time


def get_key_bthreads(key_location, initial_orientation):
    return get_object_bthreads(key_location, initial_orientation, ObjectTypes.KEY.value)
    
def get_object_bthreads(object_location, initial_orientation, object_type):
    i,j = object_location
    object_bthread=[
                 object_drop_pickup_alternate(object_type), 
                #  object_pickup_if_infront(i,j, initial_orientation),
                 object_at(i,j, object_type)
                ]
    return object_bthread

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
    # if rows != cols:
        # raise Exception("Rows and columns should be the same for now")
    height, width = rows, cols
    if interior_locations is None:
        interior_locations = []
    walls =  [wall(x,y) for (x,y) in interior_locations] 
    walls += [wall(x, 0) for x in range(width)] 
    walls += [wall(x, height-1) for x in range(width)] 
    walls += [wall(0, y) for y in range(height)] 
    walls += [wall(width-1, y) for y in range(height)]
    return walls

def get_map_bthreads(rows, cols, objects_locations: List[Tuple[int,int]], locations_to_exclude: List[Tuple[int,int]] ,start_location, goal_location=None):
    bthreads = []
    if goal_location is not None:
        bthreads.append(goal(*goal_location))
    bthreads.append(start(*start_location))
    locations_to_exclude = set(locations_to_exclude) if locations_to_exclude is not None else []
    for x in range(cols):
        for y in range(rows):
            if (x,y) in locations_to_exclude: # walls and non objects like a door
                continue
            if (x,y) not in objects_locations:
                bthreads.append(cell(x, y, False))
            else:
                bthreads.append(cell(x, y, True))
    return bthreads


def get_agent_bthreads(initial_orientation):
    return [rotate_from_up(initial_orientation),
            rotate_from_down(initial_orientation),
            rotate_from_left(initial_orientation),
            rotate_from_right(initial_orientation), 
            move_forward_only(initial_orientation), 
            rotate_from_left(initial_orientation),
            agent_pickup_drop_infront_only(initial_orientation),
            agent_pickup_drop_alternate(),
            ]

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

# @bp.thread
# def key_place_updater(env: BPMinigridBaseEnv):
#     while True:
#         e = yield bp.sync(waitFor=bp.EventSetList([pickup_object_events(ObjectTypes.KEY.value), drop_object_events(ObjectTypes.KEY.value)]))
#         if e in drop_event:
#             env.update_key_location((e.data["i"], e.data["j"]))
#         else:
#             env.update_key_location(None)  # Key is picked up, so no location

@bp.thread
def object_place_updater(env: BPMinigridBaseEnv):
    while True:
        e = yield bp.sync(waitFor=bp.EventSetList([pickup_event, drop_event]))
        if e in drop_event:
            env.update_object_location((e.data["i"], e.data["j"]), e.data["object_type"], remove=False)
        else:
            env.update_object_location((e.data["i"], e.data["j"]), e.data["object_type"], remove=True)  # Key is picked up, remove it


@bp.thread
def door_state_updater(env: BPMinigridBaseEnv):
    is_locked = True
    while True:
        e = yield bp.sync(waitFor=bp.EventSetList([open_event, close_event]))
        if e in open_event:
            is_locked = False
            env.update_door_state(is_open=True, is_locked=is_locked)
        else:
            env.update_door_state(is_open=False, is_locked=is_locked)
            



def get_doorkey_bp_program(env: BPMinigridBaseEnv):
    """
    Creates a BProgram for the DoorKey environment.
    The environment must have the following attributes set:
    - key_location: The location of the key in the grid.
    - door_location: The location of the door in the grid.
    - goal_location: The location of the goal in the grid.  
    """

    assert env.key_location is not None, "Key location must be set in the environment: DoorKey"
    assert env.door_location is not None, "Door location must be set in the environment: DoorKey"
    assert env.goal_location is not None, "Goal location must be set in the environment: DoorKey"
    assert env.agent_location is not None, "Agent location must be set in the environment: DoorKey"
    assert env.agent_direction is not None, "Agent direction must be set in the environment: DoorKey"

    key_location = env.key_location
    agent_location = env.agent_location
    agent_orientation = env.agent_direction
    goal_location = env.goal_location 
    door_location = env.door_location

    interior_walls = [(env.split_idx, y) for y in range(env.rows) if y != door_location[1]] # all walls except the door location
    door_bthreads = get_door_bthreads(door_location, agent_orientation)
    key_bthreads = get_key_bthreads(key_location, agent_orientation)
    map_bthreads = get_map_bthreads(env.rows, 
                                    env.cols, 
                                    objects_locations=env.objects_initial_locations, 
                                    locations_to_exclude=interior_walls + [door_location],
                                    start_location=agent_location, 
                                    goal_location=goal_location)
    walls_bthreads = get_walls_bthreads(env.rows, env.cols, interior_locations=interior_walls)
    agent_bthreads = get_agent_bthreads(agent_orientation)
    
    # empty_state = EmptyEnv((map_size-2, map_size-2), (1,1), initial_orientation, rows, cols)

    
    bprogram = bp.BProgram(
                bthreads= map_bthreads + 
                walls_bthreads +
                agent_bthreads +
                door_bthreads  + 
                key_bthreads   +
                [objects_in_env([ObjectTypes.KEY.value])] +
                [agent_location_updater(env), agent_orientation_updater(env)]+
                [object_place_updater(env)]+
                [door_state_updater(env)] 
                ,
                # event_selection_strategy=bp.SimpleEventSelectionStrategy(),
                event_selection_strategy=MinigridCustomeESS(),
                # listener=bp.PrintBProgramRunnerListener()
                )
    
    return bprogram
    
def get_unlock_bp_program(env: BPMinigridBaseEnv):
    """
    Creates a BProgram for the Unlock environment.
    The environment must have the following attributes set:
    - key_location: The location of the key in the grid.
    - door_location: The location of the door in the grid.
    - goal_location: The location of the goal in the grid.  
    """

    assert env.key_location is not None, "Key location must be set in the environment: DoorKey"
    assert env.door_location is not None, "Door location must be set in the environment: DoorKey"
    assert env.agent_location is not None, "Agent location must be set in the environment: DoorKey"
    assert env.agent_direction is not None, "Agent direction must be set in the environment: DoorKey"

    key_location = env.key_location
    agent_location = env.agent_location
    agent_orientation = env.agent_direction
    door_location = env.door_location

    interior_walls = [(env.split_idx, y) for y in range(env.rows) if y != door_location[1]] # all walls except the door location

    door_bthreads = get_door_bthreads(door_location, agent_orientation)
    key_bthreads = get_key_bthreads(key_location, agent_orientation)
    map_bthreads = get_map_bthreads(env.rows, 
                                    env.cols, 
                                    objects_locations=env.objects_initial_locations, 
                                    locations_to_exclude=interior_walls + [door_location] ,
                                    start_location=agent_location)
    walls_bthreads = get_walls_bthreads(env.rows, env.cols, interior_locations=interior_walls)
    agent_bthreads = get_agent_bthreads(agent_orientation)
    
    # empty_state = EmptyEnv((map_size-2, map_size-2), (1,1), initial_orientation, rows, cols)

    
    bprogram = bp.BProgram(
                bthreads= map_bthreads + 
                walls_bthreads +
                agent_bthreads +
                door_bthreads  + 
                key_bthreads   +
                [objects_in_env([ObjectTypes.KEY.value])] +
                [terminate_when_door_open(*door_location)] +
                [agent_location_updater(env), agent_orientation_updater(env)]+
                [object_place_updater(env)]+
                [door_state_updater(env)] 
                ,
                event_selection_strategy=MinigridCustomeESS(),
                )
    
    return bprogram


def get_unlock_pickup_bp_program(env: BPMinigridBaseEnv):
    """
    Creates a BProgram for the Unlock environment.
    The environment must have the following attributes set:
    - key_location: The location of the key in the grid.
    - door_location: The location of the door in the grid.
    - goal_location: The location of the goal in the grid.  
    """

    assert env.key_location is not None, "Key location must be set in the environment: DoorKey"
    assert env.door_location is not None, "Door location must be set in the environment: DoorKey"
    assert env.agent_location is not None, "Agent location must be set in the environment: DoorKey"
    assert env.agent_direction is not None, "Agent direction must be set in the environment: DoorKey"

    key_location = env.key_location
    agent_location = env.agent_location
    agent_orientation = env.agent_direction
    door_location = env.door_location
    pickup_goal_location = env.pickup_goal_object_location

    interior_walls = [(env.split_idx, y) for y in range(env.rows) if y != door_location[1]] # all walls except the door location

    door_bthreads = get_door_bthreads(door_location, agent_orientation)
    key_bthreads = get_key_bthreads(key_location, agent_orientation)
    pickup_goal_object_bthreads = get_object_bthreads(pickup_goal_location, agent_orientation, ObjectTypes.BOX.value)
    map_bthreads = get_map_bthreads(env.rows, 
                                    env.cols, 
                                    objects_locations=env.objects_initial_locations, 
                                    locations_to_exclude=interior_walls + [door_location] ,
                                    start_location=agent_location)
    walls_bthreads = get_walls_bthreads(env.rows, env.cols, interior_locations=interior_walls)
    agent_bthreads = get_agent_bthreads(agent_orientation)
    
    # empty_state = EmptyEnv((map_size-2, map_size-2), (1,1), initial_orientation, rows, cols)

    
    bprogram = bp.BProgram(
                bthreads= map_bthreads + 
                pickup_goal_object_bthreads +
                walls_bthreads +
                agent_bthreads +
                door_bthreads  + 
                key_bthreads   +
                [objects_in_env([ObjectTypes.BOX.value, ObjectTypes.KEY.value])] +
                [terminate_when_picked_up(*pickup_goal_location)] +
                [agent_location_updater(env), agent_orientation_updater(env)]+
                [object_place_updater(env)]+
                [door_state_updater(env)] 
                ,
                event_selection_strategy=MinigridCustomeESS(),
                )
    
    return bprogram


def get_blocked_unlock_pickup_bp_program(env: BPMinigridBaseEnv):
    """
    Creates a BProgram for the Unlock environment.
    The environment must have the following attributes set:
    - key_location: The location of the key in the grid.
    - door_location: The location of the door in the grid.
    - goal_location: The location of the goal in the grid.  
    """

    assert env.key_location is not None, "Key location must be set in the environment: DoorKey"
    assert env.door_location is not None, "Door location must be set in the environment: DoorKey"
    assert env.agent_location is not None, "Agent location must be set in the environment: DoorKey"
    assert env.agent_direction is not None, "Agent direction must be set in the environment: DoorKey"

    key_location = env.key_location
    agent_location = env.agent_location
    agent_orientation = env.agent_direction
    door_location = env.door_location
    blocking_object_location = env.blocking_object_location
    pickup_goal_location = env.pickup_goal_object_location

    interior_walls = [(env.split_idx, y) for y in range(env.rows) if y != door_location[1]] # all walls except the door location

    door_bthreads = get_door_bthreads(door_location, agent_orientation)
    key_bthreads = get_key_bthreads(key_location, agent_orientation)
    blocking_object_bthreads = get_object_bthreads(blocking_object_location, agent_orientation, ObjectTypes.BALL.value)
    pickup_goal_object_bthreads = get_object_bthreads(pickup_goal_location, agent_orientation, ObjectTypes.BOX.value)
    map_bthreads = get_map_bthreads(env.rows, 
                                    env.cols, 
                                    objects_locations=env.objects_initial_locations, 
                                    locations_to_exclude=interior_walls + [door_location] ,
                                    start_location=agent_location)
    walls_bthreads = get_walls_bthreads(env.rows, env.cols, interior_locations=interior_walls)
    agent_bthreads = get_agent_bthreads(agent_orientation)
    
    # empty_state = EmptyEnv((map_size-2, map_size-2), (1,1), initial_orientation, rows, cols)

    
    bprogram = bp.BProgram(
                bthreads= map_bthreads + 
                blocking_object_bthreads +
                pickup_goal_object_bthreads +
                walls_bthreads +
                agent_bthreads +
                door_bthreads  + 
                key_bthreads   +
                [objects_in_env([ObjectTypes.BOX.value, ObjectTypes.BALL.value, ObjectTypes.KEY.value])] +
                [terminate_when_picked_up(*pickup_goal_location)] +
                [agent_location_updater(env), agent_orientation_updater(env)]+
                [object_place_updater(env)]+
                [door_state_updater(env)] 
                ,
                event_selection_strategy=MinigridCustomeESS(),
                )
    
    return bprogram



def get_empty_env_bprogram(env: BPMinigridBaseEnv):

    agent_location = env.agent_location
    agent_orientation = env.agent_direction
    goal_location = env.goal_location 

    walls_bthreads = get_walls_bthreads(env.rows, env.cols)
    agent_bthreads = get_agent_bthreads(agent_orientation)
    map_bthreads = get_map_bthreads(env.rows, env.cols, objects_locations=[], locations_to_exclude=[], start_location=agent_location, goal_location=goal_location)

    
    bprogram = bp.BProgram(
                bthreads= map_bthreads + 
                walls_bthreads + 
                agent_bthreads +
                [agent_location_updater(env), agent_orientation_updater(env)],
                event_selection_strategy=MinigridCustomeESS(),
                )
    
    return bprogram