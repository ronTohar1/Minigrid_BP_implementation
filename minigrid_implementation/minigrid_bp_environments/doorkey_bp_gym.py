import bppy as bp
from bppy.gym import *
import numpy as np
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
                   door(*door_loc), 
                  door_at(*door_loc), 
                  door_alternate_open_close(*door_loc), 
                  door_open_if_infront(*door_loc, initial_orientation),
                  door_open_with_key(*door_loc)
                ]

def get_doorkey_environment(size=6):
    rows = 6
    cols = 6

    bp.BProgram(bthreads=
                        [start(0,0), ] +
                                    door_bthread +
                                    key_bthread + 
                                    map_bthread +
                                    # additional_bthreads +
                                    [goal(i,j) for (i, j) in goals_location] +
                                    [wall(i, j) for (i, j) in walls_extra_locations] +
                                    [wall(-1, j) for j in range(COLS)] +
                                    [wall(ROWS, j) for j in range(COLS)] +
                                    [wall(i, -1) for i in range(ROWS)] +
                                    [wall(i, COLS) for i in range(ROWS)],
                        #    event_selection_strategy=bp.SimpleEventSelectionStrategy(),
                        event_selection_strategy=bp.PriorityBasedEventSelectionStrategy(),
                        listener=bp.PrintBProgramRunnerListener())
