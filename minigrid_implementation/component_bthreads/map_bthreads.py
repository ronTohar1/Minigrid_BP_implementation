import bppy as bp
from minigrid_implementation.minigrid_events import *
from minigrid_implementation.utilities import *

# b-thread representing wall locations, blocking moves to this wall
@bp.thread
def wall(i, j):  # block moves to this wall
    yield bp.sync(block=bp.EventSetList([Move(i, j), Drop(i,j)]), state=BTHREAD_IGNORE_STATE)


# b-thread for the start of the environment run, triggering the initial location of the agent
@bp.thread
def start(i,j):
    yield bp.sync(request=Move(i,j), block=bp.AllExcept(Move(i,j)), state=BTHREAD_IGNORE_STATE)

# b-thread representing the goal of the environment, providing a terminal state with reward 1
@bp.thread
def goal(i,j):
    yield bp.sync(waitFor=Move(i,j), block=Drop(i,j), state=0)
    yield bp.sync(block=bp.All(), terminated=True, truncated=False, state=1)  # reached goal - terminate the program with a reward

# b-thread for terminating when door is open
@bp.thread
def terminate_when_door_open(i,j):
    e = yield bp.sync(waitFor=Open(i,j), state=BTHREAD_IGNORE_STATE)
    yield bp.sync(block=bp.All(), terminated=True, truncated=False, state=BTHREAD_IGNORE_STATE )  # door is open - terminate the program with a reward

# def get_walls_bthreads(rows, cols, interior_locations=None):
#     if rows != cols:
#         raise Exception("Rows and columns should be the same for now")
#     height, width = rows, cols
#     if interior_locations is None:
#         interior_locations = []
#     walls =  [wall(x,y) for (x,y) in interior_locations] 
#     walls += [wall(x, 0) for x in range(width)] 
#     walls += [wall(x, height-1) for x in range(width)] 
#     walls += [wall(0, y) for y in range(height)] 
#     walls += [wall(width-1, y) for y in range(height)]
#     return walls

# def get_map_bthreads(rows, cols, goal_location, start_location, interior_locations=None):
#     if rows != cols:
#         raise Exception("Rows and columns should be the same for now")
#     walls = get_walls_bthreads(rows, cols, interior_locations)
#     return walls + [goal(*goal_location), start(*start_location)]