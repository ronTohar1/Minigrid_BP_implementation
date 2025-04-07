import bppy as bp
from minigrid_implementation.minigrid_events import *
from minigrid_implementation.utilities import *

# b-thread representing wall locations, blocking moves to this wall
@bp.thread
def wall(i, j):  # block moves to this wall
    yield bp.sync(block=bp.EventSetList([Move(i, j), Drop(i,j)]), state=BTHREAD_IGNORE_STATE)

@bp.thread
def nada():
    yield bp.sync(waitFor=bp.All(), state=5)
    yield bp.sync(waitFor=bp.All(), state=5)
    yield bp.sync(waitFor=bp.All(), state=5)

# b-thread for the start of the environment run, triggering the initial location of the agent
@bp.thread
def start(i,j):
    yield bp.sync(request=Move(i,j), block=bp.AllExcept(Move(i,j)))

# b-thread representing the goal of the environment, providing a terminal state with reward 1
@bp.thread
def goal(i,j):
    yield bp.sync(waitFor=Move(i,j), block=Drop(i,j))
    yield bp.sync(block=bp.All(), terminated=True, truncated=False)  # reached goal - terminate the program with a reward

# bthread for limiting the number of steps in the environment
# TODO: What to do here If I cant make a steps limiter because we only get valid actions
# I can make External event for the action itself and then change it into a regular event for super step 
# or soemthing like that. This would be cumbersome but it would work. Need to talk to the team about this.
# @bp.thread
# def limit_num_steps(max_steps:int):
#     steps = 0
#     yield bp.sync(waitFor=move_event) # starting move event - not counted
#     while steps < max_steps:
#         yield bp.sync(waitFor=agent_actions_event_set)  # reached goal - terminate the program with a reward of 1
#         steps+=1
#     yield bp.sync(block=bp.All(), truncated=True, terminated=False)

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