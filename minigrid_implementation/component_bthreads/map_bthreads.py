import bppy as bp
from minigrid_implementation.minigrid_events import *
from minigrid_implementation.utilities import *

# b-thread representing wall locations, blocking moves to this wall
@bp.thread
def wall(i, j):  # block moves to this wall
    yield bp.sync(block=[Move(i, j), Drop(i,j)])


# b-thread for the start of the environment run, triggering the initial location of the agent
@bp.thread
def start(i,j):
    yield bp.sync(request=Move(i,j), block=bp.AllExcept(Move(i,j)))

# b-thread representing the goal of the environment, providing a terminal state with reward 1
@bp.thread
def goal(i,j):
    steps = 0
    e = yield bp.sync(waitFor=agent_actions_event_set) # initial move event - not counted
    e = yield bp.sync(waitFor=agent_actions_event_set)
    while e != Move(i,j):
        steps+=1
        e = yield bp.sync(waitFor=agent_actions_event_set)
    steps += 1
    yield bp.sync(block=bp.All(), terminated=True, truncated=False)  # reached goal - terminate the program with a reward

# bthread for limiting the number of steps in the environment
# TODO: What to do here If I cant make a steps limiter because we only get valid actions
# I can make External event for the action itself and then change it into a regular event for super step 
# or soemthing like that. This would be cumbersome but it would work. Need to talk to the team about this.
@bp.thread
def limit_num_steps():
    steps = 0
    while steps < MAX_STEPS:
        yield bp.sync(waitFor=agent_actions_event_set)  # reached goal - terminate the program with a reward of 1
        steps+=1
    yield bp.sync(block=bp.All(), truncated=True)

# TODO: fix the bug here - if the number of rows and columns is different
# then there is a bug in the walls because we say i is rows and j columns and it is really x and y not i and j.
def get_walls_bthreads(rows, cols, interior_locations=[]):
    if rows != cols:
        raise Exception("Rows and columns should be the same for now")
    walls =  [wall(i, j) for (i, j) in interior_locations] 
    walls += [wall(0, j) for j in range(cols)] 
    walls += [wall(rows-1, j) for j in range(cols)] 
    walls += [wall(i, 0) for i in range(rows)] 
    walls += [wall(i, cols-1) for i in range(rows)]
    return walls