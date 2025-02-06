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
    
    print("calculated steps to goal", steps)
    print("The reward is", 1 - 0.9 * ((steps+1) / MAX_STEPS))
    yield bp.sync(block=bp.All(), localReward= 1 - 0.9 * ((steps+1) / MAX_STEPS), terminated=True)  # reached goal - terminate the program with a reward

# bthread for limiting the number of steps in the environment
@bp.thread
def limit_num_steps():
    steps = 0
    while steps < MAX_STEPS:
        yield bp.sync(waitFor=agent_actions_event_set)  # reached goal - terminate the program with a reward of 1
        steps+=1
    yield bp.sync(block=bp.All(), localReward=0, truncated=True)

# TODO: fix the bug here - if the number of rows and columns is different
# then there is a bug in the walls because we say i is rows and j columns and it is really x and y not i and j.
def get_walls_bthreads(rows, cols, interior_locations=[]):
    walls =  [wall(i, j) for (i, j) in interior_locations] 
    walls += [wall(0, j) for j in range(cols)] 
    walls += [wall(rows-1, j) for j in range(cols)] 
    walls += [wall(i, 0) for i in range(rows)] 
    walls += [wall(i, cols-1) for i in range(rows)]
    return walls