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
    e = yield bp.sync(waitFor=agent_actions_event_set)
    while e != Move(i,j):
        steps+=1
        e = yield bp.sync(waitFor=agent_actions_event_set)
    
    print("Finished with reward ", 1 - 0.9 * ((steps+1) / MAX_STEPS))
    yield bp.sync(block=bp.All(), localReward= 1 - 0.9 * ((steps+1) / MAX_STEPS))  # reached goal - terminate the program with a reward

# bthread for limiting the number of steps in the environment
@bp.thread
def limit_steps():
    steps = 0
    while steps < MAX_STEPS:
        yield bp.sync(waitFor=agent_actions_event_set)  # reached goal - terminate the program with a reward of 1
        steps+=1
    yield bp.sync(block=bp.All(), localReward=0)