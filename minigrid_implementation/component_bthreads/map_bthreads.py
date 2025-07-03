import bppy as bp
from minigrid_implementation.minigrid_events import *
from minigrid_implementation.utilities import *

# b-thread representing wall locations, blocking moves to this wall
@bp.thread
def wall(i, j):  # block moves to this wall
    yield bp.sync(block=bp.EventSetList([Move(i, j), 
                                         drop_at_events(i,j), 
                                         pickup_at_events(i,j)]), 
                  state=BTHREAD_IGNORE_STATE)

# b-thread for the start of the environment run, triggering the initial location of the agent
@bp.thread
def start(i,j):
    yield bp.sync(request=Move(i,j), block=bp.AllExcept(Move(i,j)), state=BTHREAD_IGNORE_STATE)

# b-thread representing the goal of the environment, providing a terminal state with reward 1
@bp.thread
def goal(i,j):
    yield bp.sync(waitFor=Move(i,j), block=drop_at_events(i,j), state=0)
    yield bp.sync(block=bp.All(), terminated=True, truncated=False, state=1)  # reached goal - terminate the program with a reward

# b-thread for terminating when door is open
@bp.thread
def terminate_when_door_open(i,j):
    yield bp.sync(waitFor=Open(i,j), state=0)
    yield bp.sync(block=bp.All(), terminated=True, truncated=False, state=1 )  # door is open - terminate the program with a reward

@bp.thread
def terminate_when_picked_up(i,j):
    yield bp.sync(waitFor=pickup_at_events(i,j), state=0)
    yield bp.sync(block=bp.All(), terminated=True, truncated=False, state=1 )  # door is open - terminate the program with a reward

# Iterates cell state -
# 0 - cell is free
# 1 - cell contains an object
# 2 - cell contains an agent
@bp.thread
def cell(i,j, has_object_initially: bool = False):
    if has_object_initially:
        e = yield bp.sync(waitFor=pickup_at_events(i,j), block=bp.EventSetList([Move(i,j), drop_at_events(i,j)]), state=1)
    while True:
        # cell is free
        e = yield bp.sync(waitFor=bp.EventSetList([Move(i,j), drop_at_events(i,j)]),
                          block=pickup_at_events(i,j), state=0)
        if e in drop_event: # cell contains an object
            e = yield bp.sync(waitFor=pickup_at_events(i,j), block=bp.EventSetList([Move(i,j), drop_at_events(i,j)]), state=1)
        elif e in move_event: # cell contains an agent
            e = yield bp.sync(block=bp.EventSetList([drop_at_events(i,j), pickup_at_events(i,j)]), waitFor=move_event, state=2)



@bp.thread
def cell_object(i,j, has_object_initially: bool = False):
    has_object = has_object_initially
    while True:
        # cell is free
        if has_object:
            e = yield bp.sync(waitFor=pickup_at_events(i,j), 
                              block=bp.EventSetList([Move(i,j), drop_at_events(i,j)]), 
                              state=1)
        e = yield bp.sync(waitFor=drop_at_events(i,j),
                          block=pickup_at_events(i,j),
                          state=0)
        has_object = True

@bp.thread
def cell_agent(i,j):
    while True:
        e = yield bp.sync(waitFor=Move(i,j),
                          block=pickup_at_events(i,j), 
                          state=0)
        e = yield bp.sync(block=bp.EventSetList([drop_at_events(i,j), pickup_at_events(i,j)]), 
                          waitFor=move_event, 
                          state=1)

