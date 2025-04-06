import bppy as bp
from minigrid_implementation.minigrid_events import *
from minigrid_implementation.utilities import *

# bthread describing a door - blocks objects like a wall untill opened
@bp.thread
def door(i,j):
    while True:
        yield bp.sync(block=bp.EventSetList([Move(i, j), Drop(i,j)]), waitFor=Open(i,j)) 
        yield bp.sync(waitFor=Close(i,j), block=bp.EventSetList([Drop(i,j)]))

# bthread for allowing open and closing of a door only at the actual door location
@bp.thread
def door_at(i, j):
    open_door_at_other_locations_event_set = bp.EventSet(lambda e: (e in open_event) and not (e == Open(i,j)))
    close_door_at_other_locations_event_set = bp.EventSet(lambda e: (e in close_event) and not (e == Close(i,j)))
    yield bp.sync(block=bp.EventSetList([open_door_at_other_locations_event_set, 
                                         close_door_at_other_locations_event_set]))

# TODO: Fix it because of the new rotate event
# # bthread for allowing opening a door only if we are facing it directly
@bp.thread
def door_open_if_infront(i,j,initial_orientation):
    orientation = initial_orientation
    door_location = [i,j]
    e = yield bp.sync(waitFor=move_event) # initial move event

    while True:
        if e in move_event:
            agent_location = [e.data["i"], e.data["j"]]
        if e in rotate_event:
            orientation = e.data["orientation"]

        forward_location = get_forward_location(agent_location, orientation)
        if all(forward_location == door_location):
            e = yield bp.sync(waitFor=bp.EventSetList([move_event, rotate_event])) # no block as we are infront of door
        else:
            e = yield bp.sync(block=bp.EventSetList([Open(*door_location), Close(*door_location)]),
                                waitFor=bp.EventSetList([move_event, rotate_event])) # not infront of door


# bthread enforcing the need of a key to open a door
# after unlocking the door for the first time, the door can be opened without a key
@bp.thread
def door_open_with_key(i, j):
    while True:
        yield bp.sync(block=Open(i, j), waitFor=pickup_event)  
        e = yield bp.sync(waitFor=bp.EventSetList([drop_event, Open(i, j)]))
        if e == Open(i, j):
            return
        

# bthread for opening and closing a door alternation
@bp.thread
def door_alternate_open_close(i, j):
    while True:
        yield bp.sync(block=Close(i, j), waitFor=Open(i,j))  
        yield bp.sync(block=Open(i,j), waitFor=Close(i,j))
