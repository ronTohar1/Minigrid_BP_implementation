from typing import Tuple
import bppy as bp
from minigrid_implementation.minigrid_events import *
from minigrid_implementation.utilities import *


# allow drop and pickup alternatively only
@bp.thread
def object_drop_pickup_alternate(object_type: str):
    e = yield bp.sync(waitFor=drop_object_events(object_type), state=0) # initial drop event
    while True:
        yield bp.sync(block=drop_object_events(object_type), waitFor=pickup_object_events(object_type), state=1)
        yield bp.sync(block=bp.EventSetList([pickup_object_events(object_type), 
                                             bp.EventSet(lambda e: e in drop_event and e.data["object_type"] != object_type)]),
                      waitFor=drop_object_events(object_type), state=2)

# allows picking up the object only at the specified location.
@bp.thread
def object_at(i,j, object_type:str):
    e = yield bp.sync(request=DropObject(i,j, object_type), state=0)
    while True:
        yield bp.sync(block=bp.EventSet(lambda e: e in pickup_at_events(i,j) and e.data["object_type"] != object_type),
                      waitFor=bp.EventSetList([PickupObject(i,j,object_type)]), state=1)
        e = yield bp.sync(waitFor=bp.EventSetList([drop_object_events(object_type)]), state=2)
        i,j = e.data["i"], e.data["j"]
        

# bthread for allowing to pickup a key only if we are infront
@bp.thread
def object_pickup_if_infront(i,j, initial_orientation):
    orientation = initial_orientation
    object_location = [i,j]

    e = yield bp.sync(waitFor=move_event, state=0) # initial move event

    while True:
        if e in move_event:
            agent_location = [e.data["i"], e.data["j"]]
        if e in rotate_event:
            orientation = e.data["orientation"]
        forward_location = get_forward_location(agent_location, orientation)
        if all(forward_location == object_location):
            e = yield bp.sync(waitFor=bp.EventSetList([move_event, rotate_event]), state=1) # no block as we are infront of key
        else:
            e = yield bp.sync(block=pickup_at_events(i,j), waitFor=bp.EventSetList([move_event, rotate_event]), state=2) # not infront of key