from typing import Tuple
import bppy as bp
from minigrid_implementation.minigrid_events import *
from minigrid_implementation.utilities import *


# allow drop and pickup alternatively only
@bp.thread
def object_drop_pickup_alternate(object_type: str):
    while True:
        yield bp.sync(block=drop_object_events(object_type), waitFor=pickup_object_events(object_type), state=0)
        yield bp.sync(block=pickup_object_events(object_type), waitFor=drop_object_events(object_type), state=1)
# allows picking up the object only at the specified location.
@bp.thread
def object_at(i,j, object_type:str):
    while True:
        yield bp.sync(block=bp.EventSet(lambda e: e in pickup_at_events(i,j) and e.data["object_type"] != object_type),
                      waitFor=bp.EventSetList([PickupObject(i,j,object_type)]), state=0)
        e = yield bp.sync(waitFor=bp.EventSetList([drop_object_events(object_type)]), state=1)
        i,j = e.data["i"], e.data["j"]

   

# bthread for allowing to pickup a key only if we are infront
# @bp.thread
# def object_pickup_if_infront(i,j, initial_orientation):
#     orientation = initial_orientation
#     object_location = [i,j]
#     agent_location = None

#     e = yield bp.sync(waitFor=move_event, state=0) # initial move event

#     while True:
#         forward_location, agent_location, orientation = updated_agent_location(e, agent_location, orientation)
#         # print("current location is infront of object", forward_location)
#         if all(forward_location == object_location):
#             e = yield bp.sync(waitFor=bp.EventSetList([move_event, rotate_event, pickup_at_events(*object_location)]), state=1) # no block as we are infront of key
#             if e in pickup_at_events(*object_location):
#                 object_type = e.data["object_type"]
#                 e = yield bp.sync(waitFor=drop_object_events(object_type), state=2) # we picked up the object
#                 object_location = [e.data["i"], e.data["j"]]
#         else:
#             e = yield bp.sync(block=pickup_at_events(*object_location), waitFor=bp.EventSetList([move_event, rotate_event]), state=3) 

def updated_agent_location(e, agent_location: Tuple[int, int], orientation: str) -> Tuple[int, int]:
    if e in move_event:
        agent_location = [e.data["i"], e.data["j"]]
    if e in rotate_event:
        orientation = e.data["orientation"]
    forward_location = get_forward_location(agent_location, orientation)
    return forward_location, agent_location, orientation


@bp.thread
def objects_in_env(object_types: List[str]):
    objects_not_in_env = [object_type.value for object_type in ObjectTypes if object_type.value not in object_types]
    objects_not_in_env = set(objects_not_in_env)  # Use a set for faster membership testing

    while True:
        yield bp.sync(block=bp.EventSet(lambda e: (e in pickup_event or e in drop_event) and e.data["object_type"] in objects_not_in_env), state=BTHREAD_IGNORE_STATE)