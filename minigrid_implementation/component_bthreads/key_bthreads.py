import bppy as bp
from minigrid_implementation.minigrid_events import *
from minigrid_implementation.utilities import *

# todo: Did not finish (did I really not finish anymore? i dont remember)
# A Key is an object that we can pick up. we can pick up only one object at a time
# so we just keep track of the current i,j and wether we dropped or picked up an object
# at that location
@bp.thread
def key(i,j):
    while True:
        yield bp.sync(block=bp.EventSetList([Move(i,j), Drop(i,j)]), waitFor=Pickup(i,j))
        e = yield bp.sync(waitFor=drop_event)
        i,j = e.data["i"], e.data["j"]

# allow drop and pickup alternatively only
@bp.thread
def key_drop_pickup_alternate():
    while True:
        yield bp.sync(block=drop_event, waitFor=pickup_event)
        yield bp.sync(block=pickup_event, waitFor=drop_event)

# allow pickup in key place only
@bp.thread
def key_pickup_only(i,j):
    def key_pickup_only_event_set(i,j):
        return  bp.EventSet(lambda e: (e in pickup_event) and not (e == Pickup(i,j)))
    while True:
        e = yield bp.sync(block=key_pickup_only_event_set(i,j), waitFor=drop_event)
        i,j = e.data["i"], e.data["j"]

# blocks pickup if we picked the key up
@bp.thread
def key_picked_up(i,j):
    while True:
        e = yield bp.sync(waitFor=Pickup(i,j))
        e = yield bp.sync(block=pickup_event, waitFor=drop_event)
        i,j = e.data["i"], e.data["j"]

# TODO: Fix it because of the new rotate event
# # bthread for allowing to pickup a key only if we are infront
# @bp.thread
# def key_pickup_if_infront(i,j, initial_orientation):
#     orientation = initial_orientation
#     door_location = [i,j]

#     e = yield bp.sync(waitFor=move_event) # initial move event

#     while True:
#         agent_location = [e.data["i"], e.data["j"]]
#         if e in rotate_event:
#             orientation = e.data["orientation"]
#         forward_location = get_forward_location(agent_location, orientation)
#         if forward_location == door_location:
#             e = yield bp.sync(waitFor=bp.EventSetList([move_event, rotate_event])) # no block as we are infront of key
#         else:
#             e = yield bp.sync(block=Pickup(i,j), waitFor=bp.EventSetList([move_event, rotate_event])) # not infront of key

        

