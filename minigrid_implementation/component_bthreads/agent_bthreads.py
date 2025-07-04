from typing import Tuple
import bppy as bp
from minigrid_implementation.minigrid_events import *
from minigrid_implementation.utilities import *

# Can rotate only 90 degrees
# @bp.thread
# def rotate_90_deg_only(initial_orientation):
#     curr_orientation = initial_orientation
#     while True:
#         possible_orientations = get_allowed_orientations(curr_orientation)
#         blocked_rotate_events = bp.EventSet(lambda e: e in rotate_event and e.data["orientation"] not in possible_orientations)
#         e = yield bp.sync(block=blocked_rotate_events, waitFor=rotate_event, state=BTHREAD_IGNORE_STATE)
#         curr_orientation = e.data["orientation"]


@bp.thread
def rotate_from_left(initial_orientation: Orientation):
    curr_orientation = initial_orientation
    horizontal_rotations_event_set = bp.EventSetList([Rotate(Orientation.LEFT), Rotate(Orientation.RIGHT)])
    while True:
        if curr_orientation == Orientation.LEFT:
            yield bp.sync(waitFor=rotate_event, block=horizontal_rotations_event_set, state=0)
        e = yield bp.sync(waitFor=Rotate(Orientation.LEFT), state=1)
        curr_orientation = e.data["orientation"]

@bp.thread
def rotate_from_right(initial_orientation: Orientation):
    curr_orientation = initial_orientation
    horizontal_rotations_event_set = bp.EventSetList([Rotate(Orientation.LEFT), Rotate(Orientation.RIGHT)])
    while True:
        if curr_orientation == Orientation.RIGHT:
            yield bp.sync(waitFor=rotate_event, block=horizontal_rotations_event_set, state=0)
        e = yield bp.sync(waitFor=Rotate(Orientation.RIGHT), state=1)
        curr_orientation = e.data["orientation"]

@bp.thread
def rotate_from_up(initial_orientation: Orientation):
    curr_orientation = initial_orientation
    vertical_rotations_event_set = bp.EventSetList([Rotate(Orientation.UP), Rotate(Orientation.DOWN)])
    while True:
        if curr_orientation == Orientation.UP:
            yield bp.sync(waitFor=rotate_event, block=vertical_rotations_event_set, state=0)
        e = yield bp.sync(waitFor=Rotate(Orientation.UP), state=1)
        curr_orientation = e.data["orientation"]

@bp.thread
def rotate_from_down(initial_orientation: Orientation):
    curr_orientation = initial_orientation
    vertical_rotations_event_set = bp.EventSetList([Rotate(Orientation.UP), Rotate(Orientation.DOWN)])
    while True:
        if curr_orientation == Orientation.DOWN:
            yield bp.sync(waitFor=rotate_event, block=vertical_rotations_event_set, state=0)
        e = yield bp.sync(waitFor=Rotate(Orientation.DOWN), state=1)
        curr_orientation = e.data["orientation"]


# allowed Move event to be forward only according to the orientation of the player
@bp.thread
def move_forward_only(initial_orientation):
    orientation = initial_orientation
    e = yield bp.sync(waitFor=move_event, state=BTHREAD_IGNORE_STATE) # starting move event
    location = [e.data["i"], e.data["j"]]

    while True:
        forward_loc = get_forward_location(location, orientation)
        not_forward_event_set = bp.EventSet(lambda e: (e in move_event) and not (e == Move(*forward_loc)))
        e = yield bp.sync(block=not_forward_event_set, waitFor=bp.EventSetList([move_event, rotate_event]), state=BTHREAD_IGNORE_STATE)
        
        if e in rotate_event:
            orientation = e.data["orientation"]
        if e in move_event:
            location = [e.data["i"], e.data["j"]]

# agent is able to drop and pick object alternately only
@bp.thread
def agent_pickup_drop_alternate():
    """
    B-thread that alternates between picking up and dropping objects.
    """
    while True:
        e = yield bp.sync(waitFor=pickup_event, block=drop_event, state=0)
        yield bp.sync(waitFor=drop_event, block=pickup_event, state=1)

@bp.thread
def agent_pickup_drop_infront_only(initial_orientation: Orientation):
    """
    B-thread that alternates between picking up and dropping objects.
    """
    agent_location = None
    orientation = initial_orientation
    e = yield bp.sync(waitFor=move_event, state=BTHREAD_IGNORE_STATE) # starting move event
    while True:
        forward_location, agent_location, orientation = updated_agent_location(e, agent_location, orientation)
        e = yield bp.sync(waitFor=bp.EventSetList([move_event, rotate_event]), 
                          block=bp.EventSet(lambda e: (e in drop_event or e in pickup_event) and not all(forward_location == (e.data["i"], e.data["j"]))), state=BTHREAD_IGNORE_STATE)



def updated_agent_location(e, agent_location: Tuple[int, int], orientation: str) -> Tuple[int, int]:
    if e in move_event:
        agent_location = [e.data["i"], e.data["j"]]
    if e in rotate_event:
        orientation = e.data["orientation"]
    forward_location = get_forward_location(agent_location, orientation)
    return forward_location, agent_location, orientation