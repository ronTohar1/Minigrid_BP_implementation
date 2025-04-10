import bppy as bp
from minigrid_implementation.minigrid_events import *
from minigrid_implementation.utilities import *

# Can rotate only 90 degrees
@bp.thread
def rotate_90_deg_only(initial_orientation):
    curr_orientation = initial_orientation
    while True:
        possible_orientations = get_allowed_orientations(curr_orientation)
        blocked_rotate_events = bp.EventSet(lambda e: e in rotate_event and e.data["orientation"] not in possible_orientations)
        e = yield bp.sync(block=blocked_rotate_events, waitFor=rotate_event, id="rotate_90_deg_only", state=BTHREAD_IGNORE_STATE)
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
