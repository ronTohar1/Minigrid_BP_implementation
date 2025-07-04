from enum import Enum
from typing import List, Union
import bppy as bp
from minigrid_implementation.utilities import ACTIONS, ACTIONS_INDICES, get_forward_location, Orientation

# defining the internal events for the environment
move_event = bp.EventSet(lambda e: e.name.startswith("Move"))
open_event = bp.EventSet(lambda e: e.name.startswith("Open"))
rotate_event = bp.EventSet(lambda e: e.name.startswith("Rotate"))
close_event = bp.EventSet(lambda e: e.name.startswith("Close"))
pickup_event = bp.EventSet(lambda e: e.name.startswith("PickupObject"))
drop_event = bp.EventSet(lambda e: e.name.startswith("DropObject"))
done_event = bp.EventSet(lambda e: e.name.startswith("Done"))

drop_at_events = lambda i, j: bp.EventSet(lambda e: e.name.startswith("DropObject") and e.data["i"] == i and e.data["j"] == j)
pickup_at_events = lambda i, j: bp.EventSet(lambda e: e.name.startswith("PickupObject") and e.data["i"] == i and e.data["j"] == j)

pickup_object_events = lambda object_type: bp.EventSet(lambda e: e.name.startswith("PickupObject") and e.data["object_type"] == object_type)
drop_object_events = lambda object_type: bp.EventSet(lambda e: e.name.startswith("DropObject") and e.data["object_type"] == object_type)

agent_actions_event_set = bp.EventSetList([move_event,
                                           open_event,
                                           rotate_event,
                                           close_event,
                                           pickup_event,
                                           drop_event,
                                           done_event])

# make enum class for object types
class ObjectTypes(Enum):
    BALL = "ball"
    BOX = "box"
    KEY = "key"
    
# i,j is not really row,col but rather x,y style. 
# This happened because sadly I discovered that minigrid use x,y and didn't have the will power to change it everywhere.
class Open(bp.BEvent):
    def __init__(self, i, j):
        super().__init__("Open", {"i": i, "j": j})

class Close(bp.BEvent):
    def __init__(self, i, j):
        super().__init__("Close", {"i": i, "j": j})

class Move(bp.BEvent):
    def __init__(self, i, j):
        super().__init__("Move", {"i": i, "j": j})

class Rotate(bp.BEvent):
    def __init__(self, orientation: Orientation):
        super().__init__("Rotate", {"orientation": orientation})

class PickupObject(bp.BEvent):
    def __init__(self, i, j, object_type: str):
        super().__init__("PickupObject", {"i": i, "j": j, "object_type": object_type})

class DropObject(bp.BEvent):
    def __init__(self, i, j, object_type: str):
        super().__init__("DropObject", {"i": i, "j": j, "object_type": object_type})


class Done(bp.BEvent):
    def __init__(self):
        super().__init__("Done")

class ExternalEvent(bp.BEvent):
    pass



orientations_ordered = [Orientation.UP, Orientation.RIGHT, Orientation.DOWN, Orientation.LEFT]
def convert_action_to_bevent(action: int, current_location, current_orientation: Orientation) -> Union[bp.BEvent, List[bp.BEvent]]:
    """ Converts an action index to a BP event.
    """
    if action not in ACTIONS_INDICES:
        raise Exception("Unknown action", action)

    forward_location = get_forward_location(current_location, current_orientation)

    if ACTIONS_INDICES[action] == "forward":
        return Move(*forward_location)
    
    elif ACTIONS_INDICES[action] == "left":
        curr_index = orientations_ordered.index(current_orientation)
        new_orientation = orientations_ordered[(curr_index-1) % len(orientations_ordered)]
        return Rotate(new_orientation)
    elif ACTIONS_INDICES[action] == "right":
        curr_index = orientations_ordered.index(current_orientation)
        new_orientation = orientations_ordered[(curr_index+1) % len(orientations_ordered)]
        return Rotate(new_orientation)
    
    elif ACTIONS_INDICES[action] == "pickup":
        return [PickupObject(forward_location[0], forward_location[1], object_type.value) for object_type in ObjectTypes]
    elif ACTIONS_INDICES[action] == "drop":
        return [DropObject(forward_location[0], forward_location[1], object_type.value) for object_type in ObjectTypes]
    
    elif ACTIONS_INDICES[action] == "toggle":
        return [Open(*forward_location), Close(*forward_location)] + [PickupObject(forward_location[0], forward_location[1], ObjectTypes.BOX.value)]
    
    elif ACTIONS_INDICES[action] == "done":
        return Done()
    else:
        raise Exception("wtf?")
