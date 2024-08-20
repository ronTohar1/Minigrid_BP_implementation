import bppy as bp

# defining the internal events for the environment
move_event = bp.EventSet(lambda e: e.name.startswith("Move"))
open_event = bp.EventSet(lambda e: e.name.startswith("Open"))
rotate_event = bp.EventSet(lambda e: e.name.startswith("Rotate"))
close_event = bp.EventSet(lambda e: e.name.startswith("Close"))
pickup_event = bp.EventSet(lambda e: e.name.startswith("Pickup"))
drop_event = bp.EventSet(lambda e: e.name.startswith("Drop"))

agent_actions_event_set = bp.EventSetList([move_event,
                                           open_event,
                                           rotate_event,
                                           close_event,
                                           pickup_event,
                                           drop_event,])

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
    def __init__(self, i, j, orientation):
        super().__init__("Rotate", {"i": i, "j": j, "orientation": orientation})

class Pickup(bp.BEvent):
    def __init__(self, i, j):
        super().__init__("Pickup", {"i": i, "j": j})

class Drop(bp.BEvent):
    def __init__(self, i, j):
        super().__init__("Drop", {"i": i, "j": j})

class ExternalEvent(bp.BEvent):
    pass