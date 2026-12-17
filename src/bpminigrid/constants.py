# Enumeration of possible actions
from __future__ import annotations

from enum import IntEnum
import numpy as np


# class Actions(IntEnum):
#     # Turn left, turn right, move forward
#     left = 0
#     right = 1
#     forward = 2
#     # Pick up an object
#     pickup = 3
#     # Drop an object
#     drop = 4
#     # Toggle/activate an object
#     toggle = 5

#     # Done completing task
#     done = 6

TILE_PIXELS = 32

# Map of color names to RGB values
COLORS = {
    "red": np.array([255, 0, 0]),
    "green": np.array([0, 255, 0]),
    "blue": np.array([0, 0, 255]),
    "purple": np.array([112, 39, 195]),
    "yellow": np.array([255, 255, 0]),
    "grey": np.array([100, 100, 100]),
}

COLOR_NAMES = sorted(list(COLORS.keys()))

# Used to map colors to integers
COLOR_TO_IDX = {"red": 0, "green": 1, "blue": 2, "purple": 3, "yellow": 4, "grey": 5}

IDX_TO_COLOR = dict(zip(COLOR_TO_IDX.values(), COLOR_TO_IDX.keys()))

# Map of object type to integers
OBJECT_TO_IDX = {
    "unseen": 0,
    "empty": 1,
    "wall": 2,
    "floor": 3,
    "door": 4,
    "key": 5,
    "ball": 6,
    "box": 7,
    "goal": 8,
    "lava": 9,
    "agent": 10,
}

IDX_TO_OBJECT = dict(zip(OBJECT_TO_IDX.values(), OBJECT_TO_IDX.keys()))

# Map of state names to integers
STATE_TO_IDX = {
    "open": 0,
    "closed": 1,
    "locked": 2,
}


EMPTY_TILE_STATE = (OBJECT_TO_IDX["empty"], 0, 0)
AGENT_STATE = (OBJECT_TO_IDX["agent"], COLOR_TO_IDX["red"], 0) # agent inedx, agent color, agent state


