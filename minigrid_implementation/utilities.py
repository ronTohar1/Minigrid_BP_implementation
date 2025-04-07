import numpy as np
MAX_STEPS = 200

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

ACTIONS_INDICES = {
        0: 'left',
        1: 'right',
        2: 'forward',
        3: 'pickup',
        4: 'drop',
		5: "toggle",
		6: "done",
}

ACTIONS = {
	"left": 0,
	"right": 1,
	"forward": 2,
	"pickup": 3,
	"drop": 4,
	"toggle": 5,
	"done": 6 # Should I include this action?
}

class Orientation:
    RIGHT = "right"
    LEFT = "left"
    DOWN = "down"
    UP = "up"

# Here I decide that it is x,y style and not really i,j style locations
DIR_TO_VEC = {
    Orientation.RIGHT: np.array([1,0]),
    Orientation.LEFT: np.array([-1,0]),
    Orientation.DOWN: np.array([0,1]),
    Orientation.UP: np.array([0,-1]),
}

# This is for the minigrid grid object - expects integer for agent direction
INT_TO_DIR = {
    0 : Orientation.RIGHT,
    1 : Orientation.DOWN,
    2 : Orientation.LEFT,
    3 : Orientation.UP
}

DIR_TO_INT = dict(zip(INT_TO_DIR.values(), INT_TO_DIR.keys()))

BTHREAD_FINISHED_STATE = -1
BTHREAD_IGNORE_STATE = -2

class EnvironmentNames:
    empty5x5 = "MiniGrid-Empty-5x5-v0"
    empty6x6 = "MiniGrid-Empty-6x6-v0"
    empty8x8 = "MiniGrid-Empty-8x8-v0"


def get_forward_location(current_location, orientation):
    return current_location + DIR_TO_VEC[orientation]


def get_allowed_orientations(current_orientation):
    if current_orientation == Orientation.UP or current_orientation == Orientation.DOWN:
        return [Orientation.LEFT, Orientation.RIGHT]
    else:
        return [Orientation.UP, Orientation.DOWN]

class Point:
    def __init__(self, i, j) -> None:
        self.i = i
        self.j = j

    def _assert_type(self, other):
        if type(other) != Point:
            raise TypeError("wrong type operation with Point: ",type(other))
    
    def __eq__(self, other: object) -> bool:
        if type(other) != Point:
            if type(other) == list or type(other) == tuple:
                return len(other) == 2 and other[0] == self.i and other[1] == self.j
            else:
                raise TypeError("Cannot compare point with ", type(other))
        return self.i == other.i and self.j == other.j
    
    def __add__(self, o):
        self._assert_type(o)
        return Point(self.i + o.i, self.j + o.j)
    
    def __neg__(self, o):
        self._assert_type(o)
        return Point(self.i - o.i, self.j - o.j)
    
    def __str__(self):
        return "(" + str(self.i) + str(self.j) + ")"
    