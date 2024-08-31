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
        0: 'Turn Left',
        1: 'Turn Right',
        2: 'Forward',
        3: 'Pickup',
        4: 'Drop',
		5: "Toggle",
		6: "Done",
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

ORIENTATION_POS = {
    Orientation.RIGHT: [0,1],
    Orientation.LEFT: [0,-1],
    Orientation.DOWN: [1,0],
    Orientation.UP: [-1,0],
}



# defining the agent actions



def get_forward_location(current_location, orientation):
    return [a+b for a,b in zip(list(current_location), ORIENTATION_POS[orientation])]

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
    
print(Point(0,1) + Point(0,3))
