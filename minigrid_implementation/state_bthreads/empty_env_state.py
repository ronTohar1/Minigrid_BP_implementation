import bppy as bp
from minigrid_implementation.minigrid_events import *
from minigrid_implementation.utilities import *
from minigrid_implementation.minigrid_constants import *
from minigrid.core.grid import Grid
from minigrid.core.world_object import Goal
from gymnasium.spaces import Box, Discrete

class EmptyEnv:
    def __init__(self, rows=5, cols=5, goal_location: tuple = None, agent_location:tuple = None, initial_direction: Orientation = Orientation.RIGHT) -> None:
        self.goal_location = goal_location if goal_location else (rows-2, cols-2)
        

        self.agent_location = agent_location if agent_location else (1, 1)
        self.agent_direction = initial_direction

        self.agent_initial_location = agent_location
        self.agent_initial_direction = initial_direction
        
        self.rows = rows
        self.cols = cols

        self.observation_space = Box(0, 255, (cols,rows,3), dtype=np.uint8)
        self.action_space = Discrete(3) # left, right, forward

        self.grid : Grid = self.initialize_grid()

    def reset(self):
        self.agent_location = self.agent_initial_location
        self.agent_direction = self.agent_initial_direction
        self.grid : Grid = self.initialize_grid()

    def initialize_grid(self):
        grid = Grid(self.cols, self.rows)
        grid.wall_rect(0,0,self.cols, self.rows)
        grid.set(*self.goal_location, Goal())
        return grid
    
    def _update_agent_location(self, x, y):
        self.agent_location = np.array((x, y))
    
    def _update_agent_direction(self, new_direction:Orientation):
        self.agent_direction = new_direction

    def get_env_state(self):
        state = self.grid.encode()
        x,y = self.agent_location
        state[x,y] = AGENT_STATE
        return state
    
    def render(self):
        print(self.agent_location)
        return self.grid.render(TILE_PIXELS, self.agent_location, DIR_TO_INT[self.agent_direction])



@bp.thread
def agent_state(env_state: EmptyEnv):
    current_location = env_state.agent_location
    while True:
        e = bp.sync(waitFor=move_event)
        new_location = np.array((e.data["i"], e.data["j"]))
        env_state.update_state(*current_location, EMPTY_TILE_STATE)
        env_state.update_state(new_location, AGENT_STATE)

@bp.thread
def get_goal_state(i,j):
    pass


@bp.thread
def get_goal_state(i,j):
    pass

