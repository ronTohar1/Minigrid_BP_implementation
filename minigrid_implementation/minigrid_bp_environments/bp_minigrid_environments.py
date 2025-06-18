from minigrid_implementation.minigrid_bp_environments.bp_minigrid_base_env import BPMinigridBaseEnv
from minigrid_implementation.minigrid_bp_environments.utils import get_doorkey_bp_program, get_unlock_bp_program, get_empty_env_bprogram, get_blocked_unlock_pickup_bp_program, get_unlock_pickup_bp_program

class DoorKeyBPEnv(BPMinigridBaseEnv):
    """
    A simple environment with a door, key and a goal.
    The agent must pick up the key and use it to open the door, and reach the goal.
    """
    def __init__(self, size=6, max_steps=500, use_bthreads_state: bool=False):
        super().__init__(rows=size, 
                         cols=size,
                         get_bthreads_func=get_doorkey_bp_program,
                         has_door=True,
                         has_goal=True,
                         has_door_blocking_object=False,
                         split_idx_middle=False,
                         max_steps=max_steps,
                         use_bthreads_state=use_bthreads_state)
        
class UnlockBPEnv(BPMinigridBaseEnv):
    """
    A simple environment with a door and a key.
    The agent must pick up the key and use it to open the door.
    """
    def __init__(self, max_steps=500, use_bthreads_state: bool=False):
        super().__init__(rows=6, 
                         cols=11,
                         get_bthreads_func=get_unlock_bp_program,
                         has_door=True,
                         has_goal=False,
                         has_door_blocking_object=False,
                         split_idx_middle=True,
                         max_steps=max_steps,
                         use_bthreads_state=use_bthreads_state)
        
class EmptyBPEnv(BPMinigridBaseEnv):
    def __init__(self, size=6, max_steps=500, use_bthreads_state: bool=False):
        super().__init__(rows=size, 
                         cols=size,
                         get_bthreads_func=get_empty_env_bprogram,  # No BProgram for empty environment
                         has_door=False,
                         has_goal=True,
                         has_door_blocking_object=False,
                         split_idx_middle=False,
                         max_steps=max_steps,
                         use_bthreads_state=use_bthreads_state)
        

class BlockedUnlockPickupBPEnv(BPMinigridBaseEnv):
    """
    A simple environment with a door and a key.
    The agent must pick up the key and use it to open the door.
    """
    def __init__(self, max_steps=500, use_bthreads_state: bool=False):
        super().__init__(rows=6, 
                         cols=11,
                         get_bthreads_func=get_blocked_unlock_pickup_bp_program,
                         has_door=True,
                         has_goal=False,
                         has_door_blocking_object=True,
                         has_pickup_goal=True,
                         split_idx_middle=True,
                         max_steps=max_steps,
                         use_bthreads_state=use_bthreads_state)
        
class UnlockPickupBPEnv(BPMinigridBaseEnv):
    """
    A simple environment with a door and a key.
    The agent must pick up the key and use it to open the door.
    """
    def __init__(self, max_steps=500, use_bthreads_state: bool=False):
        super().__init__(rows=6, 
                         cols=11,
                         get_bthreads_func=get_unlock_pickup_bp_program,
                         has_door=True,
                         has_goal=False,
                         has_door_blocking_object=False,
                         has_pickup_goal=True,
                         split_idx_middle=True,
                         max_steps=max_steps,
                         use_bthreads_state=use_bthreads_state)
        