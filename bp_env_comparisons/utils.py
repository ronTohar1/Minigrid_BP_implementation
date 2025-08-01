from time import time
from typing import List, Tuple
from matplotlib import pyplot as plt
import numpy as np
from tqdm import tqdm

from minigrid_implementation.minigrid_bp_environments.bp_minigrid_base_env import BPMinigridBaseEnv, MapArguments
from minigrid_implementation.utilities import ACTIONS_INDICES, INT_TO_DIR
from minigrid.minigrid_env import MiniGridEnv

import IPython
from IPython.display import clear_output

def measure_time_for_steps(env, num_steps=5000):
    terminated, truncated = False, False
    start_time = time()
    for i in tqdm(range(num_steps)):
        if terminated or truncated:
            terminated, truncated = False, False
            env.reset()
        # action = np.random.randint(0,6)
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

    time_took = time() - start_time
    return time_took

def compare_envs_times(env1, env2, num_steps=5000):
    time1 = measure_time_for_steps(env1, num_steps)
    time2 = measure_time_for_steps(env2, num_steps)
    print(f"Time taken for {num_steps} steps in env1: {time1:.2f} seconds")
    print(f"Time taken for {num_steps} steps in env2: {time2:.2f} seconds")
    print(f"Speedup: {time1/time2:.2f}x")

def render_env(env):
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    ax.imshow(env.render())
    ax.axis('off')
    plt.show()

def show_images_side_by_side(img1, img2, clear=False):
    clear_output(wait=True) if clear else None
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(img1)
    ax[0].axis('off')
    ax[0].set_title("Env 1")
    ax[1].imshow(img2)
    ax[1].axis('off')
    ax[1].set_title("Env 2")
    plt.show()    

def render_envs_side_by_side(env1, env2, clear: bool = False):
    img1 = env1.render()
    img2 = env2.render()
    show_images_side_by_side(img1, img2, clear=clear)

def find_same_starting_position_seed(env, obs, num_steps=10000):
    for i in tqdm(range(num_steps), desc="Finding seed with same starting position"):
        y = np.random.randint(0,10000)
        obs2, info = env.reset(seed=y)
        if np.all(obs == obs2):
            return y
    return -1

def extract_map_args_from_minigrid_env(env: MiniGridEnv) -> MapArguments:
    """
    Extract map arguments from a MiniGrid environment.
    Returns a tuple containing the grid size, number of objects, and number of agents.
    """
    if not isinstance(env.unwrapped, MiniGridEnv):
        raise ValueError("The environment must be an instance of MiniGridEnv", env.__class__.__name__)
    
    agent_location = env.agent_pos
    agent_direction = INT_TO_DIR[env.agent_dir]

    object_locations = [(i, j, e) for i in range(env.grid.width) for j in range(env.grid.height) if (e := env.grid.get(i, j)) is not None and e.type != 'wall']
    
    keys_locations = [(i, j) for i, j, e in object_locations if e.type == 'key']
    key_location = keys_locations[0] if len(keys_locations) > 0 else None
    key_color = env.grid.get(key_location[0], key_location[1]).color if key_location is not None else None
    
    doors_locations = [(i, j) for i, j, e in object_locations if e.type == 'door']
    door_location = doors_locations[0] if len(doors_locations) > 0 else None
    door_color = env.grid.get(door_location[0], door_location[1]).color if door_location is not None else None
    split_idx = door_location[0] if door_location is not None else None
    
    goals_locations = [(i, j) for i, j, e in object_locations if e.type == 'goal']
    goal_location = goals_locations[0] if len(goals_locations) > 0 else None
    
    balls_locations = [(i, j) for i, j, e in object_locations if e.type == 'ball']
    ball_location = balls_locations[0] if len(balls_locations) > 0 else None
    ball_color = env.grid.get(ball_location[0], ball_location[1]).color if ball_location is not None else None

    boxes_locations = [(i, j) for i, j, e in object_locations if e.type == 'box']
    box_location = boxes_locations[0] if len(boxes_locations) > 0 else None
    box_color = env.grid.get(box_location[0], box_location[1]).color if box_location is not None else None

    rows, cols = env.grid.height, env.grid.width

    env_map_args = MapArguments(
                                rows=rows,
                                cols=cols,
                                agent_direction=agent_direction,
                                agent_location=agent_location,
                                key_location=key_location,
                                door_location=door_location,
                                goal_location=goal_location,
                                split_idx=split_idx ,
                                key_color=key_color,
                                door_color=door_color,
                                blocking_object_location=ball_location,
                                pickup_goal_object_location=box_location,
                                ball_color=ball_color,
                                box_color=box_color
                            )
    
    return env_map_args
    

def check_envs_same(env1, env2, num_steps_per_check=1000, seeds: List[Tuple[int,int]]=None, render: bool=True):
    """
    Check if two environments are equivalent by running them for a number of steps.
    If they diverge, it will print the step at which they diverged and render the environments.
    """
    print("Checking if environments are equivalent...")
    if env1.action_space.n != env2.action_space.n:
        raise ValueError("Environments have different action or observation spaces")
    if seeds is None:
        print("searching for seeds...")
        seed1 = np.random.randint(0, 10000)
        seed2 = find_same_starting_position_seed(env2, env1.reset(seed=seed1)[0])
        if seed2 == -1:
            raise ValueError("Could not find a matching seed for env2")
        seeds = [(seed1, seed2)]
        print(f"Using seeds: {seeds}")
    
    # for seed1, seed2 in tqdm(seeds, desc="checking environment", leave=False):
    for seed1, seed2 in seeds:
        are_same = check_envs_same_num_steps_for_seed(env1, env2, seed1, seed2, num_steps=num_steps_per_check, render=render)
        if not are_same:
            print(f"Environments diverged for seeds {seed1} and {seed2}.")
            return False
    return True
def check_envs_same_num_steps_for_seed(env1, env2, seed1:int, seed2:int, num_steps=1000, render: bool=True):
    """
    Check if two environments are equivalent by running them for a number of steps.
    If they diverge, it will print the step at which they diverged and render the environments.
    """
    obs1, info = env1.reset(seed=seed1)
    obs2, info = env2.reset(seed=seed2)

    if not np.all(obs1 == obs2):
        print("problem with initial envs")
        if render:
            render_envs_side_by_side(env1, env2)
            # find indices where obs1 != obs2
            indices_differ = np.argwhere(obs1 != obs2)
            print("difference in", indices_differ)


        print(obs1, obs2)

    curr_step = 0
    terminated1, truncated1 = False, False
    terminated2, truncated2 = False, False
    for i in tqdm(range(num_steps), total=num_steps, leave=False, desc=f"Checking environments for seeds {seed1}, {seed2}"):
        if render:
            prev_img_1 = env1.render()
            prev_img_2 = env2.render()
        if (terminated1 and terminated2) or (truncated1 and truncated2):
            env1.reset(seed=seed1)
            env2.reset(seed=seed2)
            curr_step = 0
        
        action = env2.action_space.sample()
        curr_step += 1

        obs1, reward1, terminated1, truncated1, info1 = env1.step(action)
        obs2, reward2, terminated2, truncated2, info2 =  env2.step(action)
        p1 = reward1 == reward2
        p2 = terminated1 == terminated2
        p3 =  truncated1 == truncated2
        p4 = np.all(obs1 == obs2) 
        if not (p1 and p2 and p3 and p4):
            print("problem is:")
            if not p1:
                print(f"rewards differ, reward1: {reward1}, reward2: {reward2}")
            if not p2:
                print(f"termination differs, terminated1: {terminated1}, terminated2: {terminated2}")
            if not p3:
                print(f"truncation differs, truncated1: {truncated1}, truncated2: {truncated2}")
            if not p4:
                if render:
                    print("previous observations:")
                    show_images_side_by_side(prev_img_1, prev_img_2)
                    print("current observations:")
                    render_envs_side_by_side(env1, env2)
            print("Assertion error at step", curr_step)
            print("last action", ACTIONS_INDICES[action])
            # print("env1 is at", env1.agent_location)
            # print("env1 dir at", env1.agent_direction)
            # print("env1 is key at", env1.key_location)

            return False
    return True


def check_envs_same(env1: MiniGridEnv, env2: BPMinigridBaseEnv, num_steps=1000, render: bool=True):
    """
    Check if two environments are equivalent by running them for a number of steps.
    If they diverge, it will print the step at which they diverged and render the environments.
    """
    obs1, info = env1.reset(seed=np.random.randint(0, 10000))
    obs2, info = env2.reset(default_map_args=extract_map_args_from_minigrid_env(env1))

    if not np.all(obs1 == obs2):
        print("problem with initial envs")
        if render:
            render_envs_side_by_side(env1, env2)
            # find indices where obs1 != obs2
            indices_differ = np.argwhere(obs1 != obs2)
            print("difference in", indices_differ)


        print(obs1, obs2)

    curr_step = 0
    terminated1, truncated1 = False, False
    terminated2, truncated2 = False, False
    for i in tqdm(range(num_steps), total=num_steps, leave=False, desc=f"Checking environments"):
        if render:
            prev_img_1 = env1.render()
            prev_img_2 = env2.render()
        if (terminated1 and terminated2) or (truncated1 and truncated2):
            curr_seed = np.random.randint(0, 10000)
            obs1, info = env1.reset(seed=curr_seed)
            obs2, info = env2.reset(default_map_args=extract_map_args_from_minigrid_env(env1))
            curr_step = 0
        
        action = env2.action_space.sample()
        curr_step += 1

        obs1, reward1, terminated1, truncated1, info1 = env1.step(action)
        obs2, reward2, terminated2, truncated2, info2 =  env2.step(action)
        p1 = reward1 == reward2
        p2 = terminated1 == terminated2
        p3 =  truncated1 == truncated2
        p4 = np.all(obs1 == obs2) 
        if not (p1 and p2 and p3 and p4):
            print("problem is:")
            if not p1:
                print(f"rewards differ, reward1: {reward1}, reward2: {reward2}")
            if not p2:
                print(f"termination differs, terminated1: {terminated1}, terminated2: {terminated2}")
            if not p3:
                print(f"truncation differs, truncated1: {truncated1}, truncated2: {truncated2}")
            if not p4:
                if render:
                    print("previous observations:")
                    show_images_side_by_side(prev_img_1, prev_img_2)
                    print("action taken:", ACTIONS_INDICES[action])
                    print("current observations:")
                    render_envs_side_by_side(env1, env2)
            print("Assertion error at step", curr_step)
            print("last action", ACTIONS_INDICES[action])
            # print("env1 is at", env1.agent_location)
            # print("env1 dir at", env1.agent_direction)
            # print("env1 is key at", env1.key_location)

            return False
    return True

def check_envs_same_interactive(env1: MiniGridEnv, env2: BPMinigridBaseEnv, num_steps=1000, render: bool = True):
    """
    Step through two environments interactively, asking for user actions each step,
    and checking that they behave identically. Renders and prints differences if found.
    """
    

    action_names = {v: k for k, v in ACTIONS_INDICES.items()}  # Reverse lookup

    obs1, info = env1.reset(seed=np.random.randint(0, 10000))
    obs2, info = env2.reset(default_map_args=extract_map_args_from_minigrid_env(env1))

    def display_difference(msg):
        print(f"Difference found: {msg}")
        render_envs_side_by_side(env1, env2, clear=False)
        return False

    if not np.all(obs1 == obs2):
        print("Initial observations differ.")
        if render:
            render_envs_side_by_side(env1, env2, clear=True)
            indices_differ = np.argwhere(obs1 != obs2)
            print("difference in", indices_differ)
        print(obs1, obs2)

    curr_step = 0
    terminated1 = terminated2 = truncated1 = truncated2 = False

    for i in range(num_steps):
        if render:
            show_images_side_by_side(env1.render(), env2.render(), clear=True)

        if (terminated1 and terminated2) or (truncated1 and truncated2):
            curr_seed = np.random.randint(0, 10000)
            obs1, info = env1.reset(seed=curr_seed)
            obs2, info = env2.reset(default_map_args=extract_map_args_from_minigrid_env(env1))
            curr_step = 0
            print("\n--- Environments reset ---")

        # Prompt user for action
        print(f"\nStep {curr_step + 1} — Choose action:")
        for idx, name in ACTIONS_INDICES.items():
            print(f"  {idx}: {name}")
        try:
            action = int(input("Enter action index: "))
        except ValueError:
            print("Invalid input, must be an integer.")
            continue
        if action not in ACTIONS_INDICES:
            print("Invalid action index.")
            continue

        curr_step += 1

        obs1, reward1, terminated1, truncated1, info1 = env1.step(action)
        obs2, reward2, terminated2, truncated2, info2 = env2.step(action)

        if reward1 != reward2:
            return display_difference(f"rewards differ: {reward1} vs {reward2}")
        if terminated1 != terminated2:
            return display_difference(f"termination flags differ: {terminated1} vs {terminated2}")
        if truncated1 != truncated2:
            return display_difference(f"truncation flags differ: {truncated1} vs {truncated2}")
        if not np.all(obs1 == obs2):
            print("Observation mismatch after action:", ACTIONS_INDICES[action])
            return display_difference("observations differ")

    print("Environments match for all steps.")
    return True
