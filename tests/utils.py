from time import time
from typing import List, Tuple
from matplotlib import pyplot as plt
import numpy as np
from tqdm import tqdm

from minigrid_implementation.utilities import ACTIONS_INDICES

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

def compare_envs(env1, env2, num_steps=5000):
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

def show_images_side_by_side(img1, img2):
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(img1)
    ax[0].axis('off')
    ax[0].set_title("Env 1")
    ax[1].imshow(img2)
    ax[1].axis('off')
    ax[1].set_title("Env 2")
    plt.show()    

def render_envs_side_by_side(env1, env2):
    img1 = env1.render()
    img2 = env2.render()
    show_images_side_by_side(img1, img2)

def find_same_starting_position_seed(env, obs, num_steps=10000):
    for i in tqdm(range(num_steps), desc="Finding seed with same starting position"):
        y = np.random.randint(0,10000)
        obs2, info = env.reset(seed=y)
        if np.all(obs == obs2):
            return y
    return -1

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
