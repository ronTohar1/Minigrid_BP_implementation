import subprocess
import argparse
import os
from dataclasses import asdict
import numpy as np
import tyro
import itertools
import random

def run_config(args, slow=False, num_runs=1):


    run_string = ""
    for k,v in args.items():
        if v is not None and v != "":
            if v is True:
                run_string += f"--{k} "
            elif v is not False:            
                run_string += f"--{k} {v} "
        
    for i in range(num_runs):
        if slow:
            os.system('sbatch --qos=achiya --partition=rtx2080 ' + 'train.sh ' + run_string)
        else:
            r = subprocess.run(['sbatch','train.sh', run_string])
    print(run_string)
    print("Slow:\n" if slow else "Fast:\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slow",'-s', action="store_true", help="Run the jobs on the slow queue")
    parser.add_argument("--num_runs",'-n', type=int, default=1, help="Number of runs to do for each config")
    parser.add_argument("--times", "-t", type=int, default=10, help="Number of random configurations to check")

    args = parser.parse_args()  

    slow = args.slow
    num_runs = args.num_runs
    
    # param_space = {
    #     "n_steps": [4096],
    #     "batch_size": [256, 512, 1024],
    #     "learning_rate": [1e-4, 2.5e-4, 5e-4, 5e-3],
    #     "gamma": [0.99],
    #     "n_epochs": [2,4,7, 10],
    #     "clip_range": [0.1, 0.13, 0.15, 0.17,0.2],
    #     "gae_lambda": [0.95],
    #     "ent_coef": [0.01, 0.05],
    #     "vf_coef": [0.5],
    #     "max_grad_norm": [0.5],
    #     "total_timesteps": [3_000_000],
    #     "seed": [np.random.randint(0, 10000)],

    #     "exp_name": ['PPO_doorkey_6x6_find_best_regular_env_impala'],
    #     "network_architecture": ["[128,128]", "[256,256]", "[256,128]", ],
    #     "feature_extractor_final_dim": [128, 256, 512],
    #     "env_id": ["MiniGrid-DoorKey-6x6-v0"],
    #     "custom_bp_env": [False],
    #     "use_bthreads_state": [False],
        
    # }

    param_space = {
        "n_steps": [1024],
        "batch_size": [512],
        "learning_rate": [1e-4],
        "n_epochs": [10],
        "num_envs": [16],
        "gamma": [0.99],
        "clip_range": [0.2],
        "gae_lambda": [0.98],
        "ent_coef": [0.01],
        "vf_coef": [0.5],
        "max_grad_norm": [1.0],
        "seed": [np.random.randint(0, 10000)],
        "total_timesteps": [3_000_000],
        "frame_stack": [None],
        "add_general_BT": [True],

        # "exp_name": ['PPO_BUP_framestack_5m', 'PPO_UP_framestack_5m', 'PPO_unlock_framestack_5m', 'PPO_doorkey6x6_framestack_5m', 'PPO_doorkey8x8_framestack_5m', 'PPO_empty6x6Rand_framestack_5m'],
        "exp_name": ['PPO_unlock_bp_obs_and_strats_3m', 'PPO_doorkey6x6_bp_obs_and_strats_3m', 'PPO_doorkey8x8_bp_obs_and_strats_3m', 'PPO_empty6x6Rand_bp_obs_and_strats_3m'],
        # "exp_name": ['PPO_BUP_strats_and_Obs'],
        # "network_architecture": ["[256,256]", "[256,128]", "[128,128]"],
        "network_architecture": ["[256,256]"],
        "feature_extractor_final_dim": [512],
        "bp_hidden_layer": [256],
        "bp_features_dim": [256],
        "env_id": ["MiniGrid-Unlock-v0", "MiniGrid-DoorKey-6x6-v0", "MiniGrid-DoorKey-8x8-v0", "MiniGrid-Empty-Random-6x6-v0"],
        # "env_id": ["MiniGrid-BlockedUnlockPickup-v0"],
        "rppo": [False],
        "custom_bp_env": [True], # Use environment implemented with bp
        "use_bthreads_state": [True], # If the bp-implemented env is used, use the additional bthreads state?
        "use_bp": [True], # use bp strategies 

    }

    for i in range(len(param_space['env_id'])):
        for t in range(args.times):
            param_space["seed"] = [np.random.randint(0, 10000)]
            agent_random_configuration = {key: random.choice(values) for key, values in param_space.items()}
            # agent_random_configuration2 = {key: random.choice(values) for key, values in param_space.items()}
            agent_random_configuration['exp_name'] = param_space['exp_name'][i]
            agent_random_configuration['env_id'] = param_space['env_id'][i]

            # agent_random_configuration2["seed"] = agent_random_configuration["seed"]
            # agent_random_configuration2["add_general_BT"] = not agent_random_configuration2["add_general_BT"]
            # agent_random_configuration2["use_bp"] = not agent_random_configuration2["use_bp"]
            # agent_random_configuration2["use_bthreads_state"] = False
            # agent_random_configuration2["custom_bp_env"] = False
            # agent_random_configuration2["use_bthreads_state"] = not agent_random_configuration2["use_bthreads_state"]
            # agent_random_configuration2["custom_bp_env"] = not agent_random_configuration2["custom_bp_env"]
            
            print("Starting to run config\n", agent_random_configuration)
            run_config(agent_random_configuration, slow, num_runs)
            # print("Starting to run config2\n", agent_random_configuration2)
            # run_config(agent_random_configuration2, slow, num_runs)



if __name__ == "__main__":
    main()

