import subprocess
import argparse
import os
from dataclasses import asdict
import numpy as np
import tyro
from train.configurations.dqn_configuration import DQNConfiguration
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

    param_space = {
        "learning_rate": [0.0001, 0.0005, 0.001],
        "tau": [0.8, 0.9, 0.95],
        "buffer_size": [30_000],
        "batch_size": [256],
        "learning_starts": [10_000],
        "network_architecture": ["[256,256]"],
        "feature_extractor_final_dim": [512],
        "train_freq": [50],
        "exploration_fraction": [0.4, 0.5, 0.3],

        "env_id":[
            # "MiniGrid-Unlock-v0", 
            "MiniGrid-Empty-Random-6x6-v0"
        ],
        "exp_name": [
                    # "DQN_unlock_rand_search",
                     "DQN_emptyK6x6_rand_search"
                     ],

        "total_timesteps": [2_500_000],

        "custom_bp_env": [True],
        "use_bthreads_state": [True],
        "use_bp": [False],
        "use_only_bp_obs": [False],
        "add_general_BT": [False],
        "frame_stack": [None],
    }

    for i in range(len(param_space['env_id'])):
        for t in range(args.times):
            param_space["seed"] = [np.random.randint(0, 10000)]
            agent_random_configuration = {key: random.choice(values) for key, values in param_space.items()}
            agent_random_configuration2 = {key: random.choice(values) for key, values in param_space.items()}
            agent_random_configuration3 = {key: random.choice(values) for key, values in param_space.items()}

            agent_random_configuration['exp_name'] = param_space['exp_name'][i]
            agent_random_configuration['env_id'] = param_space['env_id'][i]

            agent_random_configuration2['exp_name'] = param_space['exp_name'][i]
            agent_random_configuration2['env_id'] = param_space['env_id'][i]

            agent_random_configuration3['exp_name'] = param_space['exp_name'][i]
            agent_random_configuration3['env_id'] = param_space['env_id'][i]

            agent_random_configuration2["seed"] = agent_random_configuration["seed"]
            agent_random_configuration3["seed"] = agent_random_configuration["seed"]
            # agent_random_configuration2["add_general_BT"] = not agent_random_configuration2["add_general_BT"]
            # agent_random_configuration2["use_bp"] = not agent_random_configuration2["use_bp"]
            agent_random_configuration2["use_bthreads_state"] = False
            agent_random_configuration2["custom_bp_env"] = False
            # agent_random_configuration2["use_bthreads_state"] = not agent_random_configuration2["use_bthreads_state"]
            # agent_random_configuration2["custom_bp_env"] = not agent_random_configuration2["custom_bp_env"]
            agent_random_configuration3["use_only_bp_obs"] = True
            
            print("Starting to run config\n", agent_random_configuration)
            run_config(agent_random_configuration, slow, num_runs)
            # print("Starting to run config2\n", agent_random_configuration2)
            # run_config(agent_random_configuration2, slow, num_runs)
            # print("Starting to run config3\n", agent_random_configuration3)
            # run_config(agent_random_configuration3, slow, num_runs)


if __name__ == "__main__":
    main()

