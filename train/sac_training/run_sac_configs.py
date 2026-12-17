import subprocess
import argparse
import os
from dataclasses import asdict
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
        "learning_rate": [1e-5, 1e-4, 1e-3],
        "buffer_size": [100_000, 200_000, 300_000],
        "batch_size": [64, 128, 256],
        "gamma": [0.98, 0.99],
        "tau": [0.005, 0.01, 0.02],
        "ent_coef": ["auto", 0.01, 0.1],
        "train_freq": [1, 10, 50],
        "gradient_steps": [-1, 1, 10],
        
        "exp_name": ['sac_doorkey_8x8_find_best'],
        "network_architecture": ["[128,128]", "[256,256]", "[512, 256]"],
        "feature_extractor_final_dim": [128, 256, 512],
        "env_id": ["MiniGrid-DoorKey-8x8-v0"]
    }

    for t in range(args.times):
        agent_random_configuration = {key: random.choice(values) for key, values in param_space.items()}
        
        print("Starting to run config\n", agent_random_configuration)
        run_config(agent_random_configuration, slow, num_runs)



if __name__ == "__main__":
    main()

