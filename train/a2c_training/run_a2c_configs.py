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
        "learning_rate": [1e-4, 5e-4, 1e-3, 1e-5],
        "n_steps": [5, 10, 20, 32],
        "gamma": [0.95, 0.99],
        "gae_lambda": [0.9, 0.95, 1.0],
        "ent_coef": [0.0, 0.01, 0.05, 0.1],
        "vf_coef": [0.25, 0.5, 0.75, 1.0],
        "max_grad_norm": [0.5, 1.0, 2.0],
        "rms_prop_eps": [1e-5, 1e-6, 1e-7],
        "use_rms_prop": [True, False],
        "use_sde": [False], # This has to be false when using discrete action space
        # "sde_sample_freq": [-1, 4, 10],
        "exp_name": ['A2C_doorkey_8x8_find_best_alot_steps_really'],
        "network_architecture": ["[512,512]", "[256,128]", "[512, 256]", "[256,256]"],
        "feature_extractor_final_dim": [128, 256, 512],
        "env_id": ["MiniGrid-DoorKey-8x8-v0"],
        "use_bp": [True],
        "max_steps_per_episode": [1000, 1250, 800]
    }

    for t in range(args.times):
        agent_random_configuration = {key: random.choice(values) for key, values in param_space.items()}
        
        print("Starting to run config\n", agent_random_configuration)
        run_config(agent_random_configuration, slow, num_runs)



if __name__ == "__main__":
    main()

