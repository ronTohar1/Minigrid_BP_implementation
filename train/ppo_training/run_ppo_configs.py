import subprocess
import argparse
import os
from dataclasses import asdict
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
    
    param_space = {
        "n_steps": [1024, 2048, 4096],
        "batch_size": [64, 128],
        "learning_rate": [1e-4, 5e-4, 1e-3],
        "gamma": [0.99, 0.95],
        "clip_range": [0.2, 0.3],
        "gae_lambda": [0.95, 0.98],
        "ent_coef": [0.0, 0.01],
        "vf_coef": [0.5, 1.0],
        "max_grad_norm": [0.5, 1.0],

        "exp_name": ['PPO_solve_custom_bp_doorkey_6x6_v3'],
        "network_architecture": ["[128,128]", "[256,256]", "[256,128]", "[256]"],
        "feature_extractor_final_dim": [128, 256, 512],
        "env_id": ["MiniGrid-DoorKey-6x6-v0"],
        "custom_bp_env": [True]
    }

    for t in range(args.times):
        agent_random_configuration = {key: random.choice(values) for key, values in param_space.items()}
        agent_random_configuration2 = {key: random.choice(values) for key, values in param_space.items()}
        agent_random_configuration2["custom_bp_env"] = not agent_random_configuration2["custom_bp_env"]
        
        print("Starting to run config\n", agent_random_configuration)
        run_config(agent_random_configuration, slow, num_runs)
        print("Starting to run config2\n", agent_random_configuration2)
        run_config(agent_random_configuration2, slow, num_runs)



if __name__ == "__main__":
    main()

