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
    parser.add_argument("--times", "-t", type=int, default=1, help="Number of random configurations to check")

    args = parser.parse_args()  

    slow = args.slow
    num_runs = args.num_runs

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
        "total_timesteps": [1_000_000],

        "exp_name": [
            'PPO_Doorkey8x8_very_new', 
            # 'PPO_UnlockPickup_final', 
            # 'PPO_BlockedUnlockPickup_final',
            #  'PPO_Unlock_final', 
            # 'PPO_Doorkey6x6_final', 
            # 'PPO_Empty6x6Rand_final',
            ],
        # "network_architecture": ["[256,256]", "[256,128]", "[128,128]"],
        "network_architecture": ["[256,256]"],
        "feature_extractor_final_dim": [512],
        "bp_hidden_layer": [256],
        "bp_features_dim": [256],
        "env_id": [
            "MiniGrid-DoorKey-8x8-v0", 
        # "MiniGrid-UnlockPickup-v0", 
        # "MiniGrid-BlockedUnlockPickup-v0", 
        # "MiniGrid-Unlock-v0", 
        # "MiniGrid-DoorKey-6x6-v0", 
        # "MiniGrid-Empty-Random-6x6-v0",
        ],
        "rppo": [False],
        "custom_bp_env": [False], # Use environment implemented with bp
        "use_bthreads_state": [False], # If the bp-implemented env is used, use the additional bthreads state?
        "use_bp": [False], # use bp strategies 
        "use_only_bp_obs": [False],
        "add_general_BT": [False],
        "frame_stack": [None],
        "symbolic_obs": [False],  # Use symbolic observation wrapper - not supported now
        
    }

    for i in range(len(param_space['env_id'])):
        param_space["seed"] = [np.random.randint(0, 10000)]
        agent_random_configuration = {key: random.choice(values) for key, values in param_space.items()}
        
        agent_random_configuration['exp_name'] = param_space['exp_name'][i]
        agent_random_configuration['env_id'] = param_space['env_id'][i]

        if agent_random_configuration['env_id'] == 'MiniGrid-BlockedUnlockPickup-v0':
            agent_random_configuration['total_timesteps'] = 5_000_000
        if agent_random_configuration['env_id'] == 'MiniGrid-UnlockPickup-v0':
            agent_random_configuration['total_timesteps'] = 5_000_000
        if agent_random_configuration['env_id'] == 'MiniGrid-Empty-Random-6x6-v0':
            agent_random_configuration['total_timesteps'] = 400_000
        if agent_random_configuration['env_id'] == 'MiniGrid-DoorKey-8x8-v0':
            agent_random_configuration['total_timesteps'] = 3_000_000

        agent_config1 = agent_random_configuration.copy()#Default Standard Observation
        agent_config2 = agent_random_configuration.copy()#Frame stack
        agent_config2['frame_stack'] = 4
        agent_config3 = agent_random_configuration.copy()#RPPO
        agent_config3['rppo'] = True
        agent_config4 = agent_random_configuration.copy()#BP-strategies
        agent_config4['use_bp'] = True
        agent_config4['add_general_BT'] = True
        agent_config5 = agent_random_configuration.copy()#BP-Observations Only
        agent_config5['custom_bp_env'] = True
        agent_config5['use_only_bp_obs'] = True
        agent_config5['use_bthreads_state'] = True
        agent_config6 = agent_random_configuration.copy()#BP-Observations Only + Standard Obs
        agent_config6['custom_bp_env'] = True
        agent_config6['use_bthreads_state'] = True
        agent_config7 = agent_random_configuration.copy()#BP-Observations Only + Standard Obs + Strategies
        agent_config7['custom_bp_env'] = True
        agent_config7['use_bthreads_state'] = True
        agent_config7['use_bp'] = True
        agent_config7['add_general_BT'] = True



        # print("Starting to run config\n", agent_random_configuration)
        print("Starting to run config1\n", agent_config1)
        run_config(agent_config1, slow, num_runs)
        # print("Starting to run config2\n", agent_config2)
        # run_config(agent_config2, slow, num_runs)
        # print("Starting to run config3\n", agent_config3)
        # run_config(agent_config3, slow, num_runs)
        # print("Starting to run config4\n", agent_config4)
        # run_config(agent_config4, slow, num_runs)
        print("Starting to run config5\n", agent_config5)
        run_config(agent_config5, slow, num_runs)
        # print("Starting to run config6\n", agent_config6)
        # run_config(agent_config6, slow, num_runs)
        # print("Starting to run config7\n", agent_config7)
        # run_config(agent_config7, slow, num_runs)
        # print(7)



if __name__ == "__main__":
    main()

