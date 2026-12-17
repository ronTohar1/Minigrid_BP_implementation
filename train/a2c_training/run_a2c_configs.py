import subprocess
import argparse
import os
from dataclasses import asdict
import numpy as np
import tyro
from train.configurations.dqn_configuration import DQNConfiguration
import itertools
import random
from stable_baselines3 import A2C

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
        "learning_rate": [0.0005],
        "n_steps": [128],
        "gamma": [0.99],
        # "gae_lambda": [0.9, 0.95, 1.0],
        "ent_coef": [0.05],
        # "ent_coef": [0.05],
        "vf_coef": [0.5],
        "max_grad_norm": [1.0],
        "rms_prop_eps": [1e-5],
        "use_rms_prop": [True],
        "normalize_advantage": [True],

        "use_sde": [False], # This has to be false when using discrete action space
        # "sde_sample_freq": [-1, 4, 10], # not relevant if sde is False
        "exp_name": [
            # 'A2C_doorkey8x8_symbolic_obs',
            # 'A2C_unlock_symbolic_obs',
            # 'A2C_UP_symbolic_obs',
            # 'A2C_BUP',
            'A2C_doorkey6x6_more',
            # 'A2C_empty6x6Rand_symbolic_obs',
            ],
        "network_architecture": ["[256,256]",],
        "env_id": [
                    # "MiniGrid-Unlock-v0", 
                    "MiniGrid-DoorKey-6x6-v0", 
                    # "MiniGrid-DoorKey-8x8-v0", # for this lr 5e-4, n_steps 128, ent_coef 0.001 3.5M steps
                    # "MiniGrid-UnlockPickup-v0", 
                    # "MiniGrid-BlockedUnlockPickup-v0", 
                    # "MiniGrid-Empty-Random-6x6-v0",
                    ],
        # "max_steps_per_episode": [1000, 1250, 800],
        "total_timesteps": [3_000_000],
        "num_envs": [16],


        "feature_extractor_final_dim": [512],
        "bp_hidden_layer": [256],
        "bp_features_dim": [256],

        "custom_bp_env": [True], # Use environment implemented with bp
        "use_bthreads_state": [True], # If the bp-implemented env is used, use the additional bthreads state?
        "use_bp": [False], # use bp strategies 
        "use_only_bp_obs": [False],
        "add_general_BT": [False],
        "frame_stack": [None],
        "symbolic_obs": [False],  # Use symbolic observation wrapper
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

            if agent_random_configuration["env_id"] == "MiniGrid-Empty-Random-6x6-v0":
                agent_random_configuration["total_timesteps"] = 1_500_000
                # agent_random_configuration2["total_timesteps"] = 1_500_000
                # agent_random_configuration3["total_timesteps"] = 1_500_000
            # agent_random_configuration2["add_general_BT"] = not agent_random_configuration2["add_general_BT"]
            # agent_random_configuration2["use_bp"] = not agent_random_configuration2["use_bp"]
            agent_random_configuration2["use_bp"] = False
            agent_random_configuration2["add_general_BT"] = False

            # agent_random_configuration2["use_bthreads_state"] = not agent_random_configuration2["use_bthreads_state"]
            # agent_random_configuration2["custom_bp_env"] = not agent_random_configuration2["custom_bp_env"]
            # agent_random_configuration3["use_only_bp_obs"] = True
            # agent_random_configuration3["use_bthreads_state"] = False
            # agent_random_configuration3["custom_bp_env"] = False
            # agent_random_configuration3["use_bp"] = False
            # agent_random_configuration3["add_general_BT"] = False
            # agent_random_configuration3["frame_stack"] = 4
            
            print("Starting to run config\n", agent_random_configuration)
            run_config(agent_random_configuration, slow, num_runs)
            # print("Starting to run config2\n", agent_random_configuration2)
            # run_config(agent_random_configuration2, slow, num_runs)
            # print("Starting to run config3\n", agent_random_configuration3)
            # run_config(agent_random_configuration3, slow, num_runs)



if __name__ == "__main__":
    main()

