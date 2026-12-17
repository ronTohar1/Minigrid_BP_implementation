import subprocess
import argparse
import os
from dataclasses import asdict, fields
import tyro
from train.configurations import *
import itertools
import random
import wandb

def run_config(args:PPOConfiguration, slow=False, num_runs=1):


    run_string = ""
    for k,v in asdict(args).items():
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
    # print(run_string)
    print("Slow:\n" if slow else "Fast:\n")


def main(config_full_path:str="rontoh1/PPO_Doorkey_8s8_extra_state_vs_no/runs/kkmb3l5a", slow:bool=False, num_runs:int=1):

    print("started training with single config")
    config_dict = wandb.Api().run(config_full_path).config
    algo = config_dict['algo']
    if algo == "PPO":
        chosen_class = PPOConfiguration
    elif algo == "DQN":
        chosen_class = DQNConfiguration
    elif algo == "A2C":
        chosen_class = A2CConfiguration
    else:
        raise ValueError(f"Unknown algorithm: {algo}")
    
    class_fields = [f.name for f in fields(chosen_class)]
    config = chosen_class(**{k: v for k, v in config_dict.items() if k in class_fields})
    print("config is", config)


    config.exp_name = config.exp_name + "-same_config" + "Insenity_CHECK"
    # config.exp_name = "empty-8x8-custome-vs-regular"
    config.seed = random.randint(0,10000)
    # config.use_bp=False
    config.custom_bp_env = True
    # config.use_bthreads_state = False
    run_config(config, slow, num_runs)
    # config.use_bp=True
    config.custom_bp_env = False
    # config.use_bthreads_state = True
    run_config(config, slow, num_runs)

if __name__ == "__main__":
    tyro.cli(main)

