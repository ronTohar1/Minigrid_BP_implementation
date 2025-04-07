import subprocess
import argparse
import os
from dataclasses import asdict
import tyro
from train.configurations import *
import itertools
import random
from train.configurations.load_config_file import load_config_from_wandb_config_file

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


def main(slow:bool=False, num_runs:int=1, config_file_name:str="config_ppo_doorkey6x6_good.yaml"):

    # Load the YAML file
    dqn_configs_path = os.path.join(os.getcwd(), "train/ppo_training/config_files")

    config = load_config_from_wandb_config_file(PPOConfiguration, os.path.join(dqn_configs_path, config_file_name))

    config.exp_name = config.exp_name + "-same_config"
    # config.exp_name = "empty-8x8-custome-vs-regular"
    config.seed = random.randint(0,10000)
    # config.use_bp=False
    config.custom_bp_env = False
    run_config(config, slow, num_runs)
    # config.use_bp=True
    config.custom_bp_env = True
    run_config(config, slow, num_runs)

if __name__ == "__main__":
    tyro.cli(main)

