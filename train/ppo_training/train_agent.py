from train.configurations.ppo_configuration import *
from train.train_general_agent import train
from stable_baselines3 import PPO
import tyro

from sb3_contrib import RecurrentPPO

def train_ppo():
    args = tyro.cli(PPOConfiguration)
    if args.rppo:
        train(RecurrentPPO, args)
    else:
        train(PPO, args)    
    
if __name__ == '__main__':
    train_ppo()