from train.configurations.dqn_configuration import *
from train.train_general_agent import train
from stable_baselines3 import DQN
import tyro

from sb3_contrib import RecurrentPPO

def train_ppo():
    args = tyro.cli(DQNConfiguration)
    train(DQN, args)    
    
if __name__ == '__main__':
    train_ppo()