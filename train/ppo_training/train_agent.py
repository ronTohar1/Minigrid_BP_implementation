from train.configurations.ppo_configuration import *
from train.train_general_agent import train
from stable_baselines3 import PPO
import tyro

def train_ppo():
    args = tyro.cli(PPOConfiguration)
    train(PPO, args)    
    
if __name__ == '__main__':
    train_ppo()