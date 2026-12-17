from train.configurations.sac_configuration import SACConfiguration
from train.train_general_agent import train
from stable_baselines3 import SAC
import tyro

def train_a2c():
    args = tyro.cli(SACConfiguration)
    train(SAC, args)    
    
if __name__ == '__main__':
    train_a2c()