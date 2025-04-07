from train.configurations.a2c_configuration import A2CConfiguration
from train.train_general_agent import train
from stable_baselines3 import A2C
import tyro

def train_a2c():
    args = tyro.cli(A2CConfiguration)
    train(A2C, args)    
    
if __name__ == '__main__':
    train_a2c()