from dataclasses import dataclass
from .base_configuration import BaseConfiguration
import os


@dataclass
class DQNConfiguration(BaseConfiguration):
    # Algorithm specific arguments
    env_id: str = "MiniGrid-DoorKey-5x5-v0"
    """the id of the environment"""
    total_timesteps: int = 100_000
    """total timesteps of the experiments"""
    learning_rate: float = 0.0001
    """the learning rate of the optimizer"""
    num_envs: int = 6
    """the number of parallel game environments"""
    buffer_size: int = 10000
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 0.8
    """the target network update rate"""
    batch_size: int = 128
    """the batch size of sample from the reply memory"""
    exploration_fraction: float = 0.5
    """the fraction of `total-timesteps` it takes from start-e to go end-e"""
    learning_starts: int = 10000
    """timestep to start learning"""
    train_freq: int = 10
    """the frequency of training"""



