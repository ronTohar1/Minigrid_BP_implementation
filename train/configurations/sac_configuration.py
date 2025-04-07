from dataclasses import dataclass
from typing import Literal
from .base_configuration import BaseConfiguration

@dataclass
class SACConfiguration(BaseConfiguration):
    # SAC-specific arguments
    learning_rate: float = 3e-4
    """The learning rate of the optimizer"""
    buffer_size: int = 100_000
    """The size of the replay buffer"""
    batch_size: int = 256
    """The batch size for learning"""
    gamma: float = 0.99
    """The discount factor gamma"""
    tau: float = 0.005
    """Target smoothing coefficient"""
    train_freq: int = 1
    """The frequency of training (number of steps before each gradient update)"""
    gradient_steps: int = 1
    """The number of gradient steps to perform after each rollout"""
    ent_coef: Literal["auto"] = "auto"
    """Entropy coefficient for exploration. 'auto' lets the algorithm learn it"""
    target_update_interval: int = 1
    """Interval to update the target network"""
    target_entropy: float = None
    """Target entropy for the entropy tuning (None defaults to -action_dim)"""
    use_sde: bool = False
    """Whether to use state-dependent exploration (SDE)"""
    sde_sample_freq: int = -1
    """Sample frequency for state-dependent exploration (-1 disables it)"""
    policy: str = "CnnPolicy"
    """SAC policy"""