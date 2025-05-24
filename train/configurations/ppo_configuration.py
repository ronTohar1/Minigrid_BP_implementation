from dataclasses import dataclass
from typing import Dict
from .base_configuration import BaseConfiguration
from typing import Union
@dataclass
class PPOConfiguration(BaseConfiguration):
    # PPO-specific arguments
    learning_rate: Union[float, str] = 3e-4
    """The learning rate of the optimizer. Can be a float or a string for schedulers like 'linear'."""
    n_steps: int = 2048
    """The number of steps to run for each environment per update."""
    batch_size: int = 64
    """Mini-batch size for each gradient update."""
    gamma: float = 0.99
    """The discount factor gamma."""
    gae_lambda: float = 0.95
    """Trade-off factor for bias vs variance in advantage estimation."""
    clip_range: Union[float, str] = 0.2
    """Clipping parameter for the policy loss. Can be a float or a string for schedulers like 'linear'."""
    ent_coef: float = 0.0
    """Entropy coefficient for exploration."""
    vf_coef: float = 0.5
    """Value function coefficient in the loss function."""
    max_grad_norm: float = 0.5
    """Maximum gradient norm for gradient clipping."""
    target_kl: Union[float, None] = None
    """Target KL divergence threshold for early stopping. None to disable."""
    policy: str = "MlpPolicy"
    """The policy network architecture ('MlpPolicy', 'CnnPolicy', etc.)."""
    n_epochs: int = 10
    """Number of epochs to train the policy network per update."""
    use_sde: bool = False
    """Whether to use state-dependent exploration."""
    sde_sample_freq: int = -1
    """Sample frequency for state-dependent exploration (-1 disables it)."""
    rppo: bool = False
    """Whether to use recurrent PPO."""

