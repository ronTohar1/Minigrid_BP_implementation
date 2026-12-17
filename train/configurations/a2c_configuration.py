from dataclasses import dataclass
from typing import Dict
from .base_configuration import BaseConfiguration

@dataclass
class A2CConfiguration(BaseConfiguration):
    # A2C-specific arguments
    learning_rate: float = 7e-4
    """The learning rate of the optimizer"""
    n_steps: int = 5
    """The number of steps to run for each environment per update"""
    gamma: float = 0.99
    """The discount factor gamma"""
    gae_lambda: float = 1.0
    """Trade-off factor for bias vs variance in advantage estimation"""
    ent_coef: float = 0.01
    """Entropy coefficient for exploration"""
    vf_coef: float = 0.5
    """Value function coefficient in the loss function"""
    max_grad_norm: float = 0.5
    """Maximum gradient norm for gradient clipping"""
    rms_prop_eps: float = 1e-5
    """Epsilon value for RMSProp optimizer"""
    use_rms_prop: bool = True
    """Whether to use RMSProp optimizer"""
    use_sde: bool = False
    """Whether to use state-dependent exploration"""
    sde_sample_freq: int = -1
    """Sample frequency for state-dependent exploration (-1 disables it)"""
    policy: str = "CnnPolicy"
    """A2C policy"""
    normalize_advantage: bool = True
    """Whether to normalize advantages"""

