from dataclasses import dataclass

@dataclass
class BaseConfiguration:
    exp_name: str = "experiment"
    """The name of this experiment"""
    logdir: str = "./wandb_logs"
    """Directory for the TensorBoard logs"""
    seed: int = 1
    """Seed of the experiment"""
    save_model: bool = False
    """Whether to save the model into the `runs/{run_name}` folder"""
    verbose: int = 0
    """Verbosity of the model"""
    env_id: str = "MiniGrid-DoorKey-5x5-v0"
    """The ID of the environment"""
    total_timesteps: int = 3_000_000 
    """Total timesteps of the experiments"""
    num_envs: int = 6
    """The number of parallel game environments"""
    
    network_architecture : str = "[64]"
    """architecture of the DQN dense layers"""
    feature_extractor_final_dim : int = 128
    """final dimension of the feature extractor"""
    policy : str = "CnnPolicy"
    """DQN policy""" 
    max_steps_per_episode: int = 500
    """Max steps in an episode before truncation"""
    custom_bp_env: bool = False
    """Using a custome bp-only environment"""
    use_bp : bool = False
    """Using the BP strategies"""
    
