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

    bp_hidden_layer: int = 256
    """Hidden layer of the BP feature extractor"""
    bp_features_dim: int = 128
    """Final dimension of the BP feature extractor"""
    
    custom_bp_env: bool = False
    """Using a custome bp-only environment"""
    use_bthreads_state: bool = False
    """Using bthread states for the observation"""
    use_bp : bool = False
    """Using the BP strategies"""

    frame_stack: int = None
    """Stacking frames for the observation"""

    add_general_BT: bool = False
    """Adding general Bthreads to the BP strategies"""

    use_only_bp_obs: bool = False
    """Using only the bp observation without the environment observation"""

    symbolic_obs: bool = False
    """Using symbolic observation wrapper for the environment"""
    
