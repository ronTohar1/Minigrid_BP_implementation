"""BP-feature analysis of a trained agent (BP-obs usage, reward correlations, PCA, failures vs random).

    python analysis/bp_feature_analysis.py --model_path <outputs>/models/<run_id>/best_model.zip --env_id MiniGrid-DoorKey-8x8-v0

Ported from run_paper_analysis.py (local folder). Results go to <BPM_OUTPUT_DIR>/analysis/bp_features by default.
"""
import argparse
import os
import sys
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paper_analysis import PaperAnalysis
from bpminigrid.compat import install_legacy_module_aliases
from bpminigrid.envs.factory import create_minigrid_custome_bp_env
from bpminigrid.common import BTHREADS_STATE_NAME, BTHREAD_IGNORE_STATE, MIN_BTHREAD_VALUE, MAX_BTHREAD_VALUE
from bpminigrid.features.extractors import BPMinigridFeatureExtractor
from bpminigrid.paths import sub_dir

class RandomAgent:
    """A simple random agent baseline."""
    def __init__(self, action_space):
        self.action_space = action_space
    
    def predict(self, obs, deterministic=False):
        # Return random action and None for state
        return self.action_space.sample(), None
    
    def __call__(self, obs):
        return self.action_space.sample()

def main():
    parser = argparse.ArgumentParser(description="Run ICML Paper Analysis for BP-RL Agent")
    parser.add_argument("--model_path", type=str, default=None, help="Path to the trained PPO model (zip file)")
    parser.add_argument("--env_id", type=str, default="MiniGrid-DoorKey-8x8-v0", help="Minigrid environment ID")
    parser.add_argument("--num_episodes", type=int, default=20, help="Number of episodes for evaluation")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save plots and stats")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    args.output_dir = args.output_dir or str(sub_dir("analysis") / "bp_features")
    install_legacy_module_aliases()  # models saved before the reorg pickle old module paths
    
    print(f"--- Starting Paper Analysis ---")
    print(f"Environment: {args.env_id}")
    print(f"Output Directory: {args.output_dir}")
    
    # 1. Create the BP-augmented Environment
    # We use create_minigrid_custome_bp_env as it sets up the BProgram and BThreads
    # use_bthreads_state=True ensures we get the BP state in the observation
    env = create_minigrid_custome_bp_env(
        env_name=args.env_id,
        max_episode_steps=500,
        render_mode="rgb_array",
        add_strategies=False,      # We want the agent to learn, not use hardcoded strategies for control
        add_general_BT=False,       # Add general b-threads (e.g. tracking events)
        use_bthreads_state=True,   # CRITICAL: This adds the BP state to the observation dict
        frame_stack=None,
        bp_obs_only=True          # We want both visual and BP obs for the PPO agent (usually)
    )
    
    # 2. Load the Trained Agent
    if args.model_path and os.path.exists(args.model_path):
        print(f"Loading PPO model from: {args.model_path}")
        # We pass the env to ensure spaces match
        agent = PPO.load(args.model_path, env=env)
    else:
        print("WARNING: No model path provided or file not found.")
        print("Initializing an UNTRAINED PPO agent for demonstration purposes.")
        # Initialize a dummy agent with MultiInputPolicy because obs is a Dict
        # We use the custom feature extractor because the default NatureCNN fails on small images (6x6)
        policy_kwargs = dict(
            features_extractor_class=BPMinigridFeatureExtractor,
            features_extractor_kwargs=dict(features_dim=128),
        )
        agent = PPO("MultiInputPolicy", env, policy_kwargs=policy_kwargs, verbose=1)

    # 3. Create Baseline (Random Agent)
    baseline_agent = RandomAgent(env.action_space)
    
    # 4. Initialize Analysis Toolkit
    analyzer = PaperAnalysis(save_dir=args.output_dir)
    
    # Helper function to extract just the BP vector from the observation dictionary
    # The environment returns a Dict with keys: 'env_state' (image) and 'bthreads_state' (vector)
    def extract_bp_features(obs):
        if isinstance(obs, dict) and BTHREADS_STATE_NAME in obs:
            return obs[BTHREADS_STATE_NAME]
        elif isinstance(obs, dict):
            # Fallback if key names differ, though BTHREADS_STATE_NAME should be correct
            for k, v in obs.items():
                if "bthread" in k or "bp" in k:
                    return v
        return obs

    # Extract B-Thread Names for interpretation
    bthread_names = None
    try:
        # Unwrap to access the base BP environment
        unwrapped_env = env.unwrapped
        
        def get_bthread_name(bt):
            # Try explicit name attribute
            if hasattr(bt, 'name'):
                return bt.name
            
            # Try __name__
            name = getattr(bt, '__name__', str(bt))
            
            if name == 'wrapper':
                # Try to inspect the generator's frame
                if hasattr(bt, 'gi_frame') and bt.gi_frame and 'f' in bt.gi_frame.f_locals:
                    inner = bt.gi_frame.f_locals['f']
                    if hasattr(inner, '__name__'):
                        return inner.__name__

                # Fallback to parsing the repr
                match = re.search(r'<generator object ([\w\.]+)', repr(bt))
                if match:
                    name = match.group(1)
                    if name.startswith('thread.'): # clean up the name
                        name = name.split('.')[-2]
                    return name
        
                # Another attempt with a different repr format
                match = re.search(r'(\w+) at', repr(bt))
                if match:
                     return match.group(1)

            return name

        # Attempt 1: Get from active bp_wrapper (most reliable)
        if hasattr(unwrapped_env, "bp_wrapper") and hasattr(unwrapped_env.bp_wrapper, "bprog"):
            bthread_names = []
            for ticket in unwrapped_env.bp_wrapper.bprog.tickets:
                if ticket and 'bt' in ticket:
                    bthread_names.append(get_bthread_name(ticket['bt']))
                else:
                    bthread_names.append("empty_bthread")
            
            print(f"Extracted {len(bthread_names)} b-thread names from active environment.")

            # Expand names to match one-hot encoding
            # The environment filters out b-threads in BTHREAD_IGNORE_STATE and then one-hot encodes the rest
            if len(unwrapped_env.bp_wrapper.bprog.tickets) == len(bthread_names):
                expanded_names = []
                active_count = 0
                for name, ticket in zip(bthread_names, unwrapped_env.bp_wrapper.bprog.tickets):
                    # Only include b-threads that are NOT ignored
                    if ticket.get("state") != BTHREAD_IGNORE_STATE:
                        active_count += 1
                        # Generate one-hot feature names for this b-thread
                        # Range is inclusive [MIN, MAX]
                        for val in range(MIN_BTHREAD_VALUE, MAX_BTHREAD_VALUE + 1):
                            expanded_names.append(f"{name}_state_{val}")
                
                bthread_names = expanded_names
                print(f"Expanded to {len(bthread_names)} one-hot features (from {active_count} active b-threads).")

        # Attempt 2: Generate temporary program (fallback)
        elif hasattr(unwrapped_env, "get_bthreads_func"):
            # Generate a temporary BProgram to inspect b-threads
            temp_bprog = unwrapped_env.get_bthreads_func(unwrapped_env)
            bthread_names = [get_bthread_name(bt) for bt in temp_bprog.bthreads]
            print(f"Extracted {len(bthread_names)} b-thread names from temporary program (Warning: One-hot expansion not applied).")
    except Exception as e:
        print(f"Warning: Could not extract b-thread names ({e}). Analysis will use indices.")

    # 5. Collect Data
    print(f"\nCollecting {args.num_episodes} episodes for PPO Agent...")
    ppo_trajectories = analyzer.collect_data(
        env, 
        agent, 
        num_episodes=args.num_episodes, 
        deterministic=True,
        extract_bp_obs_func=extract_bp_features
    )
    
    print(f"Collecting {args.num_episodes} episodes for Random Baseline...")
    random_trajectories = analyzer.collect_data(
        env, 
        baseline_agent, 
        num_episodes=args.num_episodes, 
        deterministic=False,
        extract_bp_obs_func=extract_bp_features
    )
    
    # 6. Run Analyses
    print("\n[Analysis] BP Feature Usage (PPO)")
    analyzer.analyze_bp_feature_usage(ppo_trajectories, feature_names=bthread_names, filter_by_activation_and_deviation=True)
    
    print("\n[Analysis] Reward Correlations (PPO)")
    analyzer.compute_correlations(ppo_trajectories)
    
    print("\n[Analysis] PCA of BP States")
    analyzer.plot_dimensionality_reduction(ppo_trajectories, method='pca')
    
    print("\n[Analysis] PCA Loadings (Interpreting Groups)")
    analyzer.analyze_pca_loadings(ppo_trajectories, feature_names=bthread_names)
    
    print("\n[Analysis] Comparing Failures vs Baseline")
    analyzer.analyze_failures(agent, baseline_agent, env, num_episodes=10)
    
    print(f"\nDone! All results saved to: {os.path.abspath(args.output_dir)}")

if __name__ == "__main__":
    main()