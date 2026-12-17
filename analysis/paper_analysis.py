import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Optional, Callable, Union

# Try importing sklearn for dimensionality reduction
try:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not found. PCA and t-SNE functions will be disabled.")

class PaperAnalysis:
    """
    A toolkit for generating plots and analysis for the BPRL ICML paper.
    Handles data collection, feature analysis, ablation studies, and performance metrics.
    """
    
    def __init__(self, save_dir: str = "paper_results"):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        # Set plotting style for publication quality
        sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
        
    def collect_data(self, 
                     env, 
                     agent, 
                     num_episodes: int = 100, 
                     deterministic: bool = True,
                     extract_bp_obs_func: Optional[Callable] = None) -> List[Dict[str, Any]]:
        """
        Runs evaluation episodes and collects trajectories.
        
        Args:
            env: The gym/gymnasium environment.
            agent: The trained agent (must have predict(obs) or __call__(obs)).
            num_episodes: Number of episodes to run.
            deterministic: Whether to use deterministic actions.
            extract_bp_obs_func: Optional function to extract BP vector from observation 
                                 if obs is a dict or contains other data.
        
        Returns:
            List of trajectory dictionaries containing 'bp_obs', 'rewards', 'success'.
        """
        trajectories = []
        print(f"Collecting data for {num_episodes} episodes...")
        
        for i in range(num_episodes):
            obs, _ = env.reset()
            done = False
            truncated = False
            
            traj = {
                "bp_obs": [],
                "rewards": [],
                "success": False
            }
            
            while not (done or truncated):
                # Extract BP observation
                if extract_bp_obs_func:
                    bp_obs = extract_bp_obs_func(obs)
                else:
                    bp_obs = obs
                
                # Ensure flat numpy array
                if isinstance(bp_obs, (list, tuple)):
                    bp_obs = np.array(bp_obs)
                if len(bp_obs.shape) > 1:
                    bp_obs = bp_obs.flatten()
                    
                traj["bp_obs"].append(bp_obs)
                
                # Agent prediction
                if hasattr(agent, "predict"):
                    # Stable Baselines3 style
                    action, _ = agent.predict(obs, deterministic=deterministic)
                else:
                    # Callable style
                    action = agent(obs)
                
                if isinstance(action, np.ndarray):
                    action = action.item()
                
                obs, reward, done, truncated, _ = env.step(action)
                traj["rewards"].append(reward)
            
            # Heuristic for success: positive total reward
            traj["success"] = sum(traj["rewards"]) > 0
            traj["bp_obs"] = np.array(traj["bp_obs"])
            traj["rewards"] = np.array(traj["rewards"])
            trajectories.append(traj)
            
        return trajectories

    def analyze_bp_feature_usage(self, trajectories: List[Dict], feature_names: List[str] = None, filter_by_activation_and_deviation: bool = False):
        """
        Tracks which BP features are actually used (mean activation).
        """
        all_obs = np.concatenate([t["bp_obs"] for t in trajectories], axis=0)
        mean_activation = np.mean(all_obs, axis=0)
        std_activation = np.std(all_obs, axis=0)
        
        # Plot
        plt.figure(figsize=(12, 6))
        x = range(len(mean_activation))
        plt.bar(x, mean_activation, yerr=std_activation, capsize=2)
        plt.title("BP Feature Usage (Mean Activation ± Std)")
        plt.xlabel("BP Feature Index")
        plt.ylabel("Activation")
        
        if feature_names and len(feature_names) == len(mean_activation):
            plt.xticks(x, feature_names, rotation=90)
        elif feature_names:
            print(f"Warning: Feature names count ({len(feature_names)}) does not match feature dimension ({len(mean_activation)}). Names omitted from plot.")
            
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, "bp_feature_usage.png"))
        plt.close()
        
        # Print usage stats if names are available
        if feature_names:
            print("\n--- BP Feature Usage Analysis ---")
            usage = list(zip(feature_names, mean_activation, std_activation))

            if filter_by_activation_and_deviation:
                mean_act_threshold = np.mean(mean_activation)
                std_act_threshold = np.mean(std_activation)
                
                filtered_usage = [u for u in usage if u[1] > mean_act_threshold and u[2] > std_act_threshold]
                
                # Sort by activation descending
                filtered_usage.sort(key=lambda x: x[1], reverse=True)
                
                print("B-Threads with High Activation and Deviation:")
                for name, mean_act, std_act in filtered_usage:
                    print(f"  {name}: mean={mean_act:.4f}, std={std_act:.4f}")
            else:
                # Sort by activation descending
                usage.sort(key=lambda x: x[1], reverse=True)
                
                print("Top 10 Most Active B-Threads (Mean Activation):")
                for name, act, std in usage[:10]:
                    print(f"  {name}: {act:.4f}")

            print(f"Total features: {len(usage)}")

        # Return indices of unused features (always 0)
        unused_indices = np.where(mean_activation == 0)[0]
        print(f"Unused features indices: {unused_indices}")
        return mean_activation

    def compute_correlations(self, trajectories: List[Dict]):
        """
        Computes correlation between BP-obs dimensions and episode rewards.
        """
        # Aggregate per episode: mean feature activation vs total reward
        ep_features = []
        ep_rewards = []
        
        for t in trajectories:
            ep_features.append(np.mean(t["bp_obs"], axis=0))
            ep_rewards.append(np.sum(t["rewards"]))
            
        ep_features = np.array(ep_features)
        ep_rewards = np.array(ep_rewards)
        
        correlations = []
        num_features = ep_features.shape[1]
        
        for i in range(num_features):
            # Avoid division by zero if feature is constant
            if np.std(ep_features[:, i]) > 1e-9:
                corr = np.corrcoef(ep_features[:, i], ep_rewards)[0, 1]
            else:
                corr = 0.0
            correlations.append(corr)
            
        # Plot
        plt.figure(figsize=(12, 6))
        colors = ['red' if c < 0 else 'blue' for c in correlations]
        plt.bar(range(num_features), correlations, color=colors)
        plt.title("Correlation: BP Features vs Episode Reward")
        plt.xlabel("BP Feature Index")
        plt.ylabel("Pearson Correlation")
        plt.axhline(0, color='black', linewidth=0.8)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, "bp_reward_correlation.png"))
        plt.close()

    def plot_dimensionality_reduction(self, trajectories: List[Dict], method: str = 'pca'):
        """
        Plots t-SNE or PCA of BP observations.
        """
        if not SKLEARN_AVAILABLE:
            return

        # Flatten all steps
        all_obs = np.concatenate([t["bp_obs"] for t in trajectories], axis=0)
        
        # Create labels for time progress (0.0 to 1.0)
        time_progress = []
        for t in trajectories:
            length = len(t["bp_obs"])
            time_progress.extend(np.linspace(0, 1, length))
        time_progress = np.array(time_progress)
        
        # Subsample if dataset is too large (>5000 points)
        if len(all_obs) > 5000:
            idx = np.random.choice(len(all_obs), 5000, replace=False)
            all_obs = all_obs[idx]
            time_progress = time_progress[idx]
            
        if method.lower() == 'pca':
            reducer = PCA(n_components=2)
        elif method.lower() == 'tsne':
            reducer = TSNE(n_components=2, init='pca', learning_rate='auto')
        else:
            raise ValueError("Method must be 'pca' or 'tsne'")
            
        embedded = reducer.fit_transform(all_obs)
        
        plt.figure(figsize=(10, 8))
        sc = plt.scatter(embedded[:, 0], embedded[:, 1], c=time_progress, cmap='viridis', alpha=0.5, s=10)
        plt.colorbar(sc, label="Episode Progress (0=Start, 1=End)")
        plt.title(f"{method.upper()} of BP Observations")
        plt.xlabel("Component 1")
        plt.ylabel("Component 2")
        plt.savefig(os.path.join(self.save_dir, f"bp_obs_{method}.png"))
        plt.close()

    def analyze_pca_loadings(self, trajectories: List[Dict], feature_names: List[str] = None):
        """
        Analyzes which features contribute most to the principal components.
        """
        if not SKLEARN_AVAILABLE or not feature_names:
            print("Skipping PCA loading analysis (sklearn missing or no feature names).")
            return
            
        if len(feature_names) != trajectories[0]["bp_obs"].shape[0]:
            print(f"Warning: Feature names count ({len(feature_names)}) does not match feature dimension ({trajectories[0]['bp_obs'].shape[0]}). Skipping PCA loading interpretation.")
            return

        all_obs = np.concatenate([t["bp_obs"] for t in trajectories], axis=0)
        pca = PCA(n_components=2)
        pca.fit(all_obs)
        
        print("\n--- PCA Component Interpretation ---")
        print(f"Explained Variance Ratio: {pca.explained_variance_ratio_}")
        
        for i, comp in enumerate(pca.components_):
            print(f"\nPrincipal Component {i+1} (PC{i+1}):")
            # Sort indices by value
            indices = np.argsort(comp)
            
            print("  Top Positive Contributors (High value pushes point to Positive side):")
            for idx in indices[-5:][::-1]:
                print(f"    {feature_names[idx]}: {comp[idx]:.4f}")
                
            print("  Top Negative Contributors (High value pushes point to Negative side):")
            for idx in indices[:5]:
                print(f"    {feature_names[idx]}: {comp[idx]:.4f}")

    def plot_activation_patterns(self, trajectories: List[Dict]):
        """
        Plots average activation patterns for successful vs failed episodes.
        """
        success_obs = [t["bp_obs"] for t in trajectories if t["success"]]
        fail_obs = [t["bp_obs"] for t in trajectories if not t["success"]]
        
        if not success_obs or not fail_obs:
            print("Cannot plot activation patterns: Need both successful and failed episodes.")
            return

        # Concatenate and compute mean
        mean_success = np.mean(np.concatenate(success_obs, axis=0), axis=0)
        mean_fail = np.mean(np.concatenate(fail_obs, axis=0), axis=0)
        
        # Prepare DataFrame for Seaborn
        num_features = len(mean_success)
        df = pd.DataFrame({
            'Feature': list(range(num_features)) * 2,
            'Activation': np.concatenate([mean_success, mean_fail]),
            'Outcome': ['Success'] * num_features + ['Failure'] * num_features
        })
        
        plt.figure(figsize=(14, 6))
        sns.barplot(data=df, x='Feature', y='Activation', hue='Outcome')
        plt.title("Average BP Feature Activation: Success vs Failure")
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, "activation_success_vs_fail.png"))
        plt.close()
        
        # Plot Difference
        diff = mean_success - mean_fail
        plt.figure(figsize=(14, 6))
        plt.bar(range(num_features), diff, color=['g' if x > 0 else 'r' for x in diff])
        plt.title("Activation Difference (Success - Failure)")
        plt.xlabel("BP Feature Index")
        plt.ylabel("Difference")
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, "activation_difference.png"))
        plt.close()

    def visualize_trajectory(self, trajectory: Dict, episode_id: int = 0):
        """
        Visualizes a single trajectory as a heatmap of BP states over time.
        """
        bp_obs = trajectory["bp_obs"] # (T, Features)
        
        plt.figure(figsize=(12, 8))
        # Transpose so time is on X axis
        sns.heatmap(bp_obs.T, cmap="YlGnBu", cbar_kws={'label': 'State/Activation'})
        plt.title(f"BP State Trajectory (Episode {episode_id})")
        plt.xlabel("Time Step")
        plt.ylabel("BP Feature Index")
        plt.savefig(os.path.join(self.save_dir, f"trajectory_heatmap_ep{episode_id}.png"))
        plt.close()

    def analyze_failures(self, bp_agent, baseline_agent, env, num_episodes: int = 50):
        """
        Identifies episodes where BP agent fails but Baseline succeeds.
        """
        discrepancies = []
        
        print("Analyzing failure cases...")
        for i in range(num_episodes):
            seed = int(i) # Ensure deterministic seeds
            
            # Run BP Agent
            obs, _ = env.reset(seed=seed)
            done = False
            truncated = False
            bp_reward = 0
            while not (done or truncated):
                if hasattr(bp_agent, "predict"):
                    action, _ = bp_agent.predict(obs, deterministic=True)
                else:
                    action = bp_agent(obs)
                if isinstance(action, np.ndarray):
                    action = action.item()
                obs, reward, done, truncated, _ = env.step(action)
                bp_reward += reward
                
            # Run Baseline Agent
            obs, _ = env.reset(seed=seed)
            done = False
            truncated = False
            base_reward = 0
            while not (done or truncated):
                if hasattr(baseline_agent, "predict"):
                    action, _ = baseline_agent.predict(obs, deterministic=True)
                else:
                    action = baseline_agent(obs)
                if isinstance(action, np.ndarray):
                    action = action.item()
                obs, reward, done, truncated, _ = env.step(action)
                base_reward += reward
                
            if bp_reward <= 0 and base_reward > 0:
                discrepancies.append(seed)
                
        print(f"Found {len(discrepancies)} episodes where BP failed but Baseline succeeded. Seeds: {discrepancies}")
        return discrepancies

    def ablation_analysis(self, env, agent, num_episodes: int = 20, extract_bp_obs_func=None):
        """
        Analyzes feature importance by zeroing out features one by one and measuring performance drop.
        """
        # Baseline
        base_rewards = []
        for _ in range(num_episodes):
            obs, _ = env.reset()
            done = False
            truncated = False
            ep_ret = 0
            while not (done or truncated):
                if extract_bp_obs_func: obs = extract_bp_obs_func(obs)
                if hasattr(agent, "predict"):
                    action, _ = agent.predict(obs, deterministic=True)
                else:
                    action = agent(obs)
                if isinstance(action, np.ndarray):
                    action = action.item()
                obs, reward, done, truncated, _ = env.step(action)
                ep_ret += reward
            base_rewards.append(ep_ret)
        mean_base = np.mean(base_rewards)
        
        # Get feature dim
        obs, _ = env.reset()
        if extract_bp_obs_func: obs = extract_bp_obs_func(obs)
        obs = np.array(obs).flatten()
        feat_dim = len(obs)
        
        drops = []
        print(f"Running ablation for {feat_dim} features...")
        
        for i in range(feat_dim):
            ablated_rewards = []
            for _ in range(num_episodes):
                obs, _ = env.reset()
                done = False
                truncated = False
                ep_ret = 0
                while not (done or truncated):
                    if extract_bp_obs_func: obs = extract_bp_obs_func(obs)
                    
                    # Mask feature
                    obs_masked = np.array(obs).flatten().copy()
                    obs_masked[i] = 0
                    
                    if hasattr(agent, "predict"):
                        action, _ = agent.predict(obs_masked, deterministic=True)
                    else:
                        action = agent(obs_masked)
                        
                    if isinstance(action, np.ndarray):
                        action = action.item()
                    obs, reward, done, truncated, _ = env.step(action)
                    ep_ret += reward
                ablated_rewards.append(ep_ret)
            
            drop = mean_base - np.mean(ablated_rewards)
            drops.append(drop)
            
        # Plot
        plt.figure(figsize=(12, 6))
        plt.bar(range(feat_dim), drops)
        plt.title("Feature Importance (Reward Drop upon Ablation)")
        plt.xlabel("BP Feature Index")
        plt.ylabel("Performance Drop")
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, "ablation_importance.png"))
        plt.close()

    def plot_learning_metrics(self, log_data: List[Dict[str, Any]]):
        """
        Computes and plots steps to 90%, cumulative regret, and median performance.
        
        Args:
            log_data: List of dicts, each containing:
                      {'method': str, 'steps': List[int], 'rewards': List[float]}
        """
        stats = []
        plt.figure(figsize=(10, 6))
        
        for entry in log_data:
            method = entry['method']
            steps = np.array(entry['steps'])
            rewards = np.array(entry['rewards'])
            
            # Plot curve
            plt.plot(steps, rewards, label=method, linewidth=2)
            
            # Metrics
            max_perf = np.max(rewards)
            final_perf = np.median(rewards[-10:]) # Median of last 10 data points
            
            # Steps to 90%
            threshold = 0.9 * max_perf
            reached_indices = np.where(rewards >= threshold)[0]
            steps_90 = steps[reached_indices[0]] if len(reached_indices) > 0 else np.nan
            
            # Cumulative Regret (assuming max_perf is the optimal return)
            # Regret = Sum(Optimal - Actual)
            regret = np.sum(max_perf - rewards)
            
            stats.append({
                "Method": method,
                "Steps to 90%": steps_90,
                "Cumulative Regret": regret,
                "Median Final Reward": final_perf
            })
            
        plt.title("Learning Curves")
        plt.xlabel("Timesteps")
        plt.ylabel("Average Reward")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(self.save_dir, "learning_curves_comparison.png"))
        plt.close()
        
        # Save stats table
        df = pd.DataFrame(stats)
        print("\nPerformance Metrics:")
        print(df)
        df.to_csv(os.path.join(self.save_dir, "performance_metrics.csv"), index=False)

if __name__ == "__main__":
    # Example Usage
    print("This is a library file. Import `PaperAnalysis` to use in your evaluation scripts.")
    print("Example:")
    print("  from minigrid_implementation.paper_analysis import PaperAnalysis")
    print("  analyzer = PaperAnalysis()")
    print("  trajs = analyzer.collect_data(env, agent)")
    print("  analyzer.analyze_bp_feature_usage(trajs)")

    # analyzer = PaperAnalysis()
    # env = 
    # trajs = analyzer.collect_data(env=None, agent=None, num_episodes=10)  # Replace None with actual env and agent