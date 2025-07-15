import pandas as pd
import os

def process_ppo_tables():
    """
    Process PPO performance analysis CSV and create separate tables for PPO_UP and PPO_BUP environments.
    """
    # Read the CSV file
    csv_path = "./figures/ppo_performance_analysis.csv"
    
    if not os.path.exists(csv_path):
        print(f"Error: File {csv_path} not found!")
        return
    
    # Load the data
    df = pd.read_csv(csv_path)
    
    
    # Create final_tables directory if it doesn't exist
    os.makedirs("final_tables", exist_ok=True)
    
    # Define the columns we want to keep and their display names
    columns_mapping = {
        'Config': 'Observation Type',
        'Early Slope': 'Early Slope',
        'Steps to 0.2': 'Steps to 0.2',
        'Steps to 0.3': 'Steps to 0.3',
        'Steps to 0.4': 'Steps to 0.4',
        'Steps to 0.5': 'Steps to 0.5',
        'Steps to 0.9': 'Steps to 0.9',
        'Perf @ 1M': 'Performance @ 1M',
        'Perf @ 3M': 'Performance @ 3M',
        'Perf @ 5M': 'Performance @ 5M',
        'Runs > 0.8': 'Percent Runs > 0.8'
    }
    
    # Process each environment
    environments = ['PPO_UP', 'PPO_BUP']
    
    for env in environments:
        print(f"Processing {env}...")
        
        # Filter data for this environment
        env_data = df[df['Environment'] == env].copy()
        
        if env_data.empty:
            print(f"No data found for {env}")
            continue
        
        # Select and rename columns
        selected_data = env_data[list(columns_mapping.keys())].copy()
        selected_data.columns = list(columns_mapping.values())
        
        # Format the data
        # Convert 'Never' to '∞' for steps columns and use e5/e3 notation for large numbers
        def format_steps(x):
            if x == 'Never':
                return '∞'
            try:
                val = float(x)
                if val >= 100000:
                    return f"{val/1e5:.1f}e5"
                elif val >= 1000:
                    return f"{val/1e3:.1f}e3"
                elif val > 0:
                    return f"{int(val)}"
                else:
                    return str(x)
            except Exception:
                return str(x)
        
        for col in ['Steps to 0.2', 'Steps to 0.3', 'Steps to 0.4', 'Steps to 0.5', 'Steps to 0.9']:
            if col in selected_data.columns:
                selected_data[col] = selected_data[col].apply(format_steps)
        
        # Format performance columns to 3 decimal places
        for col in ['Performance @ 1M', 'Performance @ 3M', 'Performance @ 5M']:
            if col in selected_data.columns:
                selected_data[col] = selected_data[col].apply(
                    lambda x: f"{x:.3f}" if isinstance(x, (int, float)) else str(x)
                )
        
        # Format percentage column to 1 decimal place
        if 'Percent Runs > 0.8' in selected_data.columns:
            selected_data['Percent Runs > 0.8'] = selected_data['Percent Runs > 0.8'].apply(
                lambda x: f"{x:.1f}%" if isinstance(x, (int, float)) else str(x)
            )
        
        # Format early slope to 3 decimal places
        if 'Early Slope' in selected_data.columns:
            selected_data['Early Slope'] = selected_data['Early Slope'].apply(
                lambda x: f"{x:.3f}" if isinstance(x, (int, float)) else str(x)
            )
        
        # Save to CSV
        output_path = f"final_tables/{env}_table.csv"
        selected_data.to_csv(output_path, index=False)
        
        # Also save as a nicely formatted text file
        text_path = f"final_tables/{env}_table.txt"
        with open(text_path, 'w', encoding='utf-8') as f:
            f.write(f"{env} Performance Analysis\n")
            f.write("=" * 50 + "\n\n")
            f.write(selected_data.to_string(index=False))
        
        print(f"Created {output_path}")
        print(f"Created {text_path}")
        
        # Display the table
        print(f"\n{env} Table:")
        print("=" * 50)
        print(selected_data.to_string(index=False))
        print("\n")

if __name__ == "__main__":
    process_ppo_tables()
