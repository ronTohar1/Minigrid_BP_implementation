import pandas as pd
import os
import numpy as np

def create_latex_table(csv_path, output_path):
    """
    Create a LaTeX table from CSV with best values in each column highlighted in bold.
    """
    # Read the CSV file
    df = pd.read_csv(csv_path)
    
    # Check if this is PPO_BUP and use custom columns
    if 'PPO_BUP' in csv_path:
        # Custom columns for PPO_BUP
        columns = [
            'Observation Type', 'Steps to 0.3', 'Steps to 0.4',
            'Performance @ 1M', 'Performance @ 3M', 'Performance @ 5M', 'Percent Runs > 0.8'
        ]
        minimize_columns = ['S to 0.3', 'S to 0.4']
        maximize_columns = ['R @ 1M', 'R @ 3M', 'R @ 5M', '\\% Runs $>$ 0.8']
        
        # Update the column names for LaTeX header
        latex_columns = [
            'Observation Type', 'S to 0.3', 'S to 0.4',
            'R @ 1M', 'R @ 3M', 'R @ 5M', '\\% Runs $>$ 0.8'
        ]
    elif 'PPO_UP' in csv_path:
        # Custom columns for PPO_UP
        columns = [
            'Observation Type', 'Steps to 0.5', 'Steps to 0.9',
            'Performance @ 1M', 'Performance @ 3M', 'Performance @ 5M', 'Percent Runs > 0.8'
        ]
        minimize_columns = ['S to 0.5', 'S to 0.9']
        maximize_columns = ['R @ 1M', 'R @ 3M', 'R @ 5M', '\\% Runs $>$ 0.8']
        
        # Update the column names for LaTeX header
        latex_columns = [
            'Observation Type', 'S to 0.5', 'S to 0.9',
            'R @ 1M', 'R @ 3M', 'R @ 5M', '\\% Runs $>$ 0.8'
        ]
    else:
        # Use the actual column names from the CSV for other tables
        columns = [
            'Observation Type', 'Steps to 0.2', 'Steps to 0.3', 'Steps to 0.4',
            'Steps to 0.5', 'Steps to 0.9', 'Performance @ 1M', 'Performance @ 3M', 'Performance @ 5M', 'Percent Runs > 0.8'
        ]
        minimize_columns = ['S to 0.2', 'S to 0.3', 'S to 0.4', 'S to 0.5', 'S to 0.9']
        maximize_columns = ['R @ 1M', 'R @ 3M', 'R @ 5M', '\\% Runs $>$ 0.8']
        
        # Update the column names for LaTeX header
        latex_columns = [
            'Observation Type', 'S to 0.2', 'S to 0.3', 'S to 0.4',
            'S to 0.5', 'S to 0.9', 'R @ 1M', 'R @ 3M', 'R @ 5M', '\\% Runs $>$ 0.8'
        ]

    selected_data = df[columns].copy()
    selected_data.columns = latex_columns
    
    # Function to extract numeric values for comparison
    def extract_numeric(value):
        if value == '∞' or value == 'Never':
            return float('inf')
        try:
            # Handle e5, e3 notation
            if 'e5' in str(value):
                return float(str(value).replace('e5', '')) * 1e5
            elif 'e3' in str(value):
                return float(str(value).replace('e3', '')) * 1e3
            else:
                return float(value)
        except:
            return float('inf')
    
    # Find best values for each column using the selected_data
    best_values = {}
    
    for col in minimize_columns:
        if col in selected_data.columns:
            numeric_values = selected_data[col].apply(extract_numeric)
            best_values[col] = numeric_values.min()
    
    for col in maximize_columns:
        if col in selected_data.columns:
            # Remove % sign for percentage columns
            if col == '\\% Runs $>$ 0.8':
                numeric_values = selected_data[col].str.replace('%', '').astype(float)
            else:
                numeric_values = selected_data[col].astype(float)
            best_values[col] = numeric_values.max()
    
    # Function to clean up negative zero values
    def clean_value(value):
        """Convert negative zero to positive zero"""
        if isinstance(value, (int, float)) and value == 0:
            return 0
        return value
    
    # Function to format cell value with bold if it's the best
    def format_cell(value, column):
        # Clean negative zero values
        value = clean_value(value)

        # For performance columns, if value > 0.9, display '$>0.9$'
        perf_cols = ['R @ 1M', 'R @ 3M', 'R @ 5M']
        if column in perf_cols:
            try:
                if value == '$>0.9$':
                    pass
                else:
                    v = float(value)
                    if v > 0.9:
                        value = '$>0.9$'
            except Exception:
                pass

        if column not in best_values:
            # Replace infinity symbol with LaTeX command
            if str(value) == '∞':
                return '$\\infty$'  # or use 'Never' if you prefer text
            return str(value)

        if column in minimize_columns:
            numeric_val = extract_numeric(value)
            if numeric_val == best_values[column] and numeric_val != float('inf'):
                # Replace infinity symbol with LaTeX command
                if str(value) == '∞':
                    return f"\\textbf{{$\\infty$}}"  # or use '\\textbf{{Never}}' if you prefer text
                return f"\\textbf{{{value}}}"
        elif column in maximize_columns:
            # For performance columns, check if any value is $>0.9$
            if column in perf_cols:
                has_greater_than_09 = any('$>0.9$' in str(x) for x in selected_data[column])
                if has_greater_than_09:
                    # If $>0.9$ exists, only bold $>0.9$ values
                    if value == '$>0.9$':
                        return f"\\textbf{{$>0.9$}}"
                    else:
                        return str(value)
                else:
                    # If no $>0.9$, bold the best numeric value
                    try:
                        numeric_val = float(value)
                        if numeric_val == best_values[column]:
                            return f"\\textbf{{{value}}}"
                    except:
                        pass
            elif column == '\\% Runs $>$ 0.8':
                numeric_val = float(str(value).replace('%', ''))
                if numeric_val == best_values[column]:
                    return f"\\textbf{{{value}}}"
            else:
                try:
                    numeric_val = float(value)
                    if numeric_val == best_values[column]:
                        return f"\\textbf{{{value}}}"
                except:
                    pass

        # Replace infinity symbol with LaTeX command
        if str(value) == '∞':
            return '$\\infty$'  # or use 'Never' if you prefer text
        return str(value)
    
    # Define the columns we want to keep and their display names
    columns_mapping = {
        'Observation Type': 'Observation Type',
        'Early Slope': 'Early Slope',
        'Steps to 0.2': 'Steps to 0.2',
        'Steps to 0.3': 'Steps to 0.3',
        'Steps to 0.4': 'Steps to 0.4',
        'Steps to 0.5': 'Steps to 0.5',
        'Steps to 0.9': 'Steps to 0.9',
        'Performance @ 1M': 'Perf @ 1M',
        'Performance @ 3M': 'Perf @ 3M',
        'Performance @ 5M': 'Perf @ 5M',
        'Percent Runs > 0.8': '\\% Runs > 0.8'
    }
    
    # Select and rename columns
    # selected_data = df[list(columns_mapping.keys())].copy() # This line is no longer needed
    # selected_data.columns = list(columns_mapping.values()) # This line is no longer needed
    
    # Update the column names for LaTeX header
    # latex_columns = [ # This line is no longer needed
    #     'Observation Type', 'Early Slope', 'Steps to 0.2', 'Steps to 0.3', 'Steps to 0.4',
    #     'Steps to 0.5', 'Steps to 0.9', 'Performance @ 1M', 'Performance @ 3M', 'Performance @ 5M', 'Percent Runs $>$ 0.8'
    # ]
    # selected_data.columns = latex_columns
    
    # Update the column lists for formatting
    # minimize_columns = [ # This line is no longer needed
    #     'Steps to 0.2', 'Steps to 0.3', 'Steps to 0.4', 'Steps to 0.5', 'Steps to 0.9'
    # ]
    # maximize_columns = [ # This line is no longer needed
    #     'Early Slope', 'Perf @ 1M', 'Perf @ 3M', 'Perf @ 5M', 'Runs > 0.8'
    # ]
    
    # Generate LaTeX table
    latex_lines = []
    latex_lines.append("\\begin{table}[h]")
    latex_lines.append("\\centering")
    latex_lines.append("\\resizebox{\\textwidth}{!}{%")
    latex_lines.append(f"\\begin{{tabular}}{{l{'r' * (len(selected_data.columns) - 1)}}}")
    latex_lines.append("\\toprule")
    
    # Header row
    header = " & ".join(selected_data.columns)
    latex_lines.append(header + " \\\\")
    latex_lines.append("\\midrule")
    
    # Data rows
    for _, row in selected_data.iterrows():
        formatted_row = []
        for col in selected_data.columns:
            formatted_value = format_cell(row[col], col)
            # Escape % symbol for LaTeX
            formatted_value = formatted_value.replace('%', '\\%')
            formatted_row.append(formatted_value)
        latex_lines.append(" & ".join(formatted_row) + " \\\\")
    
    latex_lines.append("\\bottomrule")
    latex_lines.append("\\end{tabular}%")
    latex_lines.append("}")
    
    # Create detailed captions based on the environment
    if 'PPO_BUP' in csv_path:
        caption = "PPO BUP Performance Analysis across observation types. S to 0.3/0.4: number of steps to reach mean reward of 0.3/0.4. R @ 1M/3M/5M: mean reward at 1M/3M/5M steps. \\% Runs $>$ 0.8: percentage of runs that achieved mean reward $>$ 0.8."
    elif 'PPO_UP' in csv_path:
        caption = "PPO UP Performance Analysis across observation types. S to 0.5/0.9: number of steps to reach mean reward of 0.5/0.9. R @ 1M/3M/5M: mean reward at 1M/3M/5M steps. \\% Runs $>$ 0.8: percentage of runs that achieved mean reward $>$ 0.8."
    else:
        caption = os.path.basename(csv_path).replace('_table.csv', '').replace('_', ' ') + " Performance Analysis across observation types. S to X: number of steps to reach mean reward of X. R @ XM: mean reward at XM steps. \\% Runs $>$ 0.8: percentage of runs that achieved mean reward $>$ 0.8."
    
    latex_lines.append(f"\\caption{{{caption}}}")
    latex_lines.append("\\label{tab:" + os.path.basename(csv_path).replace('_table.csv', '').lower().replace('_', '') + "}")
    latex_lines.append("\\end{table}")
    
    # Write to file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(latex_lines))
    
    print(f"LaTeX table created: {output_path}")

def main():
    """
    Create LaTeX tables for both PPO_UP and PPO_BUP.
    """
    # Create final_tables directory if it doesn't exist
    os.makedirs("final_tables", exist_ok=True)
    
    # Process both tables
    tables = ['PPO_UP', 'PPO_BUP']
    
    for table_name in tables:
        csv_path = f"final_tables/{table_name}_table.csv"
        latex_path = f"final_tables/{table_name}_table.tex"
        
        if os.path.exists(csv_path):
            create_latex_table(csv_path, latex_path)
        else:
            print(f"Warning: {csv_path} not found!")

if __name__ == "__main__":
    main() 