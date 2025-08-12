# analyze_breadth_test.py
import cudf
import matplotlib.pyplot as plt
import numpy as np
import os
import seaborn as sns

# Set a style for the plots
sns.set_theme(style="whitegrid")

def analyze_results(file_path):
    """
    Loads breadth test results, calculates performance metrics, and generates plots.
    """
    if not os.path.exists(file_path):
        print(f"Error: The file '{file_path}' was not found. Please run breadth_test.py first.")
        return

    print(f"Loading results from {file_path}...")
    try:
        # Load the combined results file
        results_gdf = cudf.read_parquet(file_path)
    except Exception as e:
        print(f"An error occurred while loading the file: {e}")
        return

    # Convert to pandas for plotting as matplotlib/seaborn don't work directly with cuDF
    results_df = results_gdf.to_pandas()
    print("Data loaded successfully. Head of the data:")
    print(results_df.head())

    # 1. Calculate MSE for both estimators
    # Mean Squared Error (MSE) is Bias^2 + Variance
    results_df['mse_opt'] = results_df['bias_opt']**2 + results_df['var_opt']
    results_df['mse_cv'] = results_df['bias_cv']**2 + results_df['var_cv']

    # 2. Calculate the differences in performance
    results_df['bias_abs_diff'] = np.abs(results_df['bias_opt'] - results_df['bias_cv'])
    results_df['variance_diff'] = results_df['var_cv'] - results_df['var_opt']
    results_df['mse_diff'] = results_df['mse_cv'] - results_df['mse_opt']

    # 3. Create a new variable for the ratio of variances
    results_df['var_ratio'] = results_df['true_var1'] / results_df['true_var2']
    results_df['var_ratio_log'] = np.log10(results_df['var_ratio'])
    
    print("\n--- Summary of Performance Differences ---")
    print(results_df[['bias_abs_diff', 'variance_diff', 'mse_diff']].describe())

    # --- Plotting the results ---
    
    # Set up the figure and axes
    fig, axes = plt.subplots(3, 1, figsize=(12, 18), dpi=100)
    fig.suptitle('Analysis of Estimator Performance Differences', fontsize=16, y=1.02)

    # Plot 1: Difference in MSE vs. Sample Size
    # Use a violin plot to show the distribution of MSE differences for each sample size
    sns.violinplot(
        x='sample_size', 
        y='mse_diff', 
        data=results_df, 
        ax=axes[0], 
        palette='viridis'
    )
    axes[0].set_title('MSE Difference (CV - Optimal) vs. Sample Size')
    axes[0].set_xlabel('Sample Size')
    axes[0].set_ylabel('MSE Difference')
    axes[0].axhline(0, color='red', linestyle='--', linewidth=1)
    axes[0].set_yscale('symlog') # Use a symmetrical log scale for better visibility around zero
    
    # Plot 2: Difference in Variance vs. Ratio of Variances
    # This plot will show how the performance gap widens when the variance ratio is extreme
    sns.scatterplot(
        x='var_ratio_log', 
        y='variance_diff', 
        hue='sample_size', 
        data=results_df, 
        ax=axes[1],
        alpha=0.6,
        palette='plasma'
    )
    axes[1].set_title('Variance Difference (CV - Optimal) vs. Log Ratio of Variances')
    axes[1].set_xlabel('Log10(Variance Ratio: $var_1/var_2$)')
    axes[1].set_ylabel('Variance Difference')
    axes[1].axhline(0, color='red', linestyle='--', linewidth=1)
    axes[1].set_yscale('symlog')
    
    # Plot 3: Difference in MSE vs. Sample Size and Variance Ratio (using facets)
    # A more detailed view showing the interaction of these two parameters
    g = sns.FacetGrid(
        results_df, 
        col="sample_size", 
        col_wrap=3, 
        height=4, 
        sharey=False
    )
    g.map(
        sns.scatterplot, 
        "var_ratio_log", 
        "mse_diff", 
        alpha=0.6, 
        s=10
    )
    g.set_axis_labels("Log10(Var Ratio)", "MSE Difference")
    g.fig.suptitle('MSE Difference by Sample Size and Variance Ratio', y=1.02)
    g.add_legend()
    plt.subplots_adjust(top=0.9)
    plt.show()

if __name__ == '__main__':
    OUTPUT_DIR = 'batches'
    FINAL_FILE_NAME = 'final_combined_results.parquet'
    FILE_PATH = os.path.join(OUTPUT_DIR, FINAL_FILE_NAME)
    
    analyze_results(FILE_PATH)