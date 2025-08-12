# breadth_test.py
import numpy as np
import cudf
import cupy as cp
from sklearn.model_selection import KFold
import multiprocessing
import sys
import time
import os # Import the os module

def run_simulation_gpu(params, random_state):
    """
    Runs a single simulation on the GPU to compare optimal vs. cross-validated estimator performance.
    """
    sample_size, mean, var1, var2, N = params
    
    # Use CuPy for all array operations
    cp.random.seed(random_state)
    
    # Calculate analytically optimal weights
    lambda1_opt = (1 / var1) / ((1 / var1) + (1 / var2))
    lambda2_opt = 1 - lambda1_opt
    
    # Use CuPy arrays for parallel simulation
    data1 = cp.random.normal(loc=mean, scale=cp.sqrt(var1), size=(N, sample_size))
    data2 = cp.random.normal(loc=mean, scale=cp.sqrt(var2), size=(N, sample_size))
    
    # Calculate means and variances across simulations
    mu1_hat = cp.mean(data1, axis=1)
    mu2_hat = cp.mean(data2, axis=1)
    
    # Analytically Optimal Estimator
    mu_opt_hat = lambda1_opt * mu1_hat + lambda2_opt * mu2_hat
    
    # Performance Analysis for Optimal Estimator
    bias_opt = cp.mean(mu_opt_hat) - mean
    variance_opt = cp.var(mu_opt_hat, ddof=1)
    
    # Cross-Validation Combined Estimator
    fold_estimates = []
    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
    
    for train_index, val_index in kf.split(cp.arange(sample_size)):
        data1_train, data1_val = data1[:, train_index], data1[:, val_index]
        data2_train, data2_val = data2[:, train_index], data2[:, val_index]
        
        sig1_sq_hat_train = cp.var(data1_train, axis=1, ddof=1) + 1e-9
        sig2_sq_hat_train = cp.var(data2_train, axis=1, ddof=1) + 1e-9
        
        lambda1_cv_train = (1 / sig1_sq_hat_train) / ((1 / sig1_sq_hat_train) + (1 / sig2_sq_hat_train))
        lambda2_cv_train = 1 - lambda1_cv_train
        
        mu1_hat_val = cp.mean(data1_val, axis=1)
        mu2_hat_val = cp.mean(data2_val, axis=1)
        
        mu_cv_hat_fold = lambda1_cv_train * mu1_hat_val + lambda2_cv_train * mu2_hat_val
        fold_estimates.append(mu_cv_hat_fold)
    
    # Final CV estimate is the average of fold estimates
    mu_cv_hat = cp.mean(cp.stack(fold_estimates), axis=0)
    
    # Performance Analysis for CV Estimator
    bias_cv = cp.mean(mu_cv_hat) - mean
    variance_cv = cp.var(mu_cv_hat, ddof=1)

    return (
        bias_opt.get().item(), 
        variance_opt.get().item(),
        bias_cv.get().item(), 
        variance_cv.get().item()
    )

##############################################################################################################################

def breadth_test_gpu_batched(num_simulations, sample_sizes, mean_range, var_range, random_state, parquet_file, batch_size=100):
    """
    Performs a breadth test using GPU parallel processing, saving results in batches
    to a Parquet file to manage memory.
    """
    if max(sample_sizes) < 5:
        raise ValueError("max_sample_size must be at least 5 for 5-fold cross-validation.")

    # Generate all tasks at the beginning
    tasks = []
    for sample_size in sample_sizes:
        for mean in mean_range:
            for var1 in var_range:
                for var2 in var_range:
                    tasks.append((sample_size, mean, var1, var2, num_simulations))

    print(f"Total number of tasks: {len(tasks)}")
    
    # Check if the file exists and remove it to start fresh
    if os.path.exists(parquet_file):
        os.remove(parquet_file)
        print(f"Removed existing file: {parquet_file}")

    # Process tasks in batches
    for i in range(0, len(tasks), batch_size):
        batch_tasks = tasks[i:i + batch_size]
        batch_results = []
        
        for j, task in enumerate(batch_tasks):
            # Use a unique seed per task
            result = run_simulation_gpu(task, random_state + i + j)
            batch_results.append(result)
            
        # Create a dictionary for the current batch
        data_dict = {
            'num_simulations': [],
            'sample_size': [],
            'true_mean': [],
            'true_var1': [],
            'true_var2': [],
            'bias_opt': [],
            'var_opt': [],
            'bias_cv': [],
            'var_cv': [],
            'bias_diff': [],
            'var_diff': []
        }

        # Populate the dictionary with results from the current batch
        for j, result in enumerate(batch_results):
            bias_opt, var_opt, bias_cv, var_cv = result
            params = batch_tasks[j]
            
            data_dict['num_simulations'].append(num_simulations)
            data_dict['sample_size'].append(params[0])
            data_dict['true_mean'].append(params[1])
            data_dict['true_var1'].append(params[2])
            data_dict['true_var2'].append(params[3])
            data_dict['bias_opt'].append(bias_opt)
            data_dict['var_opt'].append(var_opt)
            data_dict['bias_cv'].append(bias_cv)
            data_dict['var_cv'].append(var_cv)
            data_dict['bias_diff'].append(bias_opt - bias_cv)
            data_dict['var_diff'].append(var_opt - var_cv)
            
        # Create cuDF DataFrame from the batch results
        batch_gdf = cudf.DataFrame(data_dict)
        
        batch_gdf.to_parquet(f'{parquet_file}_batch{i}.parquet')
            
        # Explicitly clear memory after each batch
        del batch_gdf
        del data_dict
        del batch_results
        
        # Progress indicator
        sys.stdout.write(f"\rProgress: {i + len(batch_tasks)}/{len(tasks)} complete")
        sys.stdout.flush()
        
    print("\nSimulation complete!")

##############################################################################################################################

if __name__ == '__main__':
    # Example usage:
    NUM_SIMULATIONS = 10000

    MAX_MEAN = 100
    MEAN_STEP = 10

    MAX_VAR = 100
    VAR_STEP = 5

    # Sparse sample size range for better coverage
    SAMPLE_SIZES = [30, 50, 100, 250, 500, 750, 1000, 1500, 2000]

    RANDOM_STATE = 42

    # Directories
    PARQUET_FILE_PREFIX = 'batches/breadth_test_results'
    OUTPUT_DIR = 'batches'

    # Create the output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("Running GPU-accelerated breadth test...")
    start_time = time.time()

    # Run the breadth test with the updated parameters and batching
    breadth_test_gpu_batched(
        num_simulations=NUM_SIMULATIONS,
        sample_sizes=SAMPLE_SIZES,
        mean_range=np.arange(0, MAX_MEAN + 1, MEAN_STEP),
        var_range=np.arange(0.1, MAX_VAR + 1, VAR_STEP),
        random_state=42,
        parquet_file=PARQUET_FILE_PREFIX,
        batch_size=500 # Set a batch size that fits comfortably in memory
    )
    
    end_time = time.time()
    print(f"Time taken: {end_time - start_time:.2f} seconds")
    
    # List all the batch files and combine them
    print("\nCombining batch files...")
    
    # Use a list to store the DataFrames from each batch file
    list_of_dfs = []
    for batch_file_name in os.listdir(OUTPUT_DIR):
        if batch_file_name.startswith(os.path.basename(PARQUET_FILE_PREFIX)) and batch_file_name.endswith('.parquet'):
            file_path = os.path.join(OUTPUT_DIR, batch_file_name)
            list_of_dfs.append(cudf.read_parquet(file_path))
    
    # Combine all DataFrames in the list
    if list_of_dfs:
        combined_parquet_file = cudf.concat(list_of_dfs)
        final_file_name = f'{OUTPUT_DIR}/final_combined_results.parquet'
        combined_parquet_file.to_parquet(final_file_name)
        print(f"Combined data saved to {final_file_name}")
        
        # Load the final data from the Parquet file to verify
        final_df_verification = cudf.read_parquet(final_file_name)
        print("\nFinal Parquet file loaded. Head:")
        print(final_df_verification.head())
        print(f"\nTotal rows in file: {len(final_df_verification)}")
    else:
        print("No batch files found to combine.")