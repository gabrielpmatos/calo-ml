#!/usr/bin/env python3
"""
HTCondor job management and results collection for SpConv parameter sweeps
"""

import subprocess
import json
import pandas as pd
import argparse
import os
from pathlib import Path
import glob
import time

def run_command(cmd):
    """Run shell command and return output"""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return result.stdout.strip(), result.stderr.strip(), result.returncode
    except Exception as e:
        return "", str(e), 1

def check_job_status():
    """Check status of current HTCondor jobs"""
    print("Checking HTCondor job status...")
    
    stdout, stderr, returncode = run_command("condor_q -nobatch")
    if returncode == 0:
        print(stdout)
        
        # Parse job counts
        lines = stdout.split('\n')
        for line in lines:
            if 'jobs;' in line.lower():
                print(f"\nSummary: {line}")
    else:
        print(f"Error checking jobs: {stderr}")

def check_job_history():
    """Check recently completed jobs"""
    print("\nChecking recent job history...")
    
    stdout, stderr, returncode = run_command("condor_history -limit 50")
    if returncode == 0:
        lines = stdout.split('\n')
        print("Recent completed jobs:")
        for line in lines[:20]:  # Show first 20 lines
            if line.strip():
                print(line)
    else:
        print(f"Error checking history: {stderr}")

def collect_results(output_dir="output", results_file="sweep_results.csv"):
    """Collect results from all completed jobs"""
    print(f"\nCollecting results from {output_dir}...")
    
    # Find all sweep_results.json files
    json_files = glob.glob(f"{output_dir}/SpConv_SS3L_*/sweep_results.json")
    
    if not json_files:
        print("No results found!")
        return
    
    print(f"Found {len(json_files)} result files")
    
    # Collect all results
    all_results = []
    
    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                result = json.load(f)
                
            # Flatten the nested structure
            flat_result = {
                'job_id': result['job_id'],
                'test_accuracy': result['final_results']['test_accuracy'],
                'test_auc': result['final_results']['test_auc'],
                'final_train_loss': result['final_results']['final_train_loss'],
                'final_val_loss': result['final_results']['final_val_loss'],
                'epochs_trained': result['final_results']['epochs_trained'],
                **result['hyperparameters']  # Unpack hyperparameters
            }
            
            all_results.append(flat_result)
            
        except Exception as e:
            print(f"Error reading {json_file}: {e}")
    
    if not all_results:
        print("No valid results found!")
        return
    
    # Create DataFrame and save
    df = pd.DataFrame(all_results)
    df = df.sort_values('test_auc', ascending=False)
    
    df.to_csv(results_file, index=False)
    print(f"Results saved to {results_file}")
    
    # Print summary
    print(f"\nResults Summary:")
    print(f"Total jobs: {len(all_results)}")
    print(f"Best AUC: {df['test_auc'].max():.4f}")
    print(f"Mean AUC: {df['test_auc'].mean():.4f}")
    print(f"Std AUC: {df['test_auc'].std():.4f}")
    
    # Show top 5 results
    print(f"\nTop 5 performing configurations:")
    print(df[['job_id', 'test_auc', 'test_accuracy', 'learning_rate', 'alpha', 'beta', 'optimizer']].head())
    
    return df

def analyze_results(results_file="sweep_results.csv"):
    """Analyze parameter sweep results"""
    if not os.path.exists(results_file):
        print(f"Results file {results_file} not found!")
        return
    
    df = pd.read_csv(results_file)
    
    print(f"Analyzing {len(df)} results...")
    
    # Best overall
    best_idx = df['test_auc'].idxmax()
    best_result = df.loc[best_idx]
    
    print(f"\nBest configuration (AUC: {best_result['test_auc']:.4f}):")
    print(f"  Job ID: {best_result['job_id']}")
    print(f"  Learning Rate: {best_result['learning_rate']}")
    print(f"  Batch Size: {best_result['batch_size']}")
    print(f"  Alpha: {best_result['alpha']}")
    print(f"  Beta: {best_result['beta']}")
    print(f"  Optimizer: {best_result['optimizer']}")
    print(f"  Weight Decay: {best_result['weight_decay']}")
    
    # Analyze parameter effects
    print(f"\nParameter Analysis:")
    
    # Group by key parameters
    for param in ['learning_rate', 'alpha', 'beta', 'optimizer']:
        if param in df.columns:
            grouped = df.groupby(param)['test_auc'].agg(['mean', 'std', 'count'])
            print(f"\n{param}:")
            print(grouped.round(4))

def remove_failed_jobs():
    """Remove jobs that are held (failed)"""
    print("Removing held/failed jobs...")
    
    stdout, stderr, returncode = run_command("condor_rm -constraint 'JobStatus == 5'")
    if returncode == 0:
        print("Held jobs removed")
    else:
        print(f"Error removing jobs: {stderr}")

def submit_jobs(submit_file="spconv_training.sub"):
    """Submit the parameter sweep jobs"""
    if not os.path.exists(submit_file):
        print(f"Submit file {submit_file} not found!")
        return
    
    if not os.path.exists("sweep_params.txt"):
        print("sweep_params.txt not found! Run generate_sweep.py first.")
        return
    
    print(f"Submitting jobs from {submit_file}...")
    
    stdout, stderr, returncode = run_command(f"condor_submit {submit_file}")
    if returncode == 0:
        print("Jobs submitted successfully!")
        print(stdout)
    else:
        print(f"Error submitting jobs: {stderr}")

def main():
    parser = argparse.ArgumentParser(description="Manage HTCondor parameter sweep jobs")
    parser.add_argument("action", choices=["status", "history", "collect", "analyze", "remove", "submit"],
                       help="Action to perform")
    parser.add_argument("--output-dir", default="output", help="Output directory")
    parser.add_argument("--results-file", default="sweep_results.csv", help="Results CSV file")
    parser.add_argument("--submit-file", default="spconv_training.sub", help="HTCondor submit file")
    
    args = parser.parse_args()
    
    if args.action == "status":
        check_job_status()
    elif args.action == "history":
        check_job_history()
    elif args.action == "collect":
        collect_results(args.output_dir, args.results_file)
    elif args.action == "analyze":
        analyze_results(args.results_file)
    elif args.action == "remove":
        remove_failed_jobs()
    elif args.action == "submit":
        submit_jobs(args.submit_file)

if __name__ == "__main__":
    main()