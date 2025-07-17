#!/usr/bin/env python3
"""
Generate parameter sweep combinations for SpConv ALP training
Creates sweep_params.txt for HTCondor submission
"""

import itertools
import argparse
from pathlib import Path

def generate_parameter_sweep(output_file="sweep_params.txt", sweep_type="quick"):
    """Generate parameter combinations for hyperparameter sweep"""
    
    if sweep_type == "quick":
        # Quick sweep for testing
        learning_rates = [0.001, 0.0001]
        batch_sizes = [16, 32]
        alphas = [1.0, 0.8]
        betas = [0.0, 0.1, 0.3]
        optimizers = ["Adam"]
        weight_decays = [1e-5]
        epochs = [15]
        
    elif sweep_type == "full":
        # Comprehensive sweep
        learning_rates = [0.001, 0.0003, 0.0001, 0.00003]
        batch_sizes = [8, 16, 32, 64]
        alphas = [1.0, 0.8, 0.6]
        betas = [0.0, 0.1, 0.3, 0.5]
        optimizers = ["Adam", "AdamW"]
        weight_decays = [1e-5, 1e-4, 1e-3]
        epochs = [20]
        
    elif sweep_type == "multitask":
        # Focus on multitask learning balance
        learning_rates = [0.001, 0.0003]
        batch_sizes = [16, 32]
        alphas = [1.0, 0.8, 0.6, 0.4]
        betas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        optimizers = ["Adam"]
        weight_decays = [1e-5, 1e-4]
        epochs = [20]
        
    elif sweep_type == "optimizer":
        # Focus on optimizer comparison
        learning_rates = [0.001, 0.0001]
        batch_sizes = [32, 64, 128,256.512]
        alphas = [1.0]
        betas = [0.0, 0.3,.5]
        optimizers = ["Adam", "AdamW", "SGD"]
        weight_decays = [1e-5, 1e-4]
        epochs = [20,30]
        
    else:
        raise ValueError(f"Unknown sweep_type: {sweep_type}")
    
    # Generate all combinations
    combinations = list(itertools.product(
        learning_rates, batch_sizes, alphas, betas, 
        optimizers, weight_decays, epochs
    ))
    
    print(f"Generated {len(combinations)} parameter combinations for {sweep_type} sweep")
    
    # Create output directory
    Path("logs").mkdir(exist_ok=True)
    
    # Write parameter file
    with open(output_file, 'w') as f:
        f.write("# job_id, learning_rate, batch_size, alpha, beta, optimizer, weight_decay, epochs\n")
        
        for i, (lr, bs, alpha, beta, opt, wd, ep) in enumerate(combinations):
            job_id = f"{sweep_type}_sweep_{i:03d}"
            f.write(f"{job_id}, {lr}, {bs}, {alpha}, {beta}, {opt}, {wd}, {ep}\n")
    
    print(f"Parameter combinations written to {output_file}")
    
    # Generate summary
    print(f"\nSweep Summary ({sweep_type}):")
    print(f"  Learning rates: {learning_rates}")
    print(f"  Batch sizes: {batch_sizes}")
    print(f"  Alpha values: {alphas}")
    print(f"  Beta values: {betas}")
    print(f"  Optimizers: {optimizers}")
    print(f"  Weight decays: {weight_decays}")
    print(f"  Epochs: {epochs}")
    print(f"  Total jobs: {len(combinations)}")
    
    return len(combinations)

def main():
    parser = argparse.ArgumentParser(description="Generate HTCondor parameter sweep")
    parser.add_argument("--sweep-type", choices=["quick", "full", "multitask", "optimizer"], 
                       default="quick", help="Type of parameter sweep")
    parser.add_argument("--output", default="sweep_params.txt", 
                       help="Output file for parameters")
    
    args = parser.parse_args()
    
    n_jobs = generate_parameter_sweep(args.output, args.sweep_type)
    
    print(f"\nNext steps:")
    print(f"1. Review {args.output}")
    print(f"2. Update paths in run_training.sh")
    print(f"3. Submit jobs: condor_submit spconv_training.sub")
    print(f"4. Monitor: condor_q")

if __name__ == "__main__":
    main()