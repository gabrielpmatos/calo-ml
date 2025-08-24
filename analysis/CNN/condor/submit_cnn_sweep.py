#!/usr/bin/env python3
"""
CONDOR submission script for CNN hyperparameter sweep
Based on condor/submit_condor.py and ml/gnn/optuna examples
"""

import argparse
import os
import subprocess
import sys
from datetime import datetime


def submit_condor_jobs(dry_run=False, max_jobs=None):
    """
    Submit CNN training jobs to CONDOR for hyperparameter optimization.

    Args:
        dry_run: If True, show what would be submitted without actually submitting
        max_jobs: Maximum number of jobs to submit (None = all)
    """

    # Ensure we're in the CNN directory
    if not os.path.exists("condor/cnn_submit.sub"):
        print("Error: Must run from analysis/CNN directory")
        sys.exit(1)

    # Check required files exist
    required_files = ["condor/cnn_submit.sub", "condor/hyperparams.txt", "condor/scripts/run_cnn.sh", "cnn_train.py"]

    for file_path in required_files:
        if not os.path.exists(file_path):
            print(f"Error: Required file {file_path} not found")
            sys.exit(1)

    # Create logs and results directories
    os.makedirs("condor/logs", exist_ok=True)
    os.makedirs("condor/results", exist_ok=True)

    # Make run script executable
    os.chmod("condor/scripts/run_cnn.sh", 0o755)

    # Read hyperparameter combinations
    with open("condor/hyperparams.txt", "r") as f:
        lines = [line.strip() for line in f.readlines() if line.strip() and not line.startswith("#")]

    if max_jobs:
        lines = lines[:max_jobs]

    print("CNN CONDOR Hyperparameter Sweep")
    print("===============================")
    print(f"Total jobs to submit: {len(lines)}")
    print(f"Timestamp: {datetime.now()}")
    print()

    # Show job details
    for i, line in enumerate(lines, 1):
        parts = line.split()
        if len(parts) >= 2:
            config_file, job_id = parts[0], parts[1]
            print(f"Job {i:2d}: {job_id:20s} -> {config_file}")

    print()

    if dry_run:
        print("DRY RUN: Would submit these jobs but --dry-run specified")
        return

    # Auto-confirm submission in non-interactive mode
    print("Auto-confirming submission...")
    print("Submitting jobs...")

    # Submit to CONDOR with spool option to avoid EOS restrictions
    print("Submitting to CONDOR with -spool option...")
    try:
        result = subprocess.run(
            ["condor_submit", "-spool", "condor/cnn_submit.sub"], capture_output=True, text=True, check=True
        )

        print("SUCCESS: Jobs submitted to CONDOR")
        print(result.stdout)

        # Extract cluster ID for monitoring
        lines = result.stdout.split("\n")
        for line in lines:
            if "submitted to cluster" in line.lower():
                print(f"Cluster ID: {line}")
                break

    except subprocess.CalledProcessError as e:
        print("ERROR: Failed to submit jobs")
        print(f"Return code: {e.returncode}")
        print(f"Stdout: {e.stdout}")
        print(f"Stderr: {e.stderr}")
        sys.exit(1)

    print()
    print("Monitor jobs with:")
    print("  condor_q")
    print("  condor_q -better-analyze")
    print("  python condor/monitor_jobs.py")
    print("")
    print("IMPORTANT: Jobs use -spool option. To retrieve results when complete:")
    print("  condor_transfer_data <cluster_id>")
    print("  Results will be transferred to: condor/results/")


def main():
    parser = argparse.ArgumentParser(description="Submit CNN hyperparameter sweep to CONDOR")
    parser.add_argument(
        "--dry-run", action="store_true", help="Show what would be submitted without actually submitting"
    )
    parser.add_argument("--max-jobs", type=int, help="Maximum number of jobs to submit")

    args = parser.parse_args()

    submit_condor_jobs(dry_run=args.dry_run, max_jobs=args.max_jobs)


if __name__ == "__main__":
    main()
