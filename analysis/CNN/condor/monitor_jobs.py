#!/usr/bin/env python3
"""
Monitor CONDOR CNN training jobs and collect results
Based on existing monitoring patterns from ml/gnn examples
"""

import os
import subprocess
import json
import glob
import pandas as pd
from datetime import datetime
import argparse


def get_condor_status():
    """Get current CONDOR job status."""
    try:
        result = subprocess.run(
            [
                "condor_q",
                "-format",
                "%d ",
                "ClusterId",
                "-format",
                "%d ",
                "ProcId",
                "-format",
                "%s ",
                "JobStatus",
                "-format",
                "%s\n",
                "Cmd",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout
    except subprocess.CalledProcessError:
        return ""


def parse_job_status(status_output):
    """Parse CONDOR job status output."""
    jobs = []
    for line in status_output.strip().split("\n"):
        if line.strip():
            parts = line.strip().split()
            if len(parts) >= 4:
                cluster_id, proc_id, status, cmd = parts[0], parts[1], parts[2], " ".join(parts[3:])
                # Convert status code to human readable
                status_map = {
                    "1": "Idle",
                    "2": "Running",
                    "3": "Removing",
                    "4": "Completed",
                    "5": "Held",
                    "6": "Transferring",
                }
                status_name = status_map.get(status, f"Unknown({status})")
                jobs.append({"cluster_id": cluster_id, "proc_id": proc_id, "status": status_name, "command": cmd})
    return jobs


def collect_results():
    """Collect and summarize completed job results."""
    results = []
    results_dir = "condor/results"

    if not os.path.exists(results_dir):
        print(f"Results directory {results_dir} not found")
        return results

    # Find all completed jobs
    job_dirs = glob.glob(f"{results_dir}/*/")

    for job_dir in job_dirs:
        job_id = os.path.basename(job_dir.rstrip("/"))

        # Look for sweep_results.json
        results_file = os.path.join(job_dir, "sweep_results.json")
        if os.path.exists(results_file):
            try:
                with open(results_file, "r") as f:
                    job_result = json.load(f)
                job_result["job_directory"] = job_dir
                results.append(job_result)
            except Exception as e:
                print(f"Error reading {results_file}: {e}")

        # Check for training log errors
        log_file = os.path.join(job_dir, "training.log")
        if os.path.exists(log_file):
            with open(log_file, "r") as f:
                log_content = f.read()
                if "error" in log_content.lower() or "traceback" in log_content.lower():
                    print(f"Warning: Possible error in {job_id} training log")

    return results


def create_summary_report(results):
    """Create a summary report of all results."""
    if not results:
        print("No results found yet.")
        return

    # Convert to DataFrame for easy analysis
    df_data = []
    for result in results:
        row = {
            "job_id": result["job_id"],
            "test_accuracy": result["final_results"]["test_accuracy"],
            "test_auc": result["final_results"]["test_auc"],
            "epochs_trained": result["final_results"]["epochs_trained"],
            "final_train_loss": result["final_results"]["final_train_loss"],
            "final_val_loss": result["final_results"]["final_val_loss"],
        }
        # Add hyperparameters
        for param, value in result["hyperparameters"].items():
            row[f"hp_{param}"] = value

        df_data.append(row)

    df = pd.DataFrame(df_data)

    print("\nCNN Hyperparameter Sweep Results Summary")
    print("========================================")
    print(f"Total completed jobs: {len(results)}")
    print(f"Generated at: {datetime.now()}")
    print()

    # Sort by test AUC (best performance first)
    df_sorted = df.sort_values("test_auc", ascending=False)

    print("Top 10 performing models:")
    print(df_sorted[["job_id", "test_auc", "test_accuracy", "epochs_trained"]].head(10).to_string(index=False))

    print(f"\nBest AUC: {df['test_auc'].max():.4f}")
    print(f"Best Accuracy: {df['test_accuracy'].max():.2f}%")
    print(f"Mean AUC: {df['test_auc'].mean():.4f} ± {df['test_auc'].std():.4f}")

    # Save detailed results
    output_file = f"condor/results/sweep_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df_sorted.to_csv(output_file, index=False)
    print(f"\nDetailed results saved to: {output_file}")

    return df_sorted


def main():
    parser = argparse.ArgumentParser(description="Monitor CONDOR CNN training jobs")
    parser.add_argument("--status-only", action="store_true", help="Only show job status, don't collect results")
    parser.add_argument("--results-only", action="store_true", help="Only collect results, don't show job status")

    args = parser.parse_args()

    if not args.results_only:
        print("CONDOR Job Status")
        print("=================")

        status_output = get_condor_status()
        if status_output:
            jobs = parse_job_status(status_output)
            if jobs:
                for job in jobs:
                    print(f"Job {job['cluster_id']}.{job['proc_id']}: {job['status']}")
                print(f"\nTotal active jobs: {len(jobs)}")
            else:
                print("No active CONDOR jobs found")
        else:
            print("No active CONDOR jobs found")
        print()

    if not args.status_only:
        print("Collecting Results...")
        results = collect_results()
        create_summary_report(results)


if __name__ == "__main__":
    main()
