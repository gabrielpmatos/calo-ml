#!/bin/bash
# Script to retrieve CONDOR hyperparameter sweep results
# Run this on lxplus where you submitted the jobs

echo "CNN CONDOR Results Retrieval Script"
echo "=================================="
echo ""

# Check current job status
echo "1. Checking current job status..."
condor_q

echo ""
echo "2. Finding completed cluster IDs..."

# Get list of cluster IDs from recent submissions
CLUSTER_IDS=$(condor_history -constraint 'Owner=="'$USER'"' -format "%d\n" ClusterId | sort -u | tail -10)

if [ -z "$CLUSTER_IDS" ]; then
    echo "No cluster IDs found. Make sure you submitted jobs from this machine."
    exit 1
fi

echo "Found cluster IDs:"
for cluster_id in $CLUSTER_IDS; do
    echo "  - $cluster_id"
done

echo ""
echo "3. Transferring results..."

# Create results directory if it doesn't exist
mkdir -p condor/results

# Transfer data for each cluster
for cluster_id in $CLUSTER_IDS; do
    echo "Transferring results for cluster $cluster_id..."
    condor_transfer_data $cluster_id
    
    if [ $? -eq 0 ]; then
        echo "✓ Successfully transferred cluster $cluster_id"
    else
        echo "✗ Failed to transfer cluster $cluster_id"
    fi
done

echo ""
echo "4. Analyzing results..."
if [ -f "condor/monitor_jobs.py" ]; then
    python condor/monitor_jobs.py
else
    echo "monitor_jobs.py not found. Checking results directory manually..."
    ls -la condor/results/
fi

echo ""
echo "Results retrieval complete!"
echo "Check condor/results/ directory for transferred files."
