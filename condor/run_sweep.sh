#!/bin/bash
# Complete workflow script for SpConv parameter sweeps

set -e

echo "=========================================="
echo "SpConv HTCondor Parameter Sweep Workflow"
echo "=========================================="

# Check if we're on the right system
if ! command -v condor_submit &> /dev/null; then
    echo "Error: HTCondor not found. Make sure you're on af.uchicago"
    exit 1
fi

# Default values
SWEEP_TYPE="quick"
DRY_RUN=false

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --sweep-type)
            SWEEP_TYPE="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--sweep-type quick|full|multitask|optimizer] [--dry-run]"
            echo ""
            echo "Options:"
            echo "  --sweep-type    Type of parameter sweep (default: quick)"
            echo "  --dry-run       Generate files but don't submit jobs"
            echo "  --help          Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "Sweep type: $SWEEP_TYPE"
echo "Dry run: $DRY_RUN"
echo ""

# Step 1: Setup
echo "Step 1: Setting up directories..."
mkdir -p logs output
chmod +x run_training.sh generate_sweep.py manage_jobs.py

# Step 2: Generate parameter sweep
echo "Step 2: Generating parameter sweep..."
python generate_sweep.py --sweep-type $SWEEP_TYPE

# Check how many jobs will be created
n_jobs=$(wc -l < sweep_params.txt)
n_jobs=$((n_jobs - 1))  # Subtract header line

echo ""
echo "Generated $n_jobs jobs for $SWEEP_TYPE sweep"

# Step 3: Verify configuration
echo ""
echo "Step 3: Configuration check..."

# Check if paths are configured
if grep -q "/path/to/" run_training.sh; then
    echo "WARNING: Please update remaining paths in run_training.sh!"
    echo "  - Set conda environment path"
    echo "  - Set your code directory path"
    echo "  (ALP_DATA_PATH is already configured)"
    echo ""
    read -p "Have you updated the paths in run_training.sh? (y/n): " confirm
    if [[ $confirm != [yY] ]]; then
        echo "Please update run_training.sh and run again."
        exit 1
    fi
fi

# Step 4: Submit or dry run
if [[ $DRY_RUN == true ]]; then
    echo ""
    echo "DRY RUN - Files generated but jobs not submitted"
    echo "Generated files:"
    echo "  - sweep_params.txt ($n_jobs parameter combinations)"
    echo "  - spconv_training.sub (HTCondor submit file)"
    echo "  - run_training.sh (execution wrapper)"
    echo ""
    echo "To submit jobs manually:"
    echo "  condor_submit spconv_training.sub"
else
    echo ""
    echo "Step 4: Submitting jobs..."
    echo "About to submit $n_jobs HTCondor jobs"
    read -p "Continue? (y/n): " confirm
    
    if [[ $confirm == [yY] ]]; then
        condor_submit spconv_training.sub
        echo ""
        echo "Jobs submitted successfully!"
        echo ""
        echo "Monitor with:"
        echo "  python manage_jobs.py status"
        echo ""
        echo "Collect results with:"
        echo "  python manage_jobs.py collect"
    else
        echo "Job submission cancelled."
    fi
fi

echo ""
echo "Workflow complete!"
echo ""
echo "Next steps:"
echo "1. Monitor jobs: python manage_jobs.py status"
echo "2. Check logs in logs/ directory"
echo "3. Collect results: python manage_jobs.py collect"
echo "4. Analyze results: python manage_jobs.py analyze"