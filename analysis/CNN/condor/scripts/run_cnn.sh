#!/bin/bash
# HTCondor execution script for CNN training on lxplus

# Arguments passed from hyperparams.txt
CONFIG_FILE=$1
JOB_ID=$2

echo "Starting CNN training with config: $CONFIG_FILE, job_id: $JOB_ID"
echo "Host: $(hostname)"
echo "Date: $(date)"

# Extract modules from tarball
echo "Extracting modules..."
tar -xzf cnn_modules.tar.gz
ls -la

# Set up environment
export ALP_DATA_PATH="/eos/user/a/azamer/data/ALP_HDF5"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=".:$PYTHONPATH"

echo "Python version:"
python --version
echo "Available modules:"
ls -la core/ spCNN/ CNNs/

echo "Starting training..."
python cnn_train.py     --config condor/configs/${CONFIG_FILE}     --job-id ${JOB_ID}     2>&1 | tee training.log

echo "Training completed at $(date)"
echo "Collecting output files..."

# Create a results directory in working directory for CONDOR transfer
mkdir -p results

# The training script creates output/{model}_{job_id}/ directory
# Find the actual output directory and copy contents to results/
if [ -d "output" ]; then
    OUTPUT_DIR=$(find output -name "*${JOB_ID}" -type d | head -1)
    if [ -n "$OUTPUT_DIR" ]; then
        echo "Found output directory: $OUTPUT_DIR"
        cp -r "$OUTPUT_DIR"/* results/
        echo "Copied files to results/"
    else
        echo "Warning: No output directory found for job $JOB_ID"
        ls -la output/
    fi
fi

# Copy training log to results
cp training.log results/

echo "Job $JOB_ID completed successfully"
