#!/bin/bash
# HTCondor execution script for CNN training on lxplus
# Fixed for proper conda environment and module imports

# Arguments passed from hyperparams.txt
CONFIG_FILE=$1
JOB_ID=$2

echo "Starting CNN training with config: $CONFIG_FILE, job_id: $JOB_ID"
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "GPU info:"
nvidia-smi || echo "nvidia-smi not available"

# Set up lxplus environment
echo "Setting up lxplus environment..."

# Use the specific conda environment path you provided
export PATH="/eos/user/a/azamer/conda_envs/lepton-jets/bin:$PATH"
export CONDA_PREFIX="/eos/user/a/azamer/conda_envs/lepton-jets"

# Set PYTHONPATH to include current directory and modules
export PYTHONPATH=".:./core:./spCNN:./CNNs:$PYTHONPATH"

# Create results directory for this job
mkdir -p results/${JOB_ID}

# Set environment variables for data access
export ALP_DATA_PATH="/eos/user/a/azamer/data/ALP_HDF5"
export CUDA_VISIBLE_DEVICES=0

echo "Python path: $PYTHONPATH"
echo "Python version:"
python --version
echo "Available modules:"
ls -la core/ spCNN/ CNNs/ 2>/dev/null || echo "Module directories not found"

echo "Starting training..."
python cnn_train.py \
    --config configs/${CONFIG_FILE} \
    --job-id ${JOB_ID} \
    2>&1 | tee results/${JOB_ID}/training.log

echo "Training completed at $(date)"
echo "Moving output files..."

# Move any additional outputs to results directory
if [ -d "output" ]; then
    cp -r output/* results/${JOB_ID}/ 2>/dev/null || echo "No output directory to copy"
fi

echo "Job $JOB_ID completed successfully"