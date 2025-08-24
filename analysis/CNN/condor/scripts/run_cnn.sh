#!/bin/bash
# HTCondor execution script for CNN training on lxplus
# Adapted for lxplus environment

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
source /cvmfs/sft.cern.ch/lcg/views/LCG_104/x86_64-centos7-gcc11-opt/setup.sh

# Try to use conda if available, otherwise use system python
if [ -d "/eos/user/a/azamer/miniconda3" ]; then
    source /eos/user/a/azamer/miniconda3/etc/profile.d/conda.sh
    conda activate lepton-jets || echo "Conda env activation failed, using system python"
fi

# Create results directory for this job
mkdir -p condor/results/${JOB_ID}

# Set environment variables for lxplus
export ALP_DATA_PATH="/eos/user/a/azamer/data/ALP_HDF5"
export CUDA_VISIBLE_DEVICES=0

echo "Starting training..."
mkdir -p results/${JOB_ID}
python cnn_train.py \
    --config condor/configs/${CONFIG_FILE} \
    --job-id ${JOB_ID} \
    2>&1 | tee results/${JOB_ID}/training.log

echo "Training completed at $(date)"
echo "Moving output files..."

# Move all outputs to results directory
if [ -d "output" ]; then
    mv output/* results/${JOB_ID}/
fi

echo "Job $JOB_ID completed successfully"
