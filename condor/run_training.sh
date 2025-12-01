#!/bin/bash

# HTCondor training wrapper script for SpConv ALP analysis
# Arguments: job_id learning_rate batch_size alpha beta optimizer weight_decay epochs

set -e  # Exit on any error

# Parse arguments
JOB_ID=$1
LEARNING_RATE=$2
BATCH_SIZE=$3
ALPHA=$4
BETA=$5
OPTIMIZER=$6
WEIGHT_DECAY=$7
EPOCHS=$8

echo "=========================================="
echo "Starting SpConv training job: $JOB_ID"
echo "Parameters:"
echo "  Learning Rate: $LEARNING_RATE"
echo "  Batch Size: $BATCH_SIZE"
echo "  Alpha (classification): $ALPHA"
echo "  Beta (mass regression): $BETA"
echo "  Optimizer: $OPTIMIZER"
echo "  Weight Decay: $WEIGHT_DECAY"
echo "  Epochs: $EPOCHS"
echo "=========================================="

# Set up environment
echo "Setting up environment..."

# Load CUDA if needed (adjust path for af.uchicago)
export CUDA_VISIBLE_DEVICES=${_CONDOR_AssignedGPUs:-0}
echo "Using GPU: $CUDA_VISIBLE_DEVICES"

# Set your data path 
export ALP_DATA_PATH="/data/azamer/preprocessed"

# Activate conda environment (adjust path as needed)
source /home/azamer/miniconda3/etc/profile.d/conda.sh
conda activate lepton-jets

# Change to your code directory
cd /home/azamer/calo-ml/analysis/CNN

# Create output directory for this job
mkdir -p output/SpConv_SS3L_${JOB_ID}

echo "Starting training..."
echo "Command: python trainingMain.py --model SpConv_SS3L --job-id $JOB_ID --learning-rate $LEARNING_RATE --batch-size $BATCH_SIZE --alpha $ALPHA --beta $BETA --optimizer $OPTIMIZER --weight-decay $WEIGHT_DECAY --epochs $EPOCHS"

# Run training
python trainingMain.py \
    --model SpConv_SS3L \
    --job-id $JOB_ID \
    --learning-rate $LEARNING_RATE \
    --batch-size $BATCH_SIZE \
    --alpha $ALPHA \
    --beta $BETA \
    --optimizer $OPTIMIZER \
    --weight-decay $WEIGHT_DECAY \
    --epochs $EPOCHS

echo "Training completed for job $JOB_ID"

# Optional: compress output for easier collection
cd output
tar -czf SpConv_SS3L_${JOB_ID}_results.tar.gz SpConv_SS3L_${JOB_ID}/

echo "Results saved to SpConv_SS3L_${JOB_ID}_results.tar.gz"
echo "Job $JOB_ID finished successfully"