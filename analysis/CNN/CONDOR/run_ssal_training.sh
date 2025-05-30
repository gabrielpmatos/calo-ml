#!/bin/bash

# Load modules if needed on UChicago
# module load cuda/11.8
# module load python/3.9

# Activate your conda environment
source ~/.bashrc

# Create output directory
mkdir -p output
mkdir -p logs

# Run the training
cd /home/azamer/calo-ml/analysis/CNN

python trainingMain.py --early-stopping False --epochs 20 --model SSAL

# Check if successful
if [ $? -eq 0 ]; then
    echo "Training completed successfully"
else
    echo "Training failed with exit code $?"
fi
