#!/bin/bash

# Learning Rate Hyperparameter Sweep
# Runs multiple training jobs consecutively on single GPU

echo "=== CNN Learning Rate Sweep Started ==="
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"

# Learning rates to test
LR_VALUES=("0.0005" "0.001" "0.002" "0.005")

for lr in "${LR_VALUES[@]}"; do
    echo ""
    echo "=== Starting training with learning_rate=$lr ==="
    echo "Time: $(date)"
    
    # Create output directory name
    OUTPUT_DIR="lr_${lr}"
    
    # Run training directly (no tee/redirection)
    python -u cnn_train.py \
        --model SpConv_SS3L \
        --dataset rawCords \
        --batch-size 256 \
        --epochs 5 \
        --learning-rate $lr \
        --optimizer Adam \
        --alpha 1.0 \
        --beta 0.2 \
        --job-id $OUTPUT_DIR
    
    EXIT_CODE=$?
    
    if [ $EXIT_CODE -eq 0 ]; then
        echo "✅ SUCCESS: Training completed for lr=$lr"
    else
        echo "❌ FAILED: Training failed for lr=$lr (exit code: $EXIT_CODE)"
    fi
    
    echo "Completed lr=$lr at $(date)"
    echo "----------------------------------------"
done

echo ""
echo "=== Learning Rate Sweep Completed ==="
echo "Final time: $(date)"
echo "Results saved in output/ directories:"
ls -la output/ | grep lr_ || echo "No lr_ directories found"
