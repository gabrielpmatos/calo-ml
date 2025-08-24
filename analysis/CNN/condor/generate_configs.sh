#!/bin/bash
# Generate YAML configuration files for CNN hyperparameter sweep
# Focus on learning rate and beta parameter sweeps

set -e

CONFIG_DIR="condor/configs"
HYPERPARAMS_FILE="condor/hyperparams.txt"

echo "Generating CNN hyperparameter sweep configurations..."
echo "===================================================="

# Create configs directory if it doesn't exist
mkdir -p "$CONFIG_DIR"

# Clear existing hyperparams file and add header
cat > "$HYPERPARAMS_FILE" << 'EOF'
# CNN Hyperparameter Sweep Configuration
# Format: config_file.yaml job_id_suffix
# Learning rate and beta parameter sweeps

EOF

# Learning rate sweep for 2D SpConv
learning_rates=(0.0005 0.001 0.002 0.005)
for lr in "${learning_rates[@]}"; do
    config_file="spconv_2d_lr_${lr}.yaml"
    job_id="spconv_2d_lr_${lr}"

    cat > "$CONFIG_DIR/$config_file" << EOF
# 2D SpConv with learning rate $lr
model: SpConv_SS3L
dataset: rawCords
batch_size: 256
epochs: 30
learning_rate: $lr
optimizer: Adam
weight_decay: 1e-4

# Multi-task learning
alpha: 1.0
beta: 0.2

# Training settings
early_stopping: true
EOF

    echo "$config_file $job_id" >> "$HYPERPARAMS_FILE"
done

# Beta parameter sweep for 2D SpConv
betas=(0.1 0.2 0.5 1.0 2.0)
for beta in "${betas[@]}"; do
    config_file="spconv_2d_beta_${beta}.yaml"
    job_id="spconv_2d_beta_${beta}"

    cat > "$CONFIG_DIR/$config_file" << EOF
# 2D SpConv with beta parameter $beta
model: SpConv_SS3L
dataset: rawCords
batch_size: 256
epochs: 30
learning_rate: 0.001
optimizer: Adam
weight_decay: 1e-4

# Multi-task learning
alpha: 1.0
beta: $beta

# Training settings
early_stopping: true
EOF

    echo "$config_file $job_id" >> "$HYPERPARAMS_FILE"
done

# 3D model baseline configs
cat > "$CONFIG_DIR/spconv_3d_baseline.yaml" << 'EOF'
# 3D SpConv baseline
model: SpConv_SS3L_3D
dataset: rawCords3D
batch_size: 64
epochs: 50
learning_rate: 0.001
optimizer: Adam
weight_decay: 1e-4

# Multi-task learning
alpha: 1.0
beta: 0.3

# Training settings
early_stopping: true
EOF
echo "spconv_3d_baseline.yaml spconv_3d_baseline" >> "$HYPERPARAMS_FILE"

# AdamW comparison configs
optimizers=("Adam" "AdamW")
for opt in "${optimizers[@]}"; do
    opt_lower=$(echo "$opt" | tr '[:upper:]' '[:lower:]')
    config_file="spconv_2d_${opt_lower}.yaml"
    job_id="spconv_2d_${opt_lower}"

    cat > "$CONFIG_DIR/$config_file" << EOF
# 2D SpConv with $opt optimizer
model: SpConv_SS3L
dataset: rawCords
batch_size: 256
epochs: 30
learning_rate: 0.001
optimizer: $opt
weight_decay: 1e-4

# Multi-task learning
alpha: 1.0
beta: 0.2

# Training settings
early_stopping: true
EOF

    echo "$config_file $job_id" >> "$HYPERPARAMS_FILE"
done

echo ""
echo "Generated configurations:"
echo "========================"
ls -la "$CONFIG_DIR"/*.yaml | wc -l | xargs echo "Total YAML files:"
echo ""
echo "Hyperparameter combinations:"
grep -v "^#" "$HYPERPARAMS_FILE" | grep -v "^$" | wc -l | xargs echo "Total jobs:"
echo ""
echo "Preview of hyperparams.txt:"
head -20 "$HYPERPARAMS_FILE"
echo ""
echo "Configuration generation complete!"
echo "Run: python condor/submit_cnn_sweep.py --dry-run"
