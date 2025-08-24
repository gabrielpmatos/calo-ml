# CNN CONDOR Hyperparameter Sweep

Automated hyperparameter optimization system for CNN training on UChicago CONDOR cluster.

## Overview

This system enables large-scale hyperparameter sweeps for CNN models using CONDOR batch submission. Based on successful patterns from the GNN and DNN implementations in this repository.

### Computational Requirements

CNN models have higher computational requirements compared to DNN/GNN:

- **Memory**: 32GB (vs 16-24GB for GNN/PFN)
- **GPU**: 1x GPU required for training
- **CPUs**: 4 cores for data loading
- **Training Time**: 2-8 hours per job depending on configuration

## Directory Structure

```
condor/
├── README.md                    # This file
├── cnn_submit.sub              # CONDOR submission file
├── hyperparams.txt             # Hyperparameter combinations
├── scripts/
│   └── run_cnn.sh             # Job execution script
├── configs/                   # YAML configuration files
│   ├── spconv_2d_baseline.yaml
│   ├── spconv_3d_baseline.yaml
│   └── ...
├── logs/                      # CONDOR job logs
├── results/                   # Training outputs and results
├── submit_cnn_sweep.py        # Job submission utility
└── monitor_jobs.py            # Job monitoring and results collection
```

## Usage

### 1. Setup Environment

```bash
# Navigate to CNN directory
cd /path/to/calo-ml/analysis/CNN

# Ensure data is available
export ALP_DATA_PATH="/data/azamer/ALP_HDF5"
ls $ALP_DATA_PATH/rawCords/preprocessed/
ls $ALP_DATA_PATH/rawCords3D/preprocessed/
```

### 2. Submit Hyperparameter Sweep

```bash
# Dry run to see what jobs would be submitted
python condor/submit_cnn_sweep.py --dry-run

# Submit first 5 jobs for testing
python condor/submit_cnn_sweep.py --max-jobs 5

# Submit all jobs
python condor/submit_cnn_sweep.py
```

### 3. Monitor Jobs

```bash
# Check CONDOR status
condor_q

# Monitor with detailed results collection
python condor/monitor_jobs.py

# Only check job status
python condor/monitor_jobs.py --status-only

# Only collect results
python condor/monitor_jobs.py --results-only
```

### 4. Analyze Results

Results are automatically collected in `condor/results/`. Each job creates:

- `sweep_results.json` - Hyperparameters and performance metrics
- `training.log` - Full training output
- Model checkpoints and training curves

## Hyperparameter Configurations

Current sweep includes:

### 2D SpConv Models (Lower computational cost)
- **Baseline**: Adam, batch=32, lr=0.001
- **AdamW Large**: AdamW, batch=64, lr=0.0005
- **Multi-task**: High beta for mass regression

### 3D SpConv Models (Higher computational cost)
- **Baseline**: 3D convolutions with fixed pooling
- **Long Training**: 100 epochs for better convergence
- **Multi-task**: 3D with mass regression

### Optimization Studies
- Adam vs AdamW vs SGD
- Learning rate schedules
- Weight decay comparison
- Multi-task loss weighting

## Adding New Configurations

1. Create new YAML file in `condor/configs/`
2. Add entry to `condor/hyperparams.txt`
3. Resubmit sweep

Example:
```yaml
# condor/configs/spconv_2d_custom.yaml
model: SpConv_SS3L
dataset: rawCords
batch_size: 48
epochs: 35
learning_rate: 0.002
optimizer: AdamW
alpha: 1.0
beta: 0.1
early_stopping: true
```

Then add to `hyperparams.txt`:
```
spconv_2d_custom.yaml custom_experiment
```

## Expected Performance

Based on CNN Development notes:

- **2D SpConv**: AUC ~0.72-0.78
- **3D SpConv**: Expected improvement over 2D
- **Training Time**: 2-4 hours for 30 epochs, 6-8 hours for 100 epochs
- **Memory Usage**: 20-30GB during training

## Troubleshooting

### Common Issues

1. **Out of Memory**: Reduce batch size in config
2. **Job Held**: Check `condor_q -better-analyze`
3. **Data Path Issues**: Verify `ALP_DATA_PATH` environment variable
4. **Missing Dependencies**: Ensure conda environment is set up

### Debug Individual Job

```bash
# Run training locally to debug
python cnn_train.py --config condor/configs/spconv_2d_baseline.yaml --job-id debug_local

# Check specific job output
ls condor/results/job_id/
cat condor/results/job_id/training.log
```

## Integration with Existing Systems

This CONDOR setup integrates with:

- **Modular Training System**: Uses `cnn_train.py` and `core/` modules
- **YAML Configuration**: Compatible with existing config system
- **Results Analysis**: JSON format matches existing analysis tools
- **Data Pipeline**: Uses existing SpConv dataset loaders

## Scaling Considerations

For large sweeps (>50 jobs):

1. **Resource Limits**: Check UChicago CONDOR policies
2. **Storage**: Results can be 1-5GB per job
3. **Priority**: Consider job priority and fair share
4. **Monitoring**: Use `condor/monitor_jobs.py` for automated tracking
