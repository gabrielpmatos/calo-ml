---
tags:
  - lab
  - machineLearning
  - CNN
Group:
  - Andeen
---
# Overview

# Notes

## YAML configs and Vars
`base_config.yaml`
- Defines the initial parameters to configure the CNN
- I might need to change the paths to use system variables
- Chunks in memory will also need to be adjusted

Ways to vary the dudes
- **Learning Rate**:
    - Range: `[0.0001, 0.0005, 0.001, 0.005]`
    - Rationale: Your current code uses 0.001, so test around this value
- **Batch Size**:
    - Range: `[8, 16, 32, 64]`
- **Dropout Rate**:
    - Range: `[0.1, 0.2, 0.3, 0.4]`
    - Rationale: Your model uses different dropout rates for different layers
- **Architecture**:
    - Options: `["multiS3Layers", "multiStreamCNN"]`
    - Rationale:  two model architectures in codebase
- **Kernel Sizes** (for the first layer):
    - Range: `[[3,3], [5,5], [7,7]]`
    - Rationale: Your models use these kernel sizes for different layers
- **Weight Decay**:
    - Range: `[1e-6, 1e-5, 1e-4]`
    - Rationale: Regularization parameter to control overfitting


## `submit_condor.py`
I think this is generating a family of possible configurations based on the variations that I pick myself rn.
