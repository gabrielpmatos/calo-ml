# ALP vs. Photon CNN Analysis Codebase Documentation

## Project Overview

## Core Pipeline Components

### Main Workflow Scripts

#### **`trainingMain.py`** - Central Training Orchestrator
My primary training script that evolved to support multiple architectures and training strategies.:
- Multiple model architectures (MSAL, MS3L, SSAL, SS3L, SpConv_SS3L)
- Configurable hyperparameters via command line (using this over YAMl properly for now)
- Multi-task learning with weighted loss functions ($\alpha$ for classification, $\beta$ for mass regression)
- Memory-efficient chunk loading with timing diagnostics
- Early stopping and model checkpointing 
- Graceful Ctrl-C termination handling with interuppted model saving

** Using CONDOR to tune loss function currently**

#### **`preprocess.py`** - Data Preprocessing Pipeline
The current version:
- Converts HDF5 calorimeter data to chunked tensor format
- Preserves layer-specific energy information (energy_layer1, energy_layer2, energy_layer3)
- Handles spatial binning with configurable grid sizes (32x32 vs **64x64**)
- Supports multiple normalization strategies (cluster, max_cell, raw)
- Creates memory-efficient chunks 

**Critical Note**: Earlier versions were collapsing layer information into single energy values, which was bad. See their json preprocessed files to identify which preprocessed tensors were failutes. 

#### **`allInOne.sh`** - Complete Pipeline Runner
Convenience script that runs preprocessing through training. Created this after getting tired of manually chaining commands during hyperparameter sweeps. This syncs from gabe's hdf5s and then runs everything. I haven't updated this in awhile.

### Dataset Handling Classes

#### **`ChunkedPreprocessedDataset.py`** - Memory-Efficient Data Loading
I developed this after running into severe memory constraints on gpu1. 
(Feat):
- LRU caching for tensor chunks
- Memory usage monitoring and cleanup
- Support for datasets too large to fit in memory
- Configurable chunk sizes (trade-off between memory and I/O speed)

**Performance Note**: Chunk loading was initially my bottleneck (~0.575s per batch), but optimizing this got me down to reasonable training times.

#### **`spCNN/spConvDataset.py`** - Sparse Convolution Data Loader
Implemented this during my sparse convolution exploration to handle the 99.9% sparsity in calorimeter data:
- Custom collate functions for SpConv tensors
- Multi-channel feature support (energy per layer + barycentric coordinates)
- Device-aware tensor placement
- Support for both 2D and 3D sparse representations
- This was particularly important for the 2M events data, since uncompressed the data blew up to 180gb.

## Model Architectures

### Traditional CNN Models (`CNNs/`)
These were developed and notated when I was accidentally collapsing energies down to one layer. 
#### **`multiStreamCNN.py`** - Multi-Stream All Layers (MSAL)
My attempt to respect the physics by processing each calorimeter layer separately:
- Separate processing streams for each of 6 layers
- Different kernel sizes based on expected shower spread (3x3 for narrow, 7x7 for wide)
- Cross-connections modeling known layer correlations (negative L1→L2, positive L5→L6)
- Inspired by de Oliveira et al. 2019 paper

**Result**: Performed similarly to single-stream models, leading me to question whether the multi-stream complexity was justified.

#### **`multiS3Layers.py`** - Multi-Stream 3 Layers (MS3L)
Created after discovering layers 4-6 contain virtually no useful information:
- Same multi-stream architecture but zeros out hadronic layers
- Maintains input structure for easy comparison
- Confirmed that hadronic layers added noise rather than signal

#### **`singleStreams.py`** - Single-Stream Architectures
Contains both SSAL and SS3L models:
- **`CalorimeterCNN`** (SSAL): Standard CNN processing all layers as channels
- **`SingleStreamCNN_FirstThreeLayers`** (SS3L): Wrapper that zeros out layers 4-6

**Key Finding**: Single-stream models often performed as well as multi-stream, suggesting the Oliviera architecture wasn't capturing meaningful differences.

### Sparse Convolution Models (`spCNN/`)

#### **`spCNN/SS3L.py`** - Sparse Single-Stream with Multi-Task Learning
Latest model, with speed and performance changes from previous tasks all implemented.
- Sparse 2D convolutions treating layers as channels
- Multi-task learning: classification + mass regression
- Shared backbone with separate heads
- ~2x speedup over dense convolutions (Speedup can go up to 4x if you increase batch sizes to 256. Testing with CONDOR atm)


#### **`spCNN/preprocessing.py`** - Sparse Tensor Conversion
Converts my PyTorch preprocessing output to SpConv format while preserving the 5-feature representation:
- [energy_layer1, energy_layer2, energy_layer3, barycenter_x, barycenter_y]
- Handles spatial aggregation correctly
- Maintains energy conservation (verified extensively)

## Analysis and Visualization Tools

### Comprehensive Model Analysis

#### **`modelGroupAnalysis.py`** - Multi-Architecture Comparison Framework
Built this when I had 4+ competing architectures and needed systematic comparison:
- Standardized confusion matrices across models
- Activation pattern visualization (understanding what each model learns)
- Robustness testing with uniform noise injection
- Ensemble method evaluation
- Generates comparison_results/ directory with comprehensive plots

**Personal Note**: This was esshelpfulential for understanding why different architectures showed identical performance despite very different designs.

#### **`rocCurveAnalysis.py`** - Mass-Dependent Performance Analysis
This is used for understanding my models' mass-dependent performance issues:
- ROC curves binned by ALP mass ranges
- Quantile-based binning for equal statistics per bin
- Revealed the fundamental challenge: terrible performance on low-mass ALPs
- Generates both individual and comparative mass-ROC plots


### Visualization and Debugging

#### **`cnnScore2DPlot.py`** - 2D Performance Heatmaps
Created when I suspected spatial distribution issues were affecting performance:
- CNN score vs. mass 2D histograms
- Multiple contrast enhancement options
- Reveals how model confidence varies with both mass and spatial position
- Helped identify that models were learning position-dependent artifacts

#### **`trainingAnalysisFunctions.py`** - Plotting Utilities
Standard plotting functions that evolved as my analysis needs grew:
- Training curve plots with loss, accuracy, and learning rate
- ROC curve generation with AUC calculation
- Confusion matrix visualization
- Model evaluation metrics

### Specialized Analysis Tools

#### **`add_cnn_predictions.py`** - HDF5 Integration
Adds CNN predictions back to original HDF5 files for downstream analysis:
- Preserves original data structure
- Enables comparison with other analysis methods

#### **`barycenter_analysis/`** - Spatial Feature Investigation
Directory containing my investigation into whether barycentric coordinates were helping or hurting:
- Analysis of energy-weighted center positions
- Feature importance work
- Part of debugging why my 5-feature approach sometimes performed worse

## Configuration and Environment

### **CNN Development.md/pdf
The latest update on my personal notes to develop the CNN. These are designed really only for me, and the pdf might not be as updated as the markdown. The markdown lacks images, instead references to files on my personal machine. 
 
#### **`configs/`** - YAML Configuration System
Directory for hyperparameter specifications. This was planned for CONDOR batch job submission but I'm still working on properly setting this up. 

## Jupyter Notebooks - Exploratory Analysis

#### **`mass_prediction.ipynb`** - Mass Regression Analysis
Explores the mass prediction head of my multi-task models.

#### **`gridResolution.ipynb`** - Spatial Resolution Study
Investigation of whether increasing from 32x32 to 64x64 binning helped with Gabe's "smeared" shower hypothesis.

#### **`hdf5comparer.ipynb`** - Dataset Comparison
Utilities for comparing different HDF5 datasets when switching between data versions.

## Results and Output Directories

### **`output/`** - Main Results Directory
Contains subdirectories for each model architecture with:
- Trained model weights (.pth files)
- Training curves and performance plots
- ROC curves and confusion matrices
- CSV files with detailed metrics

### **`comparison_results/`** - Cross-Architecture Analysis
Generated by `modelGroupAnalysis.py`:
- Standardized confusion matrices
- Activation visualizations for sample events
- Robustness test results
- Ensemble performance comparisons

### **`oldDataModels/`** - Legacy Models
Models trained on the original center-only collision data before switching to Gabe's smeared data.

## Usage Examples

### Basic Training Pipeline
```bash
# 1. Preprocess data
python preprocess.py \
    --train /path/to/train.h5 \
    --val /path/to/val.h5 \
    --test /path/to/test.h5 \
    --out-dir ./preprocessed \
    --grid-size 64 \
    --norm cluster

# 2. Train model
python trainingMain.py \
    --model SSAL \
    --epochs 20 \
    --batch-size 32 \
    --learning-rate 0.001

# 3. Analyze results
python rocCurveAnalysis.py
python cnnScore2DPlot.py
```

### Multi-Task Training with Sparse Convolutions
```bash
# Preprocess for SpConv with multi-task features
python preprocess.py \
    --out-dir ./multiTask \
    --grid-size 64 \
    --norm max_cell

# Train with both classification and mass regression
python trainingMain.py \
    --model SpConv_SS3L \
    --alpha 1.0 \
    --beta 0.3 \
    --epochs 30
```

### Comprehensive Model Comparison
```bash
# Run full architecture comparison
python modelGroupAnalysis.py

# Generate mass-dependent ROC analysis
python rocCurveAnalysis.py

# Create 2D visualization heatmaps
python cnnScore2DPlot.py
```

