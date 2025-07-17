# ChunkedPreprocessedDataset.py
import os
import json
import torch
import gc
from torch.utils.data import Dataset


class ChunkedPreprocessedDataset(Dataset):
    """Dataset for chunked preprocessed data with memory management"""

    def __init__(self, metadata_path, max_chunks_in_memory=1):
        """
        Initialize dataset from preprocessed chunks

        Args:
            metadata_path: Path to metadata JSON file
            max_chunks_in_memory: Maximum number of chunks to keep in memory
        """
        print(f"Loading dataset metadata from {metadata_path}")
        with open(metadata_path, "r") as f:
            self.metadata = json.load(f)

        self.base_dir = os.path.dirname(metadata_path)
        self.n_events = self.metadata["n_events"]
        self.chunk_size = self.metadata["chunk_size"]
        self.grid_size = self.metadata["grid_size"]
        self.max_chunks = max_chunks_in_memory
        self.chunks = {}  # Cache for loaded chunks
        self.chunk_usage = []  # Track usage for LRU cache

        # Total number of chunks
        self.n_chunks = len(self.metadata["chunk_files"])

        print(f"Dataset has {self.n_events} events across {self.n_chunks} chunks")
        print(f"Using memory-efficient loading with max {self.max_chunks} chunks in memory")

        # Initialize event-to-chunk mapping for faster lookup
        self.event_to_chunk = {}
        self.event_to_local_idx = {}

        current_idx = 0
        for chunk_idx, chunk_file in enumerate(self.metadata["chunk_files"]):
            # For most chunks, size is self.chunk_size
            chunk_size = self.chunk_size

            # For the last chunk, size might be different
            if chunk_idx == self.n_chunks - 1:
                remaining = self.n_events - current_idx
                if remaining > 0:
                    chunk_size = remaining

            # Map each event index to its chunk and local index
            for i in range(chunk_size):
                self.event_to_chunk[current_idx] = chunk_idx
                self.event_to_local_idx[current_idx] = i
                current_idx += 1

        # Preload first chunk if possible
        if self.n_chunks > 0:
            self._load_chunk(0)

    def _load_chunk(self, chunk_idx):
        """Load a chunk into memory, managing cache size"""
        if chunk_idx in self.chunks:
            # Already loaded, just update usage
            if chunk_idx in self.chunk_usage:
                self.chunk_usage.remove(chunk_idx)
            self.chunk_usage.append(chunk_idx)
            return

        # If cache is full, remove least recently used chunk
        while len(self.chunks) >= self.max_chunks:
            if not self.chunk_usage:
                break

            lru_chunk = self.chunk_usage.pop(0)
            if lru_chunk in self.chunks:
                # Explicitly move tensors to CPU before deletion
                for key, value in self.chunks[lru_chunk].items():
                    if isinstance(value, torch.Tensor):
                        self.chunks[lru_chunk][key] = value.cpu()

                # Delete and clean up
                del self.chunks[lru_chunk]

                # Force garbage collection and clear CUDA cache
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Load new chunk
        chunk_file = os.path.join(self.base_dir, self.metadata["chunk_files"][chunk_idx])
        try:
            # Load with weights_only=False to handle numpy arrays
            chunk_data = torch.load(chunk_file, weights_only=False, map_location="cpu")
            # if "grids" in chunk_data:
            #     dense_grids = []
            #     for grid in chunk_data["grids"]:
            #         if hasattr(grid, 'is_sparse') and grid.is_sparse:
            #             dense_grids.append(grid.to_dense())
            #         else:
            #             dense_grids.append(grid)
            #     chunk_data["grids"] = dense_grids
            # else:
            #     if torch.is_tensor(chunk_data["grids"]) and chunk_data["grids"].is_sparse:
            #             chunk_data["grids"] = chunk_data["grids"].to_dense()
            self.chunks[chunk_idx] = chunk_data
            self.chunk_usage.append(chunk_idx)

            # Ensure all tensors are on CPU
            for key, value in self.chunks[chunk_idx].items():
                if isinstance(value, torch.Tensor):
                    self.chunks[chunk_idx][key] = value

            print(f"Loaded chunk {chunk_idx+1}/{self.n_chunks} into memory")

        except Exception as e:
            print(f"Error loading chunk {chunk_idx} from {chunk_file}: {e}")
            raise

    def __len__(self):
        """Return the number of events in the dataset"""
        return self.n_events

    def __getitem__(self, idx):
        """Get an item by index, loading chunks as needed"""
        if idx < 0 or idx >= self.n_events:
            raise IndexError(f"Index {idx} out of bounds for dataset with {self.n_events} events")

        # Look up which chunk contains this event
        chunk_idx = self.event_to_chunk.get(idx)
        if chunk_idx is None:
            chunk_idx = idx // self.chunk_size

        # Look up local index within the chunk
        local_idx = self.event_to_local_idx.get(idx)
        if local_idx is None:
            # Calculate manually if needed
            local_idx = idx % self.chunk_size

        self._load_chunk(chunk_idx)

        chunk_data = self.chunks[chunk_idx]

        # Verify the local index is valid
        if local_idx >= len(chunk_data["grids"]):
            raise IndexError(f"Local index {local_idx} out of range for chunk {chunk_idx}")

        grid = chunk_data["grids"][local_idx].cpu()
        label = chunk_data["labels"][local_idx].cpu()

        # if hasattr(grid, 'is_sparse') and grid.is_sparse:
        #     grid = grid.to_dense()

        return grid, label
# ALP vs. Photon CNN Analysis Codebase Documentation

## Project Overview

This codebase represents my research journey from March 2025 through July 2025 developing CNN architectures to distinguish Axion-Like Particles (ALPs) from background photons using ATLAS calorimeter simulation data. The project evolved significantly as I discovered and solved fundamental preprocessing issues, implemented sparse convolutions for efficiency, and explored multi-task learning approaches.

## Core Pipeline Components

### Main Workflow Scripts

#### **`trainingMain.py`** - Central Training Orchestrator
My primary training script that evolved to support multiple architectures and training strategies. After months of iteration, this handles:
- Multiple model architectures (MSAL, MS3L, SSAL, SS3L, SpConv_SS3L)
- Configurable hyperparameters via command line
- Multi-task learning with weighted loss functions (α for classification, β for mass regression)
- Memory-efficient chunk loading with timing diagnostics
- Early stopping and model checkpointing

**Key Discovery**: I found that multi-task learning (classification + mass regression) sometimes helped with generalization, though the optimal loss weighting required careful tuning.

#### **`preprocess.py`** - Data Preprocessing Pipeline
This script represents a major breakthrough in my research. Initially, I was losing all layer information during preprocessing - a critical discovery documented in my notes around iteration 3-4. The current version:
- Converts HDF5 calorimeter data to chunked tensor format
- Preserves layer-specific energy information (energy_layer1, energy_layer2, energy_layer3)
- Handles spatial binning with configurable grid sizes (32x32 vs 64x64)
- Supports multiple normalization strategies (cluster, max_cell, raw)
- Creates memory-efficient chunks to handle 2M+ event datasets

**Critical Note**: Earlier versions were collapsing layer information into single energy values, destroying the physics I needed to learn shower development patterns.

#### **`allInOne.sh`** - Complete Pipeline Runner
Convenience script that runs preprocessing through training. Created this after getting tired of manually chaining commands during hyperparameter sweeps.

### Dataset Handling Classes

#### **`ChunkedPreprocessedDataset.py`** - Memory-Efficient Data Loading
I developed this after running into severe memory constraints on gpu1. Features:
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

## Model Architectures

### Traditional CNN Models (`CNNs/`)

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

**Key Finding**: Single-stream models often performed as well as multi-stream, suggesting the physics-inspired architecture wasn't capturing meaningful differences.

### Sparse Convolution Models (`spCNN/`)

#### **`spCNN/SS3L.py`** - Sparse Single-Stream with Multi-Task Learning
My most sophisticated model, incorporating lessons learned throughout the project:
- Sparse 2D convolutions treating layers as channels
- Multi-task learning: classification + mass regression
- Shared backbone with separate heads
- ~2x speedup over dense convolutions

**Innovation**: The multi-task approach forces the model to learn mass-relevant features, potentially improving classification on difficult low-mass ALPs.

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

**Personal Note**: This was essential for understanding why different architectures showed identical performance despite very different designs.

#### **`rocCurveAnalysis.py`** - Mass-Dependent Performance Analysis
Critical for understanding my models' mass-dependent performance issues:
- ROC curves binned by ALP mass ranges
- Quantile-based binning for equal statistics per bin
- Revealed the fundamental challenge: terrible performance on low-mass ALPs
- Generates both individual and comparative mass-ROC plots

**Key Discovery**: Performance strongly correlates with mass (AUC 0.62 for low masses, 0.96 for high masses), suggesting the models learn high-mass features but struggle with subtle low-mass signatures.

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
- Supports the broader lab workflow

#### **`barycenter_analysis/`** - Spatial Feature Investigation
Directory containing my investigation into whether barycentric coordinates were helping or hurting:
- Analysis of energy-weighted center positions
- Feature importance studies
- Part of debugging why my 5-feature approach sometimes performed worse

## Configuration and Environment

#### **`environment_updated.yml`** - Conda Environment
Evolved environment specification including:
- PyTorch with CUDA support
- SpConv library for sparse convolutions
- All scientific computing dependencies (numpy, scipy, matplotlib, etc.)
- HDF5 handling libraries

#### **`configs/`** - YAML Configuration System
Directory for hyperparameter specifications. This was planned for CONDOR batch job submission but the timeline didn't allow full implementation.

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

## Research Journey Context

This codebase reflects several major pivots in my research:

1. **Layer Information Crisis (Iteration 3-4)**: Discovery that preprocessing was destroying layer information led to complete redesign of the preprocessing pipeline.

2. **Sparse Convolution Adoption (Iteration 5+)**: Recognition that 99.9% sparsity was hampering traditional CNNs led to SpConv implementation.

3. **Multi-Task Learning Exploration**: Hypothesis that forcing models to predict mass would improve classification on low-mass ALPs.

4. **Spatial Distribution Issues**: Discovery that model performance varied dramatically with spatial position, leading to extensive debugging of preprocessing assumptions.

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

## Current Status and Lessons Learned

As of July 2025, the project achieved:
- **Best Performance**: AUC ~0.85 on high-mass ALPs, ~0.63 overall
- **Key Insight**: Layer information preservation was crucial
- **Major Challenge**: Low-mass ALP classification remains difficult
- **Technical Success**: Sparse convolutions provided 2x speedup

The research highlighted that CNN success on this problem depends critically on:
1. Preserving physics-relevant features during preprocessing
2. Handling extreme sparsity appropriately
3. Understanding mass-dependent signature differences
4. Careful feature engineering vs. architectural complexity trade-offs

This codebase represents a complete research pipeline from data preprocessing through comprehensive model analysis, with extensive documentation of both successes and failures along the way.