# ATLAS Dataset Preprocessing - Unbinned Approach

Preprocessing pipeline for ATLAS H→γγ dataset using truly unbinned cells with barycenter-relative coordinates.

## Overview

This preprocessing approach differs fundamentally from the old ALP dataset preprocessing:

### Key Differences

| Feature | Old ALP Dataset | New ATLAS Dataset |
|---------|-----------------|-------------------|
| **Coordinate System** | Cartesian (x, y) detector coords | Barycentric (η, φ) shower-relative |
| **Aggregation** | Cells at same (x,y) bin aggregated | **No aggregation** - each cell separate |
| **Feature Channels** | 3 (E_L0, E_L1, E_L2) | **5 (E_L0, E_L1, E_L2, η, φ)** |
| **Spatial Grid** | 144 × 64 (9,216 bins) | **1000 × 1000 (1M bins)** |
| **Cells per Event** | ~200 (capped) | **~79 (EM layers only)** |
| **Translation Invariance** | No (position-dependent) | **Yes (barycenter-centered)** |

### Why Unbinned?

1. **Preserves granularity**: Each cell's exact position retained in features
2. **Faster processing**: Fewer cells per event (~79 vs ~200)
3. **Better physics**: Translation-invariant coordinates
4. **No information loss**: Fine-grained position in eta/phi features

## Tensor Structure

### Per Event

```python
indices:  (N_cells, 2)   dtype=int32     # Discretized [eta_bin, phi_bin]
features: (N_cells, 5)   dtype=float32   # [E_L0, E_L1, E_L2, η_rel, φ_rel]
spatial_shape: (1000, 1000)              # Grid for indexing
```

### Feature Vector Breakdown

For each cell:
```
features[i] = [E_layer0, E_layer1, E_layer2, eta_barycenter_sub, phi_barycenter_sub]
```

**Example:** Cell in layer 1 with energy 0.5 at position (η=0.01, φ=-0.05)
```python
features[i] = [0.0, 0.5, 0.0, 0.01, -0.05]
```

Only one energy channel is non-zero per cell (one-hot encoding for layers).

### Spatial Indexing

Continuous barycenter-subtracted coordinates are discretized to integer grid:

```python
# Default ranges (with margin beyond 99th percentile)
eta_range = (-0.08, 0.08)   # Span: 0.16
phi_range = (-0.70, 0.70)   # Span: 1.40

# Discretization (1000 bins)
eta_idx = int((eta - eta_min) / (eta_max - eta_min) * 999)
phi_idx = int((phi - phi_min) / (phi_max - phi_min) * 999)

# Resolution
eta_resolution = 0.00016 per bin
phi_resolution = 0.00140 per bin
```

## Usage

### Quick Test (1000 events)

```bash
cd atlas_preprocessing_prototype
python test_preprocessing.py --max-events 1000
```

This will:
- Process 1000 events from TEST split
- Save to `./atlas_test_output/`
- Print detailed statistics
- Verify unbinned structure (no duplicate positions)

### Full Dataset Preprocessing

**Process all splits:**
```bash
python atlas_preprocess_unbinned.py \
    --train /path/to/TRAIN.h5 \
    --val /path/to/VAL.h5 \
    --test /path/to/TEST.h5 \
    --out-dir /path/to/output \
    --grid-size 1000 \
    --batch-size 100 \
    --chunk-size 10000
```

**Test split only (for quick validation):**
```bash
python atlas_preprocess_unbinned.py \
    --test /path/to/TEST.h5 \
    --out-dir ./atlas_output \
    --test-only \
    --max-events 5000
```

### Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--train` | ATLAS-test/...TRAIN.h5 | Training data path |
| `--val` | ATLAS-test/...VAL.h5 | Validation data path |
| `--test` | ATLAS-test/...TEST.h5 | Test data path |
| `--out-dir` | ./atlas_preprocessed | Output directory |
| `--grid-size` | 1000 | Spatial grid dimension (N×N) |
| `--batch-size` | 100 | Events per processing batch |
| `--chunk-size` | 10000 | Events per saved chunk |
| `--test-only` | False | Process only test split |
| `--max-events` | None | Limit events (for testing) |
| `--n-layers` | 3 | EM layers to use (0, 1, 2) |

## Integration with Training Pipeline

### 1. Load Preprocessed Data

The preprocessed data is compatible with the existing `SpConvDataset` loader:

```python
from spCNN.spConvDataset import SpConvDataset, get_dataloader

# Load dataset
train_dataset = SpConvDataset(
    metadata_path="/path/to/train_data_metadata_spconv.json",
    max_chunks_in_memory=1
)

# Create dataloader
train_loader = get_dataloader(
    train_dataset,
    batch_size=256,
    device='cuda',
    shuffle=True,
    format_type='2d'  # Still 2D despite larger grid
)
```

### 2. Update Model Architecture

**Critical:** Change first convolution layer from 3 to 5 input channels

```python
# In spCNN/SS3L.py or your model file
class CalorimeterCNN(nn.Module):
    def __init__(self, input_shape=(5, 1000, 1000)):  # Changed from (3, 64, 64)
        super().__init__()

        self.n_layers = input_shape[0]  # Now 5 instead of 3
        self.spatial_shape = input_shape[1:]  # Now (1000, 1000)

        # First conv: 5 input channels instead of 3
        self.sparse_conv1 = spconv.SparseSequential(
            spconv.SparseConv2d(5, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            SparseMaxPool2d(kernel_size=2, stride=2),
        )

        # Rest of architecture unchanged
        ...
```

### 3. Training Configuration

```python
# Training settings
alpha = 1.0   # Classification loss weight
beta = 0.0    # Mass regression weight (masses are zeroed)

# Model initialization
model = CalorimeterCNN(input_shape=(5, 1000, 1000))
```

## Expected Performance

Based on analysis:

| Metric | Value |
|--------|-------|
| **Cells per event (avg)** | ~79 |
| **Cells per event (range)** | 34-195 |
| **Grid sparsity** | ~99.99% (79 / 1M bins) |
| **Memory per chunk** | ~same as old (fewer cells offset larger grid) |
| **Training speed** | **40-50% faster** (due to fewer cells) |

SpConv performance is dominated by number of active cells, not grid dimensions, so the larger spatial_shape (1000×1000) has minimal impact on training time.

## Coordinate System Details

### Barycenter-Subtracted Coordinates

ATLAS dataset provides `ph_cells_eta_barycenter_sub` and `ph_cells_phi_barycenter_sub`:
- **Already centered** at (0, 0) for each event
- **Translation-invariant**: Model learns shower shape, not detector position
- **Natural bounds**: No arbitrary clipping needed

### Physical Interpretation

- **η (eta)**: Pseudorapidity - logarithmic angle coordinate
- **φ (phi)**: Azimuthal angle around beam axis
- **Barycenter**: Energy-weighted center of calorimeter cluster

### Why η/φ Aspect Ratio ≠ 1?

The φ spread is ~3.6× larger than η spread because:
1. ATLAS EM calorimeter has finer granularity in η than φ
2. EM showers spread more azimuthally due to magnetic field effects
3. Different physical meaning of coordinates (η is logarithmic, φ is linear angle)

## Validation Checklist

After preprocessing, verify:

- [ ] Average cells/event ≈ 79 (EM layers)
- [ ] No duplicate positions per event (unbinned check)
- [ ] Feature ranges: E > 0, η ∈ [-0.08, 0.08], φ ∈ [-0.70, 0.70]
- [ ] Label distribution matches input dataset
- [ ] Chunk files load successfully
- [ ] Metadata JSON is valid
- [ ] spatial_shape = (1000, 1000)
- [ ] n_channels = 5

## Troubleshooting

### Issue: "Too many cells outside grid range"

**Solution:** Increase eta_range or phi_range in preprocessing:
```python
preprocess_atlas_dataset(..., eta_range=(-0.10, 0.10), phi_range=(-0.80, 0.80))
```

### Issue: "Model expects 3 channels but got 5"

**Solution:** Update model initialization to use `input_shape=(5, 1000, 1000)`

### Issue: "Out of memory during training"

**Solution:** Reduce batch size or increase `max_chunks_in_memory`:
```python
dataset = SpConvDataset(metadata_path, max_chunks_in_memory=2)
```

## Files Produced

```
output_dir/
├── train_data_chunk0_spconv.pt
├── train_data_chunk1_spconv.pt
├── ...
├── train_data_metadata_spconv.json
├── val_data_chunk0_spconv.pt
├── ...
├── val_data_metadata_spconv.json
├── test_data_chunk0_spconv.pt
├── ...
└── test_data_metadata_spconv.json
```

Each chunk `.pt` file contains:
- `features`: List of [N_cells, 5] tensors
- `indices`: List of [N_cells, 2] tensors
- `labels`: Event labels
- `masses`: Event masses (all zeros)
- `point_counts`: Cells per event
- `spatial_shape`: (1000, 1000)
- `n_channels`: 5

Metadata `.json` contains:
- Dataset info (events, chunks, shape)
- Feature and coordinate descriptions
- Preprocessing parameters

## Next Steps

1. **Test preprocessing** on small sample (1000 events)
2. **Validate outputs** using statistics from test script
3. **Update model** to accept 5 input channels
4. **Run full preprocessing** on all splits
5. **Train model** with alpha=1.0, beta=0.0
6. **Compare performance** with old ALP dataset results

## References

- Analysis report: `../ATLAS_BINNING_ANALYSIS_REPORT.md`
- Old preprocessing: `../preprocess.py`
- Model architecture: `../spCNN/SS3L.py`
- Dataset loader: `../spCNN/spConvDataset.py`
