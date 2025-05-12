# check_data_ranges.py
from ChunkedPreprocessedDataset import ChunkedPreprocessedDataset
from torch.utils.data import DataLoader

# Check the actual data ranges in the preprocessed dataset
TEST_PATH = "/data/azamer/ALP_HDF5/preprocessed/test_data_metadata.json"


def check_data_ranges():
    """Check the actual value ranges in the preprocessed data"""

    print("Loading test dataset...")
    dataset = ChunkedPreprocessedDataset(TEST_PATH, max_chunks_in_memory=1)
    loader = DataLoader(dataset, batch_size=100, shuffle=False)

    # Track min/max per layer
    layer_mins = [float("inf")] * 6
    layer_maxs = [float("-inf")] * 6
    overall_min = float("inf")
    overall_max = float("-inf")

    print("Analyzing data ranges...")
    for i, (data, labels) in enumerate(loader):
        if i >= 10:  # Just check first 1000 samples
            break

        # data shape is (batch, 6, 32, 32)
        for layer in range(6):
            layer_data = data[:, layer, :, :]
            layer_min = layer_data.min().item()
            layer_max = layer_data.max().item()

            layer_mins[layer] = min(layer_mins[layer], layer_min)
            layer_maxs[layer] = max(layer_maxs[layer], layer_max)

        overall_min = min(overall_min, data.min().item())
        overall_max = max(overall_max, data.max().item())

    print("\n=== Data Range Analysis ===")
    print(f"Overall range: [{overall_min:.6f}, {overall_max:.6f}]")
    print("\nPer-layer ranges:")
    for layer in range(6):
        print(f"  Layer {layer}: [{layer_mins[layer]:.6f}, {layer_maxs[layer]:.6f}]")

    # Check if normalized to [0,1]
    if overall_max <= 1.0 and overall_min >= 0.0:
        print("\n✓ Data appears to be normalized to [0,1]")
    else:
        print("\n✗ Data is NOT normalized to [0,1]")

    # Check what uniform noise levels mean in this context
    print("\n=== Noise Level Interpretation ===")
    noise_levels = [0.005, 0.01, 0.05]
    for noise in noise_levels:
        print(f"\nNoise level {noise}:")
        print(f"  As absolute: ±{noise}")
        for layer in range(6):
            if layer_maxs[layer] > 0:
                pct = (noise / layer_maxs[layer]) * 100
                print(f"  As % of layer {layer} max: ±{pct:.1f}%")


if __name__ == "__main__":
    check_data_ranges()
