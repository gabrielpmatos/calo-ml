# spconv_dataset.py
# SpConv dataset for loading cached SpConv tensors with memory management

import os
import json
import torch
import spconv.pytorch as spconv
import gc
from torch.utils.data import Dataset


class SpConvDataset(Dataset):
    """
    Dataset for loading cached SpConv tensors with memory management

    Loads SpConv-preprocessed chunks created by spconv_preprocessing.py
    Handles memory-efficient loading similar to ChunkedPreprocessedDataset
    """

    def __init__(self, metadata_path, max_chunks_in_memory=1):
        """
        Initialize SpConv dataset from preprocessed chunks

        Args:
            metadata_path: Path to SpConv metadata JSON file
            max_chunks_in_memory: Maximum number of chunks to keep in memory
        """
        print(f"Loading SpConv dataset metadata from {metadata_path}")
        with open(metadata_path, "r") as f:
            self.metadata = json.load(f)

        self.base_dir = os.path.dirname(metadata_path)
        self.n_events = self.metadata["n_events"]
        self.spatial_shape = tuple(self.metadata["spatial_shape"])  # (3, 64, 64)
        self.max_chunks = max_chunks_in_memory
        self.chunks = {}  # Cache for loaded chunks
        self.chunk_usage = []  # Track usage for LRU cache

        # Total number of chunks
        self.n_chunks = len(self.metadata["chunk_files"])

        print(f"SpConv dataset has {self.n_events} events across {self.n_chunks} chunks")
        print(f"Spatial shape: {self.spatial_shape}")
        if "preprocessing_info" in self.metadata:
            info = self.metadata["preprocessing_info"]
            print(f"Average points per event: {info.get('avg_points_per_event', 'unknown'):.1f}")
            print(f"Sparsity: {info.get('sparsity_percent', 'unknown'):.3f}%")
        print(f"Using memory-efficient loading with max {self.max_chunks} chunks in memory")
        if "features_per_voxel" in self.metadata:
            print(f"Features per voxel: {self.metadata['features_per_voxel']}")
        if "feature_names" in self.metadata:
            print(f"Feature names: {self.metadata['feature_names']}")
        # Build accurate event-to-chunk mapping by loading chunk metadata
        print("Building event-to-chunk mapping...")
        self.event_to_chunk = {}
        self.event_to_local_idx = {}

        # Use original chunk_size from metadata (should be consistent)
        estimated_chunk_size = self.metadata.get("chunk_size", 10000)
        if isinstance(estimated_chunk_size, str):
            estimated_chunk_size = 10000  # fallback

        current_idx = 0
        for chunk_idx in range(self.n_chunks):
            # For last chunk, calculate remainder
            if chunk_idx == self.n_chunks - 1:
                chunk_size = self.n_events - current_idx
            else:
                chunk_size = min(estimated_chunk_size, self.n_events - current_idx)

            # Map events in this chunk
            for local_idx in range(chunk_size):
                if current_idx >= self.n_events:
                    break
                self.event_to_chunk[current_idx] = chunk_idx
                self.event_to_local_idx[current_idx] = local_idx
                current_idx += 1

        print(f"Event mapping complete using estimated chunk size: {estimated_chunk_size}")

        # Verify mapping completeness
        if len(self.event_to_chunk) != self.n_events:
            print(f"Warning: Mapped {len(self.event_to_chunk)} events but expected {self.n_events}")

        # Preload first chunk if possible
        if self.n_chunks > 0:
            self._load_chunk(0)

    def _load_chunk(self, chunk_idx):
        """Load a SpConv chunk into memory, managing cache size"""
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
                # Clean up memory
                del self.chunks[lru_chunk]
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Load new chunk
        chunk_file = os.path.join(self.base_dir, self.metadata["chunk_files"][chunk_idx])
        try:
            chunk_data = torch.load(chunk_file, weights_only=False, map_location="cpu")
            self.chunks[chunk_idx] = chunk_data
            self.chunk_usage.append(chunk_idx)

            print(f"Loaded SpConv chunk {chunk_idx+1}/{self.n_chunks} ({chunk_data['n_events']} events)")

        except Exception as e:
            print(f"Error loading SpConv chunk {chunk_idx} from {chunk_file}: {e}")
            raise

    def __len__(self):
        """Return the number of events in the dataset"""
        return self.n_events

    def __getitem__(self, idx):
        """
        Get an item by index, loading chunks as needed

        Returns:
            features: [N, 1] tensor with energy values
            indices: [N, 3] tensor with [layer, height, width] coordinates
            spatial_shape: (3, 64, 64) spatial dimensions
            label: scalar label for this event
        """
        if idx < 0 or idx >= self.n_events:
            raise IndexError(f"Index {idx} out of bounds for dataset with {self.n_events} events")

        # Look up which chunk contains this event
        chunk_idx = self.event_to_chunk.get(idx)
        if chunk_idx is None:
            raise IndexError(f"No chunk mapping found for event {idx}")

        # Look up local index within the chunk
        local_idx = self.event_to_local_idx.get(idx)
        if local_idx is None:
            raise IndexError(f"No local index found for event {idx}")

        # Ensure the chunk is loaded
        self._load_chunk(chunk_idx)

        # Get item from chunk
        chunk_data = self.chunks[chunk_idx]

        # Verify the local index is valid
        if local_idx >= len(chunk_data["features"]):
            raise IndexError(
                f"Local index {local_idx} out of range for chunk {chunk_idx} (size: {len(chunk_data['features'])})"
            )

        # Get SpConv data (already in correct format)
        features = chunk_data["features"][local_idx]  # [N, 1]
        indices = chunk_data["indices"][local_idx]  # [N, 3]
        spatial_shape = chunk_data["spatial_shape"]  # (3, 64, 64)
        label = chunk_data["labels"][local_idx]  # scalar

        if "masses" in chunk_data:
            mass = chunk_data["masses"][local_idx]
            return features, indices, spatial_shape, label, mass
        else:
            # Fallback for old preprocessed data without masses
            mass = torch.tensor(0.0, dtype=torch.float32)
            # def mass 0
            return features, indices, spatial_shape, label, mass


def spconv_2d_collate(batch, device="cpu"):
    """
    Custom collate function for 2D SpConv tensors with channels

    Args:
        batch: List of (features, indices, spatial_shape, label) tuples
               where features are [N, 3] (3 channels)
               and indices are [N, 2] (x, y coordinates)

    Returns:
        spconv_tensor: spconv.SparseConvTensor with multi-channel features
        labels: torch.Tensor of labels
    """
    all_features = []
    all_indices = []
    all_labels = []
    all_masses = []
    spatial_shape = None
    n_channels = None

    for batch_idx, batch_item in enumerate(batch):
        if len(batch_item) == 5:
            features, indices, shape, label, mass = batch_item
        else:  # Backward compatibility
            features, indices, shape, label = batch_item
            mass = torch.tensor(0.0, dtype=torch.float32)
        if spatial_shape is None:
            spatial_shape = shape
        if n_channels is None and features.shape[0] > 0:
            n_channels = features.shape[1]  # Should be 3

        # Add batch index to indices: [N, 2] -> [N, 3] with [batch, x, y]
        indices = indices.to(torch.int32)
        if indices.shape[0] > 0:
            batch_indices = torch.full((indices.shape[0], 1), batch_idx, dtype=torch.int32)
            indices_with_batch = torch.cat([batch_indices, indices], dim=1)
        else:
            indices_with_batch = torch.zeros((0, 3), dtype=torch.int32)

        all_features.append(features)
        all_indices.append(indices_with_batch)
        all_labels.append(label)
        all_masses.append(mass)

    # Combine all samples
    if len(all_features) > 0 and any(f.shape[0] > 0 for f in all_features):
        combined_features = torch.cat(all_features, dim=0)
        combined_indices = torch.cat(all_indices, dim=0)
    else:
        combined_features = torch.zeros((0, n_channels or 3), dtype=torch.float32)
        combined_indices = torch.zeros((0, 3), dtype=torch.int32)

    combined_labels = torch.stack(all_labels)
    combined_masses = torch.stack(all_masses)

    # Move to device
    combined_features = combined_features.to(device)
    combined_indices = combined_indices.to(device)
    combined_labels = combined_labels.to(device)
    combined_masses = combined_masses.to(device)

    # Create 2D SpConv tensor with channels
    spconv_tensor = spconv.SparseConvTensor(
        features=combined_features,  # [N, 3] - 3 channels
        indices=combined_indices,  # [N, 3] - [batch, x, y]
        spatial_shape=spatial_shape,  # (64, 64)
        batch_size=len(batch),
    )

    return spconv_tensor, combined_labels, combined_masses


def make_spconv_collate_fn(device):
    """
    Factory function to create device-specific collate function

    Args:
        device: torch.device or string

    Returns:
        Collate function that places tensors on specified device
    """

    def collate_fn(batch):
        return spconv_2d_collate(batch, device)

    return collate_fn


def get_dataloader(dataset, batch_size, device, shuffle=True, num_workers=0):
    """
    Convenience function to create DataLoader with SpConv collate function

    Args:
        dataset: SpConvDataset instance
        batch_size: Batch size for training
        device: Device to place tensors on
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes

    Returns:
        torch.utils.data.DataLoader configured for SpConv
    """
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=make_spconv_collate_fn(device),
        num_workers=num_workers,
        pin_memory=False,  # Always False - our collate_fn handles device placement
        drop_last=False,
    )


if __name__ == "__main__":
    # Test dataset loading
    print("Testing SpConv dataset...")

    # You'll need to update this path to your SpConv metadata
    TEST_PATH = "/eos/user/a/azamer/data/ALP_HDF5/spConv/preprocessed/test_data_spconv_metadata_spconv.json"

    if os.path.exists(TEST_PATH):
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"Using device: {device}")

            dataset = SpConvDataset(TEST_PATH, max_chunks_in_memory=1)

            print("\nDataset info:")
            print(f"  Events: {len(dataset)}")
            print(f"  Spatial shape: {dataset.spatial_shape}")
            print(f"  Chunk sizes: {dataset.chunk_sizes}")

            # Test getting a few samples
            for i in range(min(3, len(dataset))):
                features, indices, spatial_shape, label, mass = dataset[i]
                print(f"\nSample {i}:")
                print(f"  Features shape: {features.shape}")
                print(f"  Feature count per voxel: {features.shape[1] if features.shape[0] > 0 else 'N/A'}")
                print(f"  Indices shape: {indices.shape}")
                print(f"  Spatial shape: {spatial_shape}")
                print(f"  Label: {label}")
                print(f"  Non-zero points: {features.shape[0]}")

            # Test dataloader
            print("\nTesting dataloader...")
            loader = get_dataloader(dataset, batch_size=4, device=device, shuffle=False)

            spconv_tensor, labels, masses = next(iter(loader))
            print(f"  Batch size: {spconv_tensor.batch_size}")
            print(f"  Total points: {spconv_tensor.features.shape[0]}")
            print(f"  Labels shape: {labels.shape}")
            print(f"  Device: {spconv_tensor.features.device}")

            print("✅ SpConv dataset test successful!")

        except Exception as e:
            print(f"❌ SpConv dataset test failed: {e}")
            import traceback

            traceback.print_exc()
    else:
        print(f"❌ Test metadata file not found: {TEST_PATH}")
        print("Update TEST_PATH with your actual SpConv metadata file")
