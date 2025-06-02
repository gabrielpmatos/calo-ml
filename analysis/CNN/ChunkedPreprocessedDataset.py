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
            # Calculate manually if needed
            chunk_idx = idx // self.chunk_size

        # Look up local index within the chunk
        local_idx = self.event_to_local_idx.get(idx)
        if local_idx is None:
            # Calculate manually if needed
            local_idx = idx % self.chunk_size

        # Ensure the chunk is loaded
        self._load_chunk(chunk_idx)

        # Get item from chunk
        chunk_data = self.chunks[chunk_idx]

        # Verify the local index is valid
        if local_idx >= len(chunk_data["grids"]):
            raise IndexError(f"Local index {local_idx} out of range for chunk {chunk_idx}")

        grid = chunk_data["grids"][local_idx].cpu()
        label = chunk_data["labels"][local_idx].cpu()

        # if hasattr(grid, 'is_sparse') and grid.is_sparse:
        #     grid = grid.to_dense()

        return grid, label
