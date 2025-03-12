
import json
import os
MAIN_PATH = "/data/azamer/ALP_HDF5/"
TRAIN_PATH = MAIN_PATH + "preprocessed/train_data_metadata.json"
TEST_PATH = MAIN_PATH + "preprocessed/test_data_metadata.json"
VAL_PATH = MAIN_PATH + "preprocessed/val_data_metadata.json"
import torch
from torch.utils.data import Dataset, DataLoader

import gc

class ChunkedPreprocessedDataset(Dataset):
    """Dataset for chunked preprocessed data"""
    def __init__(self, metadata_path, max_chunks_in_memory=2):
        print(f"Loading dataset metadata from {metadata_path}")
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        self.base_dir = os.path.dirname(metadata_path)
        self.n_events = self.metadata['n_events']
        self.chunk_size = self.metadata['chunk_size']
        self.grid_size = self.metadata['grid_size']
        self.max_chunks = max_chunks_in_memory
        self.chunks = {}  # Cache for loaded chunks
        self.chunk_usage = []  # Track usage for LRU cache
        
        print(f"Dataset has {self.n_events} events in {len(self.metadata['chunk_files'])} chunks")
        
    def __len__(self):
        return self.n_events
    
    def __getitem__(self, idx):
        # Determine which chunk this index belongs to
        chunk_idx = idx // self.chunk_size
        local_idx = idx % self.chunk_size
        
        # Ensure chunk index is valid
        if chunk_idx >= len(self.metadata['chunk_files']):
            raise IndexError(f"Index {idx} out of range for dataset with {self.n_events} events")
        
        # Load chunk if not already cached
        if chunk_idx not in self.chunks:
            # If cache is full, remove least recently used chunk
            if len(self.chunks) >= self.max_chunks:
                lru_chunk = self.chunk_usage.pop(0)
                if lru_chunk in self.chunks:
                    del self.chunks[lru_chunk]
                    # Force garbage collection to free memory
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            
            # Load chunk
            chunk_file = os.path.join(self.base_dir, self.metadata['chunk_files'][chunk_idx])
            try:
                self.chunks[chunk_idx] = torch.load(chunk_file, weights_only=False)
                # print(f"Loaded chunk {chunk_idx} into memory")
            except Exception as e:
                raise RuntimeError(f"Error loading chunk {chunk_idx} from {chunk_file}: {e}")
        
        # Update usage for LRU cache
        if chunk_idx in self.chunk_usage:
            self.chunk_usage.remove(chunk_idx)
        self.chunk_usage.append(chunk_idx)
        
        # Get item from chunk
        chunk_data = self.chunks[chunk_idx]
        if local_idx >= len(chunk_data['grids']):
            # Handle the case where the last chunk might be smaller
            if chunk_idx == len(self.metadata['chunk_files'])-1:
                # For the last chunk, we may have fewer events
                local_idx = local_idx % len(chunk_data['grids'])
            else:
                raise IndexError(f"Local index {local_idx} out of range for chunk {chunk_idx}")
        
        return chunk_data['grids'][local_idx], chunk_data['labels'][local_idx]

