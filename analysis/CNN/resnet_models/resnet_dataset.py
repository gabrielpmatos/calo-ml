import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np


class DenseCalDataset(Dataset):
    """
    Dataset adapter to convert sparse calorimeter data to dense format for ResNet
    
    Converts from SpConv sparse format to standard dense tensors
    """
    
    def __init__(self, sparse_dataset):
        """
        Args:
            sparse_dataset: Original sparse dataset (spConvDataset)
        """
        self.sparse_dataset = sparse_dataset
        self.spatial_shape = (64, 64)  # Standard calorimeter grid
        self.n_layers = 3  # Number of calorimeter layers
        
    def __len__(self):
        return len(self.sparse_dataset)
    
    def __getitem__(self, idx):
        # Get sparse data
        sparse_data = self.sparse_dataset[idx]
        
        if len(sparse_data) == 3:  # Multitask: (sparse_tensor, target, mass)
            sparse_tensor, target, mass = sparse_data
            has_mass = True
        else:  # Single task: (sparse_tensor, target) 
            sparse_tensor, target = sparse_data
            mass = None
            has_mass = False
            
        # Convert sparse tensor to dense
        dense_tensor = self._sparse_to_dense(sparse_tensor)
        
        if has_mass:
            return dense_tensor, target, mass
        else:
            return dense_tensor, target
    
    def _sparse_to_dense(self, sparse_tensor):
        """Convert spconv.SparseConvTensor to dense torch.Tensor"""
        
        if hasattr(sparse_tensor, 'dense'):
            # If it has dense() method, use it
            dense = sparse_tensor.dense()
        elif hasattr(sparse_tensor, 'indices') and hasattr(sparse_tensor, 'features'):
            # Manual conversion from sparse representation
            batch_size = sparse_tensor.batch_size
            dense = torch.zeros(batch_size, self.n_layers, *self.spatial_shape)
            
            indices = sparse_tensor.indices
            features = sparse_tensor.features
            
            # Fill dense tensor from sparse representation
            for i in range(indices.shape[0]):
                batch_idx = indices[i, 0]
                layer_idx = indices[i, 1] 
                x_idx = indices[i, 2]
                y_idx = indices[i, 3]
                
                if (0 <= batch_idx < batch_size and 
                    0 <= layer_idx < self.n_layers and
                    0 <= x_idx < self.spatial_shape[0] and 
                    0 <= y_idx < self.spatial_shape[1]):
                    dense[batch_idx, layer_idx, x_idx, y_idx] = features[i]
        else:
            # Assume it's already a tensor, reshape as needed
            if isinstance(sparse_tensor, torch.Tensor):
                if len(sparse_tensor.shape) == 3:  # (layers, height, width)
                    dense = sparse_tensor.unsqueeze(0)  # Add batch dimension
                else:
                    dense = sparse_tensor
            else:
                raise ValueError(f"Unknown sparse tensor type: {type(sparse_tensor)}")
        
        # Ensure correct shape: (batch, channels, height, width)
        if len(dense.shape) == 3:  # Missing batch dimension
            dense = dense.unsqueeze(0)
        
        return dense


def create_dense_dataloader(sparse_dataset, batch_size=32, shuffle=True, num_workers=4):
    """
    Create DataLoader for dense ResNet training from sparse dataset
    
    Args:
        sparse_dataset: Original sparse dataset
        batch_size: Batch size for training
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
    
    Returns:
        DataLoader for dense data
    """
    dense_dataset = DenseCalDataset(sparse_dataset)
    
    return DataLoader(
        dense_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )


if __name__ == "__main__":
    print("Dense dataset adapter created for ResNet cross-training")
    print("Use create_dense_dataloader() to convert sparse datasets to dense format")
