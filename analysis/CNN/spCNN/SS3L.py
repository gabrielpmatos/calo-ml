# spconv_ss3l_2d_model.py
# SpConv Single Stream 3-Layer CNN using 2D convolutions with layers as channels

import torch
import spconv.pytorch as spconv
from torch import nn
import numpy as np
from spconv.pytorch import SparseConv2d, SparseMaxPool2d, SparseSequential, ToDense

class CalorimeterCNN(nn.Module):
    """
    SpConv version of Single Stream 3-Layer CNN architecture
    
    Uses sparse 2D convolutions on calorimeter data (64×64 grid)
    with 3 layers treated as input channels
    
    Args:
        input_shape: (layers, height, width) - default (3, 64, 64)
    """
    
    def __init__(self, input_shape=(3, 64, 64)):
        super().__init__()
        
        self.n_layers = input_shape[0]  # 3 calorimeter layers as channels
        self.spatial_shape = input_shape[1:]  # (64, 64)
        
        # Sparse Conv Block 1: Process 3 input channels
        self.sparse_conv1 = spconv.SparseSequential(
            spconv.SparseConv2d(self.n_layers, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            SparseMaxPool2d(kernel_size=2, stride=2),  # 64→32
        )
        
        # Sparse Conv Block 2
        self.sparse_conv2 = spconv.SparseSequential(
            spconv.SparseConv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            SparseMaxPool2d(kernel_size=2, stride=2),  # 32→16
        )
        
        # Sparse Conv Block 3: Convert to dense after this
        self.sparse_conv3 = spconv.SparseSequential(
            spconv.SparseConv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            SparseMaxPool2d(kernel_size=2, stride=2),  # 16→8
            spconv.ToDense(),  # Convert to dense: [batch, 128, 8, 8]
        )
        
        # Calculate flattened size after convolutions
        # After 3 pooling layers: 64→32→16→8
        self.flat_features = 128 * 8 * 8  # 8192
        
        # Dropout layers (applied after sparse→dense conversion)
        self.dropout1 = nn.Dropout2d(0.1)
        self.dropout2 = nn.Dropout2d(0.2)
        self.dropout3 = nn.Dropout2d(0.2)
        
        # Final classification layers (matching original SS3L)
        self.fc = nn.Sequential(
            nn.Linear(self.flat_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        
        print(f"SpConv SS3L 2D model initialized")
        print(f"  Input channels (layers): {self.n_layers}")
        print(f"  Spatial shape: {self.spatial_shape}")
        print(f"  Flattened features: {self.flat_features}")
    
    def forward(self, sparse_tensor):
        """
        Forward pass through SpConv 2D layers
        
        Args:
            sparse_tensor: spconv.SparseConvTensor with multi-channel features
            
        Returns:
            torch.Tensor: [batch_size, 1] prediction scores
        """
        # Process through sparse convolutions
        x = self.sparse_conv1(sparse_tensor)
        
        # Apply dropout to intermediate dense representation if needed
        # Note: SpConv doesn't have native dropout, so we skip it in sparse layers
        
        x = self.sparse_conv2(x)
        x = self.sparse_conv3(x)  # Now dense: [batch, 128, 8, 8]
        
        # Apply dropout to dense output
        x = self.dropout3(x)
        
        # Flatten: [batch, 128, 8, 8] → [batch, 8192]
        x = x.view(x.size(0), -1)
        
        # Final classification
        x = self.fc(x)
        
        return x
    
    def get_model_info(self):
        """Return model architecture information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "model_name": "SpConv_SS3L_2D",
            "input_channels": self.n_layers,
            "spatial_shape": self.spatial_shape,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "architecture": "2D Sparse CNN with layers as channels",
        }