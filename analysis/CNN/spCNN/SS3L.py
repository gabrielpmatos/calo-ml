# spconv_ss3l_model.py
# SpConv Single Stream 3-Layer CNN for ALP vs Photon Classification

import torch
import spconv.pytorch as spconv
from torch import nn


class CalorimeterCNN(nn.Module):
    """
    SpConv version of Single Stream 3-Layer CNN architecture
    
    Uses sparse 3D convolutions on calorimeter data (3 layers × 64×64 grid)
    Maintains sparsity until the final dense conversion for maximum efficiency
    
    Args:
        input_shape: (layers, height, width) - default (3, 64, 64)
    """
    
    def __init__(self, input_shape=(3, 64, 64)):
        super().__init__()
        
        self.input_shape = input_shape
        
        # Sparse Conv Block 1: Reduce from 3 layers to 2, spatial 64→32
        self.sparse_conv1 = spconv.SparseSequential(
            spconv.SparseConv3d(1, 32, kernel_size=(2, 5, 5), padding=(0, 2, 2)),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            spconv.SparseMaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.Dropout(0.1),
        )
        
        # Sparse Conv Block 2: Keep 2 layers, spatial 32→16  
        self.sparse_conv2 = spconv.SparseSequential(
            spconv.SparseConv3d(32, 64, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            spconv.SparseMaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.Dropout(0.2),
        )
        
        # Sparse Conv Block 3: Final processing, spatial 16→8, convert to dense
        self.sparse_conv3 = spconv.SparseSequential(
            spconv.SparseConv3d(64, 128, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            spconv.SparseMaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.Dropout(0.2),
            spconv.ToDense(),  # Convert to dense: [batch, 128, 2, 8, 8]
        )
        
        # Global average pooling to reduce to [batch, 128]
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        
        # Final classification layers
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        
        print(f"SpConv SS3L model initialized for input shape: {input_shape}")
    
    def forward(self, sparse_tensor):
        """
        Forward pass through SpConv layers
        
        Args:
            sparse_tensor: spconv.SparseConvTensor with features and indices
            
        Returns:
            torch.Tensor: [batch_size, 1] prediction scores
        """
        # Process through sparse convolutions (stays sparse)
        x = self.sparse_conv1(sparse_tensor)
        x = self.sparse_conv2(x)
        x = self.sparse_conv3(x)  # Now dense: [batch, 128, layers, height, width]
        
        # Global pooling: [batch, 128, layers, height, width] → [batch, 128, 1, 1, 1]
        x = self.global_pool(x)
        
        # Flatten: [batch, 128, 1, 1, 1] → [batch, 128]
        x = x.view(x.size(0), -1)
        
        # Final classification: [batch, 128] → [batch, 1]
        x = self.fc(x)
        
        return x
    
    def get_model_info(self):
        """Return model architecture information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "model_name": "SpConv_SS3L",
            "input_shape": self.input_shape,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "sparse_layers": 3,
            "dense_layers": 2,
        }


if __name__ == "__main__":
    # Test model creation
    print("Testing SpConv SS3L model...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SpConvCalorimeterCNN_SS3L()
    model = model.to(device)
    
    # Print model info
    info = model.get_model_info()
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    print("✅ SpConv SS3L model created successfully!")