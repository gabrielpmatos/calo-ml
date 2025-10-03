# spCNN/SS3L_3D.py
# 3D SpConv Single Stream 3-Layer CNN with fixed pooling for small z-dimension

import spconv.pytorch as spconv
from torch import nn
from spconv.pytorch import SparseMaxPool3d


class CalorimeterCNN(nn.Module):
    """
    3D SpConv version with fixed pooling for 3-layer z-dimension
    """

    def __init__(self, input_shape=(144, 64, 3)):
        super().__init__()

        self.spatial_shape = input_shape  # (144, 64, 3)
        x_max, y_max, n_layers = input_shape

        # 3D Sparse Conv Block 1: Pool only x,y dimensions
        self.sparse_conv1 = spconv.SparseSequential(
            spconv.SparseConv3d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            SparseMaxPool3d(kernel_size=(2, 2, 1), stride=(2, 2, 1)),  # No z pooling
        )

        # 3D Sparse Conv Block 2: Pool only x,y dimensions  
        self.sparse_conv2 = spconv.SparseSequential(
            spconv.SparseConv3d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            SparseMaxPool3d(kernel_size=(2, 2, 1), stride=(2, 2, 1)),  # No z pooling
        )

        # 3D Sparse Conv Block 3: Final layer with z pooling
        self.sparse_conv3 = spconv.SparseSequential(
            spconv.SparseConv3d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            SparseMaxPool3d(kernel_size=(2, 2, 3), stride=(2, 2, 3)),  # Pool all 3 z layers
            spconv.ToDense(),
        )

        # Calculate flattened size: (144/8, 64/8, 3/3) = (18, 8, 1)
        self.flat_features = 128 * 18 * 8 * 1

        # Dropout layer (applied to dense tensor)
        self.dropout = nn.Dropout3d(0.2)

        # Shared fully connected backbone
        self.shared_fc = nn.Sequential(
            nn.Linear(self.flat_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        # Multi-task heads
        self.classification_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )
        
        self.mass_regression_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

        print("3D SpConv SS3L model initialized (fixed pooling)")
        print(f"  Spatial shape: {self.spatial_shape}")
        print("  Input channels: 1 (energy)")
        print(f"  Flattened features: {self.flat_features}")

    def forward(self, sparse_tensor):
        """Forward pass with fixed 3D pooling"""
        # Process through 3D sparse convolutions
        x = self.sparse_conv1(sparse_tensor)
        x = self.sparse_conv2(x)
        x = self.sparse_conv3(x)  # Converts to dense
        
        # Apply dropout to dense tensor
        x = self.dropout(x)

        # Flatten
        x = x.view(x.size(0), -1)

        # Shared feature extraction
        shared_features = self.shared_fc(x)
        
        # Multi-task outputs
        classification_output = self.classification_head(shared_features)
        mass_output = self.mass_regression_head(shared_features)
        
        return classification_output, mass_output