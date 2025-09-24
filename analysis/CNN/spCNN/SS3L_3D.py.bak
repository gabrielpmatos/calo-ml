 # spCNN/SS3L_3D.py
# 3D SpConv Single Stream 3-Layer CNN using true 3D convolutions

import spconv.pytorch as spconv
from torch import nn
from spconv.pytorch import SparseMaxPool3d


class CalorimeterCNN(nn.Module):
    """
    3D SpConv version of Single Stream 3-Layer CNN architecture

    Uses sparse 3D convolutions on calorimeter data with coordinates (x, y, layer)
    Each voxel has single energy feature - no artificial layer alignment

    Args:
        input_shape: (x_max, y_max, n_layers) - default (144, 64, 3)
    """

    def __init__(self, input_shape=(144, 64, 3)):
        super().__init__()

        self.spatial_shape = input_shape  # (144, 64, 3)
        x_max, y_max, n_layers = input_shape

        # 3D Sparse Conv Block 1: Process single energy channel input
        self.sparse_conv1 = spconv.SparseSequential(
            spconv.SparseConv3d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            SparseMaxPool3d(kernel_size=2, stride=2),  # Reduces spatial dimensions
        )

        # 3D Sparse Conv Block 2: Learn cross-layer correlations
        self.sparse_conv2 = spconv.SparseSequential(
            spconv.SparseConv3d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            SparseMaxPool3d(kernel_size=2, stride=2),
        )

        # 3D Sparse Conv Block 3: Final feature extraction
        self.sparse_conv3 = spconv.SparseSequential(
            spconv.SparseConv3d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            SparseMaxPool3d(kernel_size=2, stride=2),
            spconv.ToDense(),  # Convert to dense: [batch, 128, x/8, y/8, layers/8]
        )

        # Calculate flattened size after 3D convolutions
        # After 3 pooling operations: (144/8, 64/8, 3/8) = (18, 8, 1) minimum
        # But layer dimension might not divide evenly, so be conservative
        self.flat_features = 128 * 18 * 8 * max(1, n_layers // 8)

        # Dropout layers
        self.dropout1 = nn.Dropout3d(0.1)
        self.dropout2 = nn.Dropout3d(0.2) 
        self.dropout3 = nn.Dropout3d(0.2)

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
            nn.Sigmoid(),
        )
        
        self.mass_regression_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

        print("3D SpConv SS3L model initialized")
        print(f"  Spatial shape: {self.spatial_shape}")
        print(f"  Input channels: 1 (energy)")
        print(f"  Flattened features: {self.flat_features}")

    def forward(self, sparse_tensor):
        """
        Forward pass through 3D SpConv layers

        Args:
            sparse_tensor: spconv.SparseConvTensor with 3D coordinates [batch, x, y, layer]
                          and features [N, 1] (single energy channel)

        Returns:
            tuple: (classification_output, mass_output)
        """
        # Process through 3D sparse convolutions
        x = self.sparse_conv1(sparse_tensor)
        x = self.dropout1(x)
        
        x = self.sparse_conv2(x)
        x = self.dropout2(x)
        
        x = self.sparse_conv3(x)
        x = self.dropout3(x)

        # Flatten: [batch, 128, x', y', z'] → [batch, flat_features]
        x = x.view(x.size(0), -1)

        # Shared feature extraction
        shared_features = self.shared_fc(x)
        
        # Multi-task outputs
        classification_output = self.classification_head(shared_features)
        mass_output = self.mass_regression_head(shared_features)
        
        return classification_output, mass_output

    def get_model_info(self):
        """Return model architecture information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        shared_params = sum(p.numel() for p in self.shared_fc.parameters())
        class_params = sum(p.numel() for p in self.classification_head.parameters())
        mass_params = sum(p.numel() for p in self.mass_regression_head.parameters())
        conv_params = total_params - shared_params - class_params - mass_params
        
        return {
            "model_name": "SpConv_SS3L_3D",
            "spatial_shape": self.spatial_shape,
            "input_channels": 1,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "conv_parameters": conv_params,
            "shared_fc_parameters": shared_params,
            "classification_head_parameters": class_params,
            "mass_regression_head_parameters": mass_params,
            "architecture": "Multi-Task 3D Sparse CNN with shared backbone",
            "tasks": ["binary_classification", "mass_regression"],
            "coordinate_system": "3D (x, y, layer)",
        }