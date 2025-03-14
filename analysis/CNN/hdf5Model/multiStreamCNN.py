from torch import nn

import torch
import torch.nn.functional as F
import numpy as np


class CalorimeterCNN(nn.Module):
    """
    Multi-stream CNN architecture for calorimeter data based on DenseNet principles
    """

    def __init__(self, input_shape=(6, 64, 64)):
        super().__init__()

        # Split processing for each calorimeter layer with appropriate kernel sizes
        # Layer 1 stream (narrowest spread)
        self.layer1_stream = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
        )

        # Layer 2 stream (medium spread)
        self.layer2_stream = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
        )

        # Layer 3 stream (wider spread)
        self.layer3_stream = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
        )

        # Layer 4 stream (wider spread)
        self.layer4_stream = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
        )

        # Layer 5 stream (wider spread)
        self.layer5_stream = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=7, padding=3),  # Reduced filters due to sparsity
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
        )

        # Layer 6 stream (extremely wide but very sparse)
        self.layer6_stream = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=9, padding=4),  # Minimal filters due to extreme sparsity
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.3),
        )

        # Cross-connection layers (for layer correlations)
        self.cross_12 = nn.Conv2d(16, 16, kernel_size=1)  # Layer 1->2 (negative correlation)
        self.cross_56 = nn.Conv2d(8, 4, kernel_size=1)  # Layer 5->6 (positive correlation)

        # Second stage: process merged features
        self.merged_conv = nn.Sequential(
            nn.Conv2d(16 + 16 + 16 + 16 + 8 + 4, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
        )

        # Calculate flattened size
        with torch.no_grad():
            # Setup placeholder tensors
            x = torch.zeros(1, *input_shape)
            dummy_processed = self._process_streams(x)
            dummy_merged = self.merged_conv(dummy_processed)
            self.flat_features = int(np.prod(dummy_merged.shape[1:]))

        # Final fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(self.flat_features, 256),  # Reduced from 512 to save parameters
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),  # Reduced from 256 to save parameters
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def _process_streams(self, x):
        # Split input by layer
        x_layers = torch.split(x, 1, dim=1)

        # Process each layer through its dedicated stream
        l1 = self.layer1_stream(x_layers[0])
        l2 = self.layer2_stream(x_layers[1])
        l3 = self.layer3_stream(x_layers[2])
        l4 = self.layer4_stream(x_layers[3])
        l5 = self.layer5_stream(x_layers[4])
        l6 = self.layer6_stream(x_layers[5])

        # Apply cross-connections (based on layer correlations)
        # Negative correlation between layers 1 & 2 (subtract)
        l1_adapted = self.cross_12(l1)
        l2 = l2 - 0.2 * F.interpolate(l1_adapted, size=l2.shape[2:], mode="bilinear", align_corners=False)

        # Positive correlation between layers 5 & 6 (add)
        l5_adapted = self.cross_56(l5)
        l6 = l6 + 0.5 * F.interpolate(l5_adapted, size=l6.shape[2:], mode="bilinear", align_corners=False)

        # Concatenate all layer outputs
        return torch.cat([l1, l2, l3, l4, l5, l6], dim=1)

    def forward(self, x):
        # Process through layer-specific streams with cross-connections
        x = self._process_streams(x)

        # Further processing with merged features
        x = self.merged_conv(x)

        # Flatten features
        x = x.view(x.size(0), -1)

        # Final classification
        x = self.fc(x)

        return x
