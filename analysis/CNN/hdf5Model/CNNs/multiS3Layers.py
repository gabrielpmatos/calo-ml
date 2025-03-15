from torch import nn

import torch
import torch.nn.functional as F
import numpy as np


class CalorimeterCNN(nn.Module):
    """
    Modified multi-stream CNN architecture that only processes the first 3 layers
    while maintaining the same input structure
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

        # Cross-connection only for layer 1-2 (negative correlation)
        self.cross_12 = nn.Conv2d(16, 16, kernel_size=1)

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
            x = torch.zeros(1, *input_shape)
            dummy_processed = self._process_streams(x)
            dummy_merged = self.merged_conv(dummy_processed)
            self.flat_features = int(np.prod(dummy_merged.shape[1:]))

        # Final fully connected layers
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

    def _process_streams(self, x):
        # Split input by layer
        x_layers = torch.split(x, 1, dim=1)

        # Process only the first 3 layers meaningfully
        l1 = self.layer1_stream(x_layers[0])
        l2 = self.layer2_stream(x_layers[1])
        l3 = self.layer3_stream(x_layers[2])

        # Create zero-filled tensors for layers 4-6
        # (still using the original inputs)
        l4 = torch.zeros_like(l1)
        # Same shape as l1 but filled with zeros
        l5 = torch.zeros(l1.shape[0], 8, l1.shape[2], l1.shape[3], device=l1.device)
        l6 = torch.zeros(l1.shape[0], 4, l1.shape[2], l1.shape[3], device=l1.device)

        # Apply cross-connection only between layers 1 & 2
        l1_adapted = self.cross_12(l1)
        l2 = l2 - 0.2 * F.interpolate(l1_adapted, size=l2.shape[2:], mode="bilinear", align_corners=False)

        # Concatenate all layer outputs (including the zeroed-out ones)
        return torch.cat([l1, l2, l3, l4, l5, l6], dim=1)

    def forward(self, x):
        # Same forward pass as original
        x = self._process_streams(x)

        # Further processing with merged features
        x = self.merged_conv(x)

        # Flatten features
        x = x.view(x.size(0), -1)

        # Final classification
        x = self.fc(x)
        return x
