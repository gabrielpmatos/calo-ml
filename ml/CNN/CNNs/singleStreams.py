from torch import nn
import torch
import numpy as np


class CalorimeterCNN(nn.Module):
    """
    Single stream CNN architecture for calorimeter data that processes all layers through
    the same convolutional pipeline instead of having separate streams per layer
    """

    def __init__(self, input_shape=(6, 32, 32)):
        super().__init__()

        self.n_layers, self.height, self.width = input_shape

        self.conv1 = nn.Sequential(
            nn.Conv2d(self.n_layers, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
        )

        # Calculate flattened size
        with torch.no_grad():
            x = torch.zeros(1, *input_shape)
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)
            self.flat_features = int(np.prod(x.shape[1:]))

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
        print("initialized single stream CNN")

    def forward(self, x):
        # Pass through convolutional layers
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)

        # Final classification
        x = self.fc(x)

        return x


class SingleStreamCNN_FirstThreeLayers(nn.Module):
    """
    Single stream CNN that only processes the first 3 layers of calorimeter data
    by zeroing out the last 3 layers before processing
    """

    def __init__(self, input_shape=(6, 32, 32)):
        super().__init__()

        # Core CNN is the same as the regular version
        self.base_cnn = CalorimeterCNN(input_shape)

    def forward(self, x):
        # Zero out last 3 layers (layers 3, 4, 5 in 0-indexed system)
        x_modified = x.clone()
        x_modified[:, 3:, :, :] = 0.0

        # Process through the base CNN
        return self.base_cnn(x_modified)
