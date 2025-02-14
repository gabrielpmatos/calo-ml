import torch
from torch.utils.data import TensorDataset, DataLoader, random_split
from pathlib import Path
import logging
from typing import Tuple, Dict
import torch.nn as nn
import torch.nn.functional as F

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from preprocess import _zip_events
from prototype import process_calorimeter_data


class PhysicsInformedSparseCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Input: [batch, 6, 32, 32]
        self.conv1 = nn.Conv2d(6, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        # After pool: [batch, 32, 16, 16]

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        # After pool: [batch, 64, 8, 8]

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        # After pool: [batch, 128, 4, 4]

        self.pool = nn.MaxPool2d(2)

        # Correct feature size for 32x32 input
        self.fc1_size = 128 * 4 * 4  # 2048

        # Fully connected layers scaled for new feature size
        self.fc1 = nn.Linear(self.fc1_size, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 1)

        self.dropout = nn.Dropout(0.3)

    def _debug_shape(self, x: torch.Tensor, name: str):
        """Helper to track tensor shapes during forward pass"""
        # print(f"{name} shape: {x.shape}")
        return x

    def forward(self, x):
        # Track shapes through the network
        x = self._debug_shape(x, "Input")

        # Early shower development (EM layers)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self._debug_shape(x, "After conv1")

        # Middle shower development
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self._debug_shape(x, "After conv2")

        # Late shower development (HAD layers)
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool(x)
        x = self._debug_shape(x, "After conv3")

        # Flatten with explicit size check
        batch_size = x.size(0)
        x = x.view(batch_size, -1)
        expected_size = self.fc1_size
        actual_size = x.size(1)

        if actual_size != expected_size:
            raise ValueError(
                f"Feature size mismatch: expected {expected_size}, got {actual_size}. " f"Input shape was {x.shape}"
            )

        # Classification
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc3(x))

        return x


def verify_shapes():
    """Utility function to verify network shapes"""
    model = PhysicsInformedSparseCNN()
    batch_size = 32
    x = torch.randn(batch_size, 6, 72, 72)
    print("\nVerifying network shapes:")
    print(f"Input shape: {x.shape}")

    # Run forward pass with shape tracking
    output = model(x)
    print(f"Output shape: {output.shape}\n")
    return model


def train_physics_cnn(model, train_loader, val_loader, n_epochs=20):
    """Training loop with corrected tensor dimensions"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    best_val_loss = float("inf")
    patience = 5
    patience_counter = 0

    for epoch in range(n_epochs):
        # Training phase
        model.train()
        train_loss = 0.0

        for batch_idx, (data, target) in enumerate(train_loader):
            data = data.to(device)
            # Reshape target to match model output
            target = target.to(device).float().view(-1, 1)

            optimizer.zero_grad()
            output = model(data)

            # Now both output and target are shape [batch_size, 1]
            loss = criterion(output, target)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation phase
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in val_loader:
                data = data.to(device)
                # Consistent reshaping in validation
                target = target.to(device).float().view(-1, 1)
                output = model(data)

                val_loss += criterion(output, target).item()
                pred = (output > 0.5).float()
                correct += (pred == target).sum().item()
                total += target.size(0)

        # Calculate epoch metrics
        train_loss = train_loss / len(train_loader)
        val_loss = val_loss / len(val_loader)
        accuracy = 100.0 * correct / total

        # Update history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(accuracy)

        print(f"Epoch: {epoch}")
        print(f"Training Loss: {train_loss:.6f}")
        print(f"Validation Loss: {val_loss:.6f}")
        print(f"Validation Accuracy: {accuracy:.2f}%\n")

        # Learning rate scheduling
        scheduler.step(val_loss)

        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered")
                break

    return model, history


def main() -> Tuple[torch.nn.Module, Dict]:
    """
    Main training pipeline for calorimeter particle classification
    Returns:
        trained_model: Trained PhysicsInformedSparseCNN model
        training_history: Dictionary containing training metrics
    """
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # Load data
    logger.info("Loading raw data...")
    pi0_path = Path("data/pi0_60_GeV_10k.root")
    gamma_path = Path("data/gamma_60_GeV_10k.root")

    pi0_cells, _, _, _ = _zip_events(pi0_path, "physics")
    gamma_cells, _, _, _ = _zip_events(gamma_path, "physics")

    # Process calorimeter data
    logger.info("Processing calorimeter data...")
    X_pi0 = process_calorimeter_data(pi0_cells)
    X_gamma = process_calorimeter_data(gamma_cells)

    # Combine datasets
    X = torch.cat([X_pi0, X_gamma])
    y = torch.cat([torch.ones(len(X_pi0)), torch.zeros(len(X_gamma))])

    # Create initial dataset
    dataset = TensorDataset(X, y)

    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),  # For reproducibility
    )

    # Extract tensors for normalization
    X_train = torch.stack([x for x, _ in train_dataset])
    X_val = torch.stack([x for x, _ in val_dataset])
    y_train = torch.stack([y for _, y in train_dataset])
    y_val = torch.stack([y for _, y in val_dataset])

    # Normalize data
    logger.info("Applying layer-wise normalization...")
    X_train_norm = normalize_data(X_train)
    X_val_norm = normalize_data(X_val)

    # Create normalized datasets
    train_data = TensorDataset(X_train_norm, y_train)
    val_data = TensorDataset(X_val_norm, y_val)

    # Create data loaders
    train_loader = DataLoader(
        train_data,
        batch_size=32,
        shuffle=True,
        pin_memory=True,  # Faster data transfer to GPU
    )
    val_loader = DataLoader(val_data, batch_size=32, pin_memory=True)

    # Initialize model
    logger.info("Initializing physics-informed CNN...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PhysicsInformedSparseCNN()
    model = model.to(device)

    # Train model
    logger.info(f"Starting training on {device}...")
    trained_model, history = train_physics_cnn(
        model=model, train_loader=train_loader, val_loader=val_loader, n_epochs=20
    )

    # Save training curves
    save_dir = Path("training_plots")
    save_dir.mkdir(exist_ok=True)

    return trained_model, history


def normalize_data(X: torch.Tensor) -> torch.Tensor:
    """
    Layer-wise normalization based on our physics insights

    Args:
        X: Input tensor of shape (n_events, 6, height, width)
    Returns:
        Normalized tensor
    """
    # Layer-wise normalization, handling extreme sparsity
    X_norm = torch.zeros_like(X)

    for layer in range(X.shape[1]):
        layer_data = X[:, layer]
        nonzero_mask = layer_data != 0

        if nonzero_mask.any():
            # Normalize only non-zero elements
            layer_mean = layer_data[nonzero_mask].mean()
            layer_std = layer_data[nonzero_mask].std()

            if layer_std > 0:
                X_norm[:, layer] = (layer_data - layer_mean) / layer_std
            else:
                X_norm[:, layer] = layer_data - layer_mean

    return X_norm


if __name__ == "__main__":
    # Run training pipeline
    trained_model, history = main()

    # Save model
    torch.save({"model_state_dict": trained_model.state_dict(), "training_history": history}, "trained_model.pth")

    logging.info("Training completed and model saved.")
