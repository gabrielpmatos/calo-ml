import awkward as ak
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from pathlib import Path
import matplotlib.pyplot as plt
from torch.optim import lr_scheduler
import os
import sys
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from preprocess import _zip_events
from normalizer import CalorimeterNormalizer, apply_normalization


# Keep your original preprocessing exactly as is
def process_calorimeter_data(cells, bin_size=72):
    """Vectorized preprocessing using Awkward Array features"""
    # Flatten coordinates to find global ranges
    x_flat, y_flat = ak.flatten(cells.x), ak.flatten(cells.y)
    x_min, x_max = np.min(x_flat), np.max(x_flat)
    y_min, y_max = np.min(y_flat), np.max(y_flat)

    # Create bins with numpy
    x_bins = np.arange(x_min, x_max + bin_size, bin_size)
    y_bins = np.arange(y_min, y_max + bin_size, bin_size)

    # Calculate indices using vectorized operations
    event_indices = ak.local_index(cells)
    cell_counts = ak.num(cells.x)

    # Digitize coordinates while preserving event structure
    x_idx = ak.unflatten(np.digitize(ak.flatten(cells.x), x_bins) - 1, cell_counts)
    y_idx = ak.unflatten(np.digitize(ak.flatten(cells.y), y_bins) - 1, cell_counts)
    layer_idx = cells.l - 1  # 0-based layers

    # Create validity mask
    valid_mask = (
        (x_idx >= 0)
        & (x_idx < len(x_bins) - 1)
        & (y_idx >= 0)
        & (y_idx < len(y_bins) - 1)
        & (layer_idx >= 0)
        & (layer_idx < 6)
    )

    # Filter valid cells and convert to numpy
    valid = (
        event_indices[valid_mask],
        layer_idx[valid_mask],
        x_idx[valid_mask],
        y_idx[valid_mask],
        cells.e[valid_mask],
    )
    event_np = ak.to_numpy(ak.flatten(valid[0]))
    layer_np = ak.to_numpy(ak.flatten(valid[1]))
    x_np = ak.to_numpy(ak.flatten(valid[2]))
    y_np = ak.to_numpy(ak.flatten(valid[3]))
    e_np = ak.to_numpy(ak.flatten(valid[4]))

    # Create empty energy grid
    grid_shape = (len(cells), 6, len(x_bins) - 1, len(y_bins) - 1)
    energy_grid = np.zeros(grid_shape, dtype=np.float32)

    # Vectorized accumulation using numpy
    np.add.at(energy_grid, (event_np, layer_np, x_np, y_np), e_np)

    return torch.FloatTensor(energy_grid)


class ImprovedCalorimeterCNN(nn.Module):
    def __init__(self, input_shape=(6, 72, 72)):
        super().__init__()
        self.conv_layers = nn.Sequential(
            # First conv block
            nn.Conv2d(6, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.05),
            # Second conv block
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.05),
            # Third conv block
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
            # Fourth conv block
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.4),
        )

        # Dynamic FC layer sizing
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            conv_out = self.conv_layers(dummy).view(1, -1).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(conv_out, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class ResBlock(nn.Module):
    """
    Residual block adapted for calorimeter data
    """

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Skip connection handling
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)  # Skip connection
        out = F.relu(out)
        return out


class CalorimeterResNet(nn.Module):
    def __init__(self, input_shape=(6, 72, 72)):
        super().__init__()

        # Initial convolution preserves spatial dimensions
        self.initial = nn.Sequential(
            nn.Conv2d(6, 64, kernel_size=3, stride=1, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU()
        )

        # Residual blocks with gradual feature map reduction
        self.layer1 = self._make_layer(64, 64, stride=1)
        self.layer2 = self._make_layer(64, 128, stride=2)
        self.layer3 = self._make_layer(128, 256, stride=2)

        # Calculate size after convolutions
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            conv_out = self._forward_conv(dummy)
            self.fc_input_size = conv_out.view(1, -1).size(1)

        # Final classification layers
        self.classifier = nn.Sequential(
            nn.Linear(self.fc_input_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def _make_layer(self, in_channels, out_channels, stride):
        """Create a layer of residual blocks"""
        layers = []
        # First block handles stride and channel changes
        layers.append(ResBlock(in_channels, out_channels, stride))
        # Second block maintains dimensions
        layers.append(ResBlock(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def _forward_conv(self, x):
        """Forward pass through convolutional layers"""
        x = self.initial(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x

    def forward(self, x):
        x = self._forward_conv(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def train_model(model, train_data, val_data, batch_size=32, n_epochs=20, device="cuda"):
    """Training loop with improved monitoring and early stopping"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size)

    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=3)  # Fixed import

    # Create directory for plots if it doesn't exist
    os.makedirs("training_plots", exist_ok=True)

    # For tracking metrics
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}

    best_val_loss = float("inf")
    patience = 5
    patience_counter = 0
    best_model = None

    for epoch in range(n_epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for data, targets in train_loader:
            data = data.to(device)
            targets = targets.to(device).float().view(-1, 1)

            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_correct += ((outputs > 0.5).float() == targets).sum().item()
            train_total += targets.size(0)

        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for data, targets in val_loader:
                data = data.to(device)
                targets = targets.to(device).float().view(-1, 1)

                outputs = model(data)
                val_loss += criterion(outputs, targets).item()
                val_correct += ((outputs > 0.5).float() == targets).sum().item()
                val_total += targets.size(0)

        # Calculate epoch metrics
        epoch_train_loss = train_loss / len(train_loader)
        epoch_val_loss = val_loss / len(val_loader)
        epoch_train_acc = 100 * train_correct / train_total
        epoch_val_acc = 100 * val_correct / val_total
        current_lr = optimizer.param_groups[0]["lr"]

        # Update history
        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_acc"].append(epoch_val_acc)
        history["lr"].append(current_lr)

        # Print metrics
        print(f"Epoch {epoch+1}/{n_epochs}")
        print(f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.1f}%")
        print(f"Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.1f}%")
        print(f"Learning Rate: {current_lr:.6f}\n")

        # Save plots
        plot_training_curves(history, save_path=f"training_plots/curves_epoch_{epoch+1}.png")

        # Early stopping check
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model = model.state_dict().copy()
            torch.save(best_model, "best_model.pth")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered")
                break

        # Learning rate scheduling
        scheduler.step(epoch_val_loss)

    # Load best model
    if best_model is not None:
        model.load_state_dict(best_model)

    return model, history


def plot_training_curves(history, save_path="training_curves.png"):
    """Plot and save training curves"""
    plt.figure(figsize=(15, 5))

    # Loss subplot
    plt.subplot(1, 3, 1)
    plt.plot(history["train_loss"], label="Training Loss")
    plt.plot(history["val_loss"], label="Validation Loss")
    plt.title("Loss Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    # Accuracy subplot
    plt.subplot(1, 3, 2)
    plt.plot(history["train_acc"], label="Training Accuracy")
    plt.plot(history["val_acc"], label="Validation Accuracy")
    plt.title("Accuracy Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)

    # Learning rate subplot
    plt.subplot(1, 3, 3)
    plt.plot(history["lr"])
    plt.title("Learning Rate")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.yscale("log")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def main():
    # Load data
    pi0_path = Path("data/pi0_60_GeV_10k.root")
    pi0_cells, _, _, _ = _zip_events(pi0_path, "physics")
    gamma_path = Path("data/gamma_60_GeV_10k.root")
    gamma_cells, _, _, _ = _zip_events(gamma_path, "physics")

    # Process calorimeter data
    print("Processing pi0 data...")
    X_pi0 = process_calorimeter_data(pi0_cells)
    print("Processing gamma data...")
    X_gamma = process_calorimeter_data(gamma_cells)

    # Combine datasets
    X = torch.cat([X_pi0, X_gamma])
    y = torch.cat([torch.ones(len(X_pi0)), torch.zeros(len(X_gamma))])

    # Create initial dataset before splitting
    dataset = TensorDataset(X, y)

    # Split dataset first
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # Extract tensors from datasets for normalization
    X_train = torch.stack([x for x, _ in train_dataset])
    X_val = torch.stack([x for x, _ in val_dataset])
    y_train = torch.stack([y for _, y in train_dataset])
    y_val = torch.stack([y for _, y in val_dataset])

    # Initialize and apply normalization
    normalizer = CalorimeterNormalizer(strategy="layer_wise")

    # Fit normalizer on training data only
    print("Applying normalization...")
    X_train_norm, X_val_norm, _, normalizer = apply_normalization(
        train_data=X_train,
        val_data=X_val,
        strategy="global",  # Try different strategies: 'global', 'log', 'robust'
    )

    # Create new datasets with normalized data
    train_data = TensorDataset(X_train_norm, y_train)
    val_data = TensorDataset(X_val_norm, y_val)

    # Create data loaders
    # train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    # val_loader = DataLoader(val_data, batch_size=32)

    # Initialize and train modelf
    print("Initializing model...")
    model = CalorimeterResNet(input_shape=X.shape[1:])
    trained_model, history = train_model(model, train_data, val_data)

    # Plot training curves
    plot_training_curves(history, save_path="training_plots/final_curves.png")

    return trained_model, normalizer  # Return normalizer for future use


if __name__ == "__main__":
    trained_model, normalizer = main()
    torch.save(trained_model.state_dict(), "trained_model.pth")
# if __name__ == "__main__":
#     main()
