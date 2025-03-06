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
from modelEvaluator import evaluate_model, plot_roc_curve, plot_prediction_distribution, evaluate_training_epoch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from preprocess import _zip_events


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


# Modified training function to include ROC evaluation
def train_epoch(model, train_loader, optimizer, criterion, device):
    """Run one epoch of training

    Args:
        model: PyTorch model
        train_loader: DataLoader for training data
        optimizer: PyTorch optimizer
        criterion: Loss function
        device: Device to run training on

    Returns:
        dict: Training metrics for this epoch
    """
    model.train()
    train_loss = 0
    correct = 0
    total = 0

    for data, targets in train_loader:
        data = data.to(device)
        targets = targets.to(device).float().view(-1, 1)

        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        correct += ((outputs > 0.5).float() == targets).sum().item()
        total += targets.size(0)

    return {"loss": train_loss / len(train_loader), "acc": 100 * correct / total}


def validate_epoch(model, val_loader, criterion, device):
    """Run one epoch of validation

    Args:
        model: PyTorch model
        val_loader: DataLoader for validation data
        criterion: Loss function
        device: Device to run validation on

    Returns:
        dict: Validation metrics for this epoch
    """
    model.eval()
    val_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, targets in val_loader:
            data = data.to(device)
            targets = targets.to(device).float().view(-1, 1)

            outputs = model(data)
            val_loss += criterion(outputs, targets).item()
            correct += ((outputs > 0.5).float() == targets).sum().item()
            total += targets.size(0)

    return {"loss": val_loss / len(val_loader), "acc": 100 * correct / total}


def train_model(model, train_data, val_data, batch_size=32, n_epochs=20, device="cuda"):
    """Training loop with ROC curve evaluation"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size)

    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=3)

    # Create directories
    os.makedirs("training_plots", exist_ok=True)

    # For tracking metrics
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": [], "roc_auc": []}

    best_val_loss = float("inf")
    best_roc_auc = 0.0
    patience = 5
    patience_counter = 0
    best_model = None

    for epoch in range(n_epochs):
        # Training phase
        model.train()
        train_metrics = train_epoch(model, train_loader, optimizer, criterion, device)

        # Validation phase
        model.eval()
        val_metrics = validate_epoch(model, val_loader, criterion, device)

        # ROC evaluation
        roc_auc = evaluate_training_epoch(model, val_loader, device, epoch)

        # Update history
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_acc"].append(train_metrics["acc"])
        history["val_acc"].append(val_metrics["acc"])
        history["lr"].append(optimizer.param_groups[0]["lr"])
        history["roc_auc"].append(roc_auc)

        # Print metrics
        print(f"Epoch {epoch+1}/{n_epochs}")
        print(f"Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['acc']:.1f}%")
        print(f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['acc']:.1f}%")
        print(f"ROC AUC: {roc_auc:.4f}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}\n")

        # Save plots
        plot_training_curves(history, save_path=f"training_plots/curves_epoch_{epoch+1}.png")

        # Early stopping check (now considering both validation loss and ROC AUC)
        if val_metrics["loss"] < best_val_loss or roc_auc > best_roc_auc:
            best_val_loss = min(val_metrics["loss"], best_val_loss)
            best_roc_auc = max(roc_auc, best_roc_auc)
            best_model = model.state_dict().copy()
            torch.save(best_model, "best_model.pth")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered")
                break

        # Learning rate scheduling
        scheduler.step(val_metrics["loss"])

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
    """Main function with enhanced evaluation"""
    # Load and process data (your existing data loading code)
    pi0_path = Path("data/pi0_60_GeV_10k.root")
    gamma_path = Path("data/gamma_60_GeV_10k.root")

    print("Loading data...")
    pi0_cells, _, _, _ = _zip_events(pi0_path, "physics")
    gamma_cells, _, _, _ = _zip_events(gamma_path, "physics")

    print("Processing calorimeter data...")
    X_pi0 = process_calorimeter_data(pi0_cells)
    X_gamma = process_calorimeter_data(gamma_cells)

    X = torch.cat([X_pi0, X_gamma])
    y = torch.cat([torch.ones(len(X_pi0)), torch.zeros(len(X_gamma))])

    # Create datasets and normalize (your existing normalization code)
    dataset = TensorDataset(X, y)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_data, val_data = random_split(dataset, [train_size, val_size])

    print("Training model with ROC evaluation...")
    model = CalorimeterResNet(input_shape=X.shape[1:])
    trained_model, history = train_model(model, train_data, val_data)

    # Final evaluation
    val_loader = DataLoader(val_data, batch_size=32)
    final_results = evaluate_model(
        trained_model, val_loader, device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    # Plot final ROC curve and prediction distributions
    plot_roc_curve(final_results, save_path="training_plots/final_roc_curve.png")
    plot_prediction_distribution(final_results, save_path="training_plots/final_predictions.png")

    print(f"\nFinal ROC AUC: {final_results['roc_auc']:.4f}")

    return trained_model, history, final_results


if __name__ == "__main__":
    trained_model, history, final_results = main()
    torch.save(trained_model.state_dict(), "trained_model.pth")
    torch.save(history, "training_history.pth")
