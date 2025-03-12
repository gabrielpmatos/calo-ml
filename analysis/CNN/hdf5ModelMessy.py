import h5py
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from pathlib import Path
import os
from sklearn.metrics import roc_curve, auc, confusion_matrix
import seaborn as sns
from torch.optim import lr_scheduler
import time
import gc  # For garbage collection
import pickle
import os.path
# Define paths
MAIN_PATH = "/data/azamer/ALP_HDF5/"
TRAIN_PATH = MAIN_PATH + "single_photon_alp_gnn_TRAIN.h5"
TEST_PATH = MAIN_PATH + "single_photon_alp_gnn_TEST.h5"
VAL_PATH = MAIN_PATH + "single_photon_alp_gnn_VAL.h5"

# Create output directory for plots and models
os.makedirs("output", exist_ok=True)

class CalorimeterDataset(Dataset):
    """
    Memory-efficient dataset that loads and processes data on demand
    """
    def __init__(self, file_path, normalization='cluster', grid_size=64, 
                 batch_size=1000, cache_size=100):
        """
        Initialize the dataset
        
        Args:
            file_path: Path to HDF5 file
            normalization: Energy normalization method ('raw', 'cluster', 'max_cell')
            grid_size: Size of spatial grid
            batch_size: Number of events to process in one batch (for coordinate range calculation)
            cache_size: Size of the cache for processed events
        """
        self.file_path = file_path
        cache_file = f"{os.path.basename(file_path)}_coords_cache.pkl"
        self.normalization = normalization
        self.grid_size = grid_size
        self.batch_size = batch_size
        self.cache_size = cache_size
        if os.path.exists(cache_file):
            print(f"Loading coordinate ranges from cache: {cache_file}")
            with open(cache_file, 'rb') as f:
                cache_data = pickle.load(f)
                self.x_min = cache_data['x_min']
                self.x_max = cache_data['x_max']
                self.y_min = cache_data['y_min']
                self.y_max = cache_data['y_max']
            coordinate_ranges_loaded = True
        else:
            coordinate_ranges_loaded = False
        
        # Open the file to get dataset size and calculate coordinate ranges
        with h5py.File(file_path, 'r') as f:
            self.n_events = len(f['jets'])
            
            # Calculate global coordinate ranges using batched processing
            # Calculate global coordinate ranges only if not loaded from cache
            if not coordinate_ranges_loaded:
                self.calculate_coordinate_ranges(f)
                
                # Save to cache after calculating
                cache_data = {
                    'x_min': self.x_min,
                    'x_max': self.x_max,
                    'y_min': self.y_min,
                    'y_max': self.y_max
                }
                with open(cache_file, 'wb') as f:
                    pickle.dump(cache_data, f)
                print(f"Saved coordinate ranges to cache: {cache_file}")
            
            # Get truth labels - this is small enough to keep in memory
            self.labels = f['jets']['truth_label'][:]
        
        # Initialize cache for processed events
        self.cache = {}
        print(f"Dataset initialized with {self.n_events} events")
    
    def calculate_coordinate_ranges(self, h5file):
        """
        Calculate global x, y coordinate ranges from the dataset
        """
        print(f"Calculating coordinate ranges for {self.file_path}...")
        
        consts = h5file['consts']
        n_batches = (self.n_events + self.batch_size - 1) // self.batch_size
        
        x_min, x_max = float('inf'), float('-inf')
        y_min, y_max = float('inf'), float('-inf')
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * self.batch_size
            end_idx = min((batch_idx + 1) * self.batch_size, self.n_events)
            
            # Get batch of events
            batch_consts = consts[start_idx:end_idx]
            
            # Get energy values based on normalization
            if self.normalization == 'cluster':
                e_values = batch_consts['cell_e_div_cluster_e']
            elif self.normalization == 'max_cell':
                e_values = batch_consts['cell_e_div_max_e_cell_e']
            else:  # default to raw
                e_values = batch_consts['cell_e']
            
            # Reshape for easier processing
            e_values = e_values.reshape(-1)  # Flatten to 1D
            x_values = batch_consts['cell_x'].reshape(-1)
            y_values = batch_consts['cell_y'].reshape(-1)
            
            # Identify cells with non-zero energy
            valid_mask = e_values > 0
            
            # Update coordinate ranges
            x_valid = x_values[valid_mask]
            y_valid = y_values[valid_mask]
            
            if len(x_valid) > 0:
                x_min = min(x_min, np.min(x_valid))
                x_max = max(x_max, np.max(x_valid))
            
            if len(y_valid) > 0:
                y_min = min(y_min, np.min(y_valid))
                y_max = max(y_max, np.max(y_valid))
            
            # Progress update
            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {batch_idx+1}/{n_batches} batches")
        
        self.x_min, self.x_max = x_min, x_max
        self.y_min, self.y_max = y_min, y_max
        
        print(f"Coordinate ranges: x=[{x_min:.2f}, {x_max:.2f}], y=[{y_min:.2f}, {y_max:.2f}]")
    
    def process_event(self, event_idx):
        """
        Process a single event into a grid
        """
        # Check cache first
        if event_idx in self.cache:
            return self.cache[event_idx]
        
        # Load event data from HDF5 file
        with h5py.File(self.file_path, 'r') as f:
            consts = f['consts'][event_idx]
            
            # Get cell coordinates and layer information
            x = consts['cell_x']
            y = consts['cell_y']
            l = consts['cell_l']
            
            # Get energy values based on normalization
            if self.normalization == 'cluster':
                e = consts['cell_e_div_cluster_e']
            elif self.normalization == 'max_cell':
                e = consts['cell_e_div_max_e_cell_e']
            else:  # default to raw
                e = consts['cell_e']
        
        # Create energy grid for this event
        grid = self.create_grid(x, y, e, l)
        
        # Add to cache if not full
        if len(self.cache) < self.cache_size:
            self.cache[event_idx] = grid
        elif event_idx in self.cache:
            # If already in cache but we've modified it, update it
            self.cache[event_idx] = grid
        
        return grid
    
    def create_grid(self, x, y, e, l):
        """
        Create energy grid for a single event
        """
        # Filter cells with non-zero energy
        valid = e > 0
        x_valid = x[valid]
        y_valid = y[valid]
        e_valid = e[valid]
        l_valid = l[valid].astype(int)
        
        if len(e_valid) == 0:
            # No valid cells, return zeros
            return torch.zeros((6, self.grid_size, self.grid_size), dtype=torch.float32)
        
        # Create bins
        x_bins = np.linspace(self.x_min, self.x_max, self.grid_size + 1)
        y_bins = np.linspace(self.y_min, self.y_max, self.grid_size + 1)
        
        # Digitize coordinates
        x_idx = np.clip(np.digitize(x_valid, x_bins) - 1, 0, self.grid_size - 1)
        y_idx = np.clip(np.digitize(y_valid, y_bins) - 1, 0, self.grid_size - 1)
        l_idx = np.clip(l_valid - 1, 0, 5)  # 0-5 for 6 layers
        
        # Create energy grid
        grid = np.zeros((6, self.grid_size, self.grid_size), dtype=np.float32)
        
        # Add energies to the grid
        for i in range(len(e_valid)):
            grid[l_idx[i], x_idx[i], y_idx[i]] += e_valid[i]
        
        return torch.FloatTensor(grid)
    
    def __len__(self):
        """Return the number of events in the dataset"""
        return self.n_events
    
    def __getitem__(self, idx):
        """Get an item by index"""
        # Process this event
        grid = self.process_event(idx)
        
        # Return the grid and label
        return grid, torch.tensor(self.labels[idx], dtype=torch.float32)


class CalorimeterCNN(nn.Module):
    """
    CNN architecture for calorimeter data
    """
    def __init__(self, input_shape=(6, 64, 64)):
        super().__init__()
        
        # First convolutional layer
        self.conv1 = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1)
        )
        
        # Second convolutional layer
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1)
        )
        
        # Third convolutional layer
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2)
        )
        
        # Fourth convolutional layer
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.3)
        )
        
        # Calculate flattened size
        with torch.no_grad():
            x = torch.zeros(1, *input_shape)
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.conv4(x)
            self.flat_features = int(np.prod(x.shape[1:]))
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(self.flat_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # Pass through convolutional layers
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        
        # Flatten features
        x = x.view(x.size(0), -1)
        
        # Pass through fully connected layers
        x = self.fc(x)
        
        return x


def train_model(model, train_loader, val_loader, n_epochs=20, device="cuda"):
    """
    Train the CNN model with early stopping and learning rate reduction
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=3)
    
    # For tracking metrics
    history = {
        "train_loss": [], 
        "val_loss": [], 
        "train_acc": [], 
        "val_acc": [], 
        "lr": []
    }
    
    best_val_loss = float("inf")
    patience = 5
    patience_counter = 0
    best_model = None
    
    for epoch in range(n_epochs):
        start_time = time.time()
        
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (data, targets) in enumerate(train_loader):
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
            
            # Print progress
            if (batch_idx + 1) % 100 == 0:
                print(f"  Batch {batch_idx+1}/{len(train_loader)}, Loss: {loss.item():.4f}")
            
            # Free up memory
            del data, targets, outputs
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        all_outputs = []
        all_targets = []
        
        with torch.no_grad():
            for data, targets in val_loader:
                data = data.to(device)
                targets = targets.to(device).float().view(-1, 1)
                
                outputs = model(data)
                val_loss += criterion(outputs, targets).item()
                val_correct += ((outputs > 0.5).float() == targets).sum().item()
                val_total += targets.size(0)
                
                # Store predictions and targets for ROC curve
                all_outputs.append(outputs.cpu().numpy())
                all_targets.append(targets.cpu().numpy())
                
                # Free up memory
                del data, targets, outputs
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        # Calculate epoch metrics
        epoch_train_loss = train_loss / len(train_loader)
        epoch_val_loss = val_loss / len(val_loader)
        epoch_train_acc = 100 * train_correct / train_total
        epoch_val_acc = 100 * val_correct / val_total
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - start_time
        
        # Update history
        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_acc"].append(epoch_val_acc)
        history["lr"].append(current_lr)
        
        # Print metrics
        print(f"Epoch {epoch+1}/{n_epochs} - Time: {epoch_time:.1f}s")
        print(f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.1f}%")
        print(f"Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.1f}%")
        print(f"Learning Rate: {current_lr:.6f}\n")
        
        # Plot training curves every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == n_epochs - 1:
            plot_training_curves(history, save_path=f"output/curves_epoch_{epoch+1}.png")
        
        # Early stopping check
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model = model.state_dict().copy()
            torch.save(best_model, "output/best_model.pth")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered")
                break
        
        # Learning rate scheduling
        scheduler.step(epoch_val_loss)
        
        # Explicit garbage collection
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # Load best model
    if best_model is not None:
        model.load_state_dict(best_model)
    
    # Calculate ROC curve using validation data
    all_outputs = np.vstack(all_outputs)
    all_targets = np.vstack(all_targets)
    plot_roc_curve(all_outputs, all_targets, save_path="output/validation_roc_curve.png")
    
    return model, history


def plot_training_curves(history, save_path="output/training_curves.png"):
    """
    Plot and save training curves
    """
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


def plot_roc_curve(all_preds, all_labels, save_path="output/roc_curve.png"):
    """
    Generate and plot ROC curve
    """
    # Flatten arrays
    all_preds = all_preds.flatten()
    all_labels = all_labels.flatten()
    
    # Calculate ROC curve and ROC area
    fpr, tpr, _ = roc_curve(all_labels, all_preds)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    
    return roc_auc


def evaluate_model(model, test_loader, device="cuda"):
    """
    Evaluate model on test set and generate performance metrics
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model.eval()
    
    test_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    criterion = nn.BCELoss()
    
    with torch.no_grad():
        for data, targets in test_loader:
            data = data.to(device)
            targets = targets.to(device).float().view(-1, 1)
            
            outputs = model(data)
            test_loss += criterion(outputs, targets).item()
            
            preds = (outputs > 0.5).float()
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            
            all_preds.append(outputs.cpu().numpy())
            all_labels.append(targets.cpu().numpy())
            
            # Free up memory
            del data, targets, outputs
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    test_loss /= len(test_loader)
    accuracy = 100 * correct / total
    
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    
    # Calculate ROC curve and AUC
    fpr, tpr, _ = roc_curve(all_labels.flatten(), all_preds.flatten())
    roc_auc = auc(fpr, tpr)
    
    # Calculate confusion matrix
    cm = confusion_matrix(all_labels.flatten(), (all_preds > 0.5).flatten())
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig("output/confusion_matrix.png")
    plt.close()
    
    # Plot ROC curve
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (Test Set)')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig("output/test_roc_curve.png")
    plt.close()
    
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"ROC AUC: {roc_auc:.4f}")
    
    return {
        "test_loss": test_loss,
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr
    }


def main():
    """Main function to run the pipeline"""
    # Create output directory
    os.makedirs("output", exist_ok=True)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create datasets with memory-efficient loading
    print("Creating datasets...")
    train_dataset = CalorimeterDataset(TRAIN_PATH, normalization='cluster')
    val_dataset = CalorimeterDataset(VAL_PATH, normalization='cluster')
    test_dataset = CalorimeterDataset(TEST_PATH, normalization='cluster')
    
    # Create data loaders - use a smaller batch size for large datasets
    batch_size = 8  # Adjust based on GPU memory
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=2)
    
    # Initialize model with proper input shape
    model = CalorimeterCNN(input_shape=(6, 64, 64))
    print(model)
    
    # Train model
    print("Starting training...")
    trained_model, history = train_model(
        model,
        train_loader,
        val_loader,
        n_epochs=20,  # Adjust as needed
        device=device
    )
    
    # Plot final training curves
    plot_training_curves(history, save_path="output/final_training_curves.png")
    
    # Evaluate on test set
    print("Evaluating on test set...")
    test_results = evaluate_model(trained_model, test_loader, device=device)
    
    # Print final results
    print("\nFinal Test Results:")
    print(f"Accuracy: {test_results['accuracy']:.2f}%")
    print(f"ROC AUC: {test_results['roc_auc']:.4f}")
    
    # Save model
    torch.save(trained_model.state_dict(), "output/final_model.pth")
    print("Model saved to output/final_model.pth")


if __name__ == "__main__":
    main()