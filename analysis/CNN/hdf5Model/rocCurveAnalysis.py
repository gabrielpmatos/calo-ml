import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, auc
import os
import matplotlib.cm as cm
from ChunkedPreprocessedDataset import ChunkedPreprocessedDataset
from hdf5ModelMessy import CalorimeterCNN

# Define paths
TEST_PATH = "/data/azamer/ALP_HDF5/preprocessed/test_data_metadata.json"
MODEL_PATH = "./output/final_model.pth"

# Define mass ranges for analysis
mass_ranges = [
    (0.05, 0.25),
    (0.25, 0.5),
    (0.5, 0.75),
    (0.75, 1.0),
    (1.0, 1.25),
    (1.25, 1.5),
    (1.5, 1.75),
    (1.75, 2.0),
    (2.0, 2.25),
    (2.25, 2.5),
]


def load_model(model_path, device):
    """Load the trained model"""
    # Initialize model architecture
    model = CalorimeterCNN(input_shape=(6, 32, 32))  # Assuming 32x32 grid size
    model.to(device)

    # Load the saved weights
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print(f"Model loaded from {model_path}")
    return model


def get_raw_h5_path(metadata_path):
    """Get the original HDF5 file path"""
    # base_dir = os.path.dirname(metadata_path)
    raw_h5_path = "/data/azamer/ALP_HDF5/single_photon_alp_gnn_TEST.h5"
    return raw_h5_path


def get_predictions_with_mass(model, test_loader, raw_h5_path, device):
    """
    Get model predictions along with mass information
    Returns: predictions, true_labels, masses
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_indices = []  # To track original indices

    # Get predictions from model
    with torch.no_grad():
        for i, (data, labels) in enumerate(test_loader):
            # Get batch indices
            batch_size = data.shape[0]
            batch_indices = list(range(i * batch_size, min((i + 1) * batch_size, len(test_loader.dataset))))

            data = data.to(device)
            outputs = model(data)

            all_preds.append(outputs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_indices.extend(batch_indices)

            if i % 50 == 0:
                print(f"Processed {i}/{len(test_loader)} batches")

    # Flatten predictions and labels
    all_preds = np.vstack(all_preds).flatten()
    all_labels = np.vstack(all_labels).flatten()

    # Get mass information from original HDF5 file
    with h5py.File(raw_h5_path, "r") as h5_file:
        # We need to map our preprocessed indices back to original
        # This is a simplification - your preprocessing might have different mapping
        masses = h5_file["jets"]["particle_mass"][:][all_indices]

    return all_preds, all_labels, masses


def plot_roc_by_mass_range(predictions, labels, masses, mass_ranges, save_path="output/mass_range_roc_curves.png"):
    """
    Plot ROC curves for different mass ranges
    """
    plt.figure(figsize=(12, 9))

    # Create color map
    colors = cm.Blues(np.linspace(0.3, 1.0, len(mass_ranges)))

    # Calculate ROC curve for each mass range
    for i, (mass_min, mass_max) in enumerate(mass_ranges):
        # Filter data by mass range
        mask = (masses >= mass_min) & (masses < mass_max)

        if sum(mask) < 10:  # Skip if not enough samples
            print(f"Not enough samples in range {mass_min}-{mass_max} GeV")
            continue

        # Get predictions and labels for this mass range
        range_preds = predictions[mask]
        range_labels = labels[mask]

        # Calculate ROC curve and AUC
        fpr, tpr, _ = roc_curve(range_labels, range_preds)
        roc_auc = auc(fpr, tpr)

        # Plot ROC curve with color gradient based on mass
        plt.plot(fpr, tpr, color=colors[i], lw=2, label=f"m_a = {mass_min:.2f}-{mass_max:.2f} GeV, AUC = {roc_auc:.2f}")

    # Add diagonal reference line
    plt.plot([0, 1], [0, 1], "r--", lw=2)

    # Set plot properties
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=14)
    plt.ylabel("True Positive Rate", fontsize=14)
    plt.title("Receiver Operating Characteristic (ROC) Curve", fontsize=16)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True)

    # Save the figure
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"ROC curves saved to {save_path}")

    return save_path


def plot_score_distributions(predictions, labels, masses, save_path="output/score_distributions.png"):
    """
    Plot CNN score distributions for signal (ALPs) vs background (gammas)
    """
    plt.figure(figsize=(12, 7))

    # ALPs (signal) - assuming label 1 is signal
    signal_mask = labels == 1
    signal_scores = predictions[signal_mask]

    # Gammas (background) - assuming label 0 is background
    background_mask = labels == 0
    background_scores = predictions[background_mask]

    # Plot histograms
    plt.hist(signal_scores, bins=50, alpha=0.5, density=True, label="ALPs (Signal)", color="blue")

    plt.hist(background_scores, bins=50, alpha=0.5, density=True, label="γ (Background)", color="orange")

    plt.xlabel("CNN Score", fontsize=14)
    plt.ylabel("Normalized Frequency", fontsize=14)
    plt.title("Distribution of CNN Scores for ALPs vs γ", fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)

    # Save figure
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Score distributions saved to {save_path}")

    return save_path


def main():
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs("output", exist_ok=True)

    # Load model
    model = load_model(MODEL_PATH, device)

    # Load test dataset
    print("Loading test dataset...")
    test_dataset = ChunkedPreprocessedDataset(TEST_PATH, max_chunks_in_memory=5)
    test_loader = DataLoader(test_dataset, batch_size=32, num_workers=1, pin_memory=(device == "cuda"))

    # Get original HDF5 file path
    raw_h5_path = get_raw_h5_path(TEST_PATH)

    # Get predictions with mass information
    print("Getting predictions...")
    predictions, labels, masses = get_predictions_with_mass(model, test_loader, raw_h5_path, device)

    # Plot ROC curves by mass range
    print("Plotting ROC curves by mass range...")
    roc_path = plot_roc_by_mass_range(predictions, labels, masses, mass_ranges)

    # Plot score distributions
    print("Plotting score distributions...")
    dist_path = plot_score_distributions(predictions, labels, masses)

    print("Analysis complete!")
    print(f"ROC curves saved to: {roc_path}")
    print(f"Score distributions saved to: {dist_path}")


if __name__ == "__main__":
    main()
