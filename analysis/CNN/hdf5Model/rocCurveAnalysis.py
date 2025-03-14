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
    # This is a simplification - you may need to adjust this based on your file structure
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

            # Convert to numpy and handle different shapes safely
            batch_preds = outputs.cpu().numpy().flatten()
            batch_labels = labels.cpu().numpy().flatten()

            all_preds.extend(batch_preds)
            all_labels.extend(batch_labels)
            all_indices.extend(batch_indices)

            if i % 50 == 0:
                print(f"Processed {i}/{len(test_loader)} batches")

    # Convert lists to numpy arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    print(f"Collected predictions for {len(all_preds)} samples")

    # Get mass information from original HDF5 file
    with h5py.File(raw_h5_path, "r") as h5_file:
        # Make sure we're accessing the correct indices in the original HDF5 file
        mass_data = h5_file["jets"]["particle_mass"][:]

        # Check if indices are within range
        max_idx = len(mass_data) - 1
        valid_indices = [idx for idx in all_indices if idx <= max_idx]

        if len(valid_indices) < len(all_indices):
            print(f"Warning: {len(all_indices) - len(valid_indices)} indices out of range")
            all_preds = all_preds[: len(valid_indices)]
            all_labels = all_labels[: len(valid_indices)]

        masses = mass_data[valid_indices]

        print(f"Retrieved {len(masses)} mass values")

    return all_preds, all_labels, masses


def plot_roc_by_mass_range(predictions, labels, masses, mass_ranges, save_path="output/mass_range_roc_curves.png"):
    """
    Plot ROC curves for different mass ranges
    """
    plt.figure(figsize=(12, 9))

    # Create color map
    blues = cm.Blues(np.linspace(0.3, 1.0, len(mass_ranges)))

    # Keep track of valid ranges and their AUC values for summary
    valid_ranges = []
    auc_values = []

    # Calculate ROC curve for each mass range
    for i, (mass_min, mass_max) in enumerate(mass_ranges):
        # Filter data by mass range
        mask = (masses >= mass_min) & (masses < mass_max)
        count = np.sum(mask)

        if count < 10:  # Skip if not enough samples
            print(f"Not enough samples in range {mass_min}-{mass_max} GeV (only {count})")
            continue

        # Get predictions and labels for this mass range
        range_preds = predictions[mask]
        range_labels = labels[mask]

        # Count unique labels to ensure we have both classes
        unique_labels = np.unique(range_labels)
        if len(unique_labels) < 2:
            print(f"Warning: Mass range {mass_min}-{mass_max} GeV only has label {unique_labels[0]}")
            continue

        try:
            # Calculate ROC curve and AUC
            fpr, tpr, _ = roc_curve(range_labels, range_preds)
            roc_auc = auc(fpr, tpr)

            # Store for summary
            valid_ranges.append((mass_min, mass_max))
            auc_values.append(roc_auc)

            # Plot ROC curve with color gradient based on mass
            plt.plot(
                fpr, tpr, color=blues[i], lw=2, label=f"m_a = {mass_min:.2f}-{mass_max:.2f} GeV, AUC = {roc_auc:.2f}"
            )
            print(f"Mass range {mass_min:.2f}-{mass_max:.2f} GeV: AUC = {roc_auc:.2f} with {count} samples")

        except ValueError as e:
            print(f"Error calculating ROC for mass range {mass_min}-{mass_max} GeV: {e}")
            continue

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

    # Print summary
    print("\nROC AUC Summary:")
    for i, ((mass_min, mass_max), roc_auc) in enumerate(zip(valid_ranges, auc_values)):
        print(f"Mass range {mass_min:.2f}-{mass_max:.2f} GeV: AUC = {roc_auc:.2f}")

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
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        num_workers=1,
        pin_memory=(device == "cuda"),
        drop_last=False,  # Make sure to keep the last batch even if smaller
    )

    # Get original HDF5 file path
    raw_h5_path = get_raw_h5_path(TEST_PATH)
    print(f"Using raw HDF5 file: {raw_h5_path}")

    # Verify file exists
    if not os.path.exists(raw_h5_path):
        print(f"WARNING: Raw HDF5 file not found at {raw_h5_path}")
        print("Please check the path and ensure the file exists")
    else:
        print(f"Found raw HDF5 file: {raw_h5_path}")

    # Get predictions with mass information
    print("Getting predictions...")
    predictions, labels, masses = get_predictions_with_mass(model, test_loader, raw_h5_path, device)

    print("Data summary:")
    print(f"  - Predictions shape: {predictions.shape}")
    print(f"  - Labels shape: {labels.shape}")
    print(f"  - Masses shape: {masses.shape}")
    print(f"  - Mass range: {masses.min():.4f} to {masses.max():.4f} GeV")

    # Check if we have data for all mass ranges
    for mass_min, mass_max in mass_ranges:
        mask = (masses >= mass_min) & (masses < mass_max)
        count = np.sum(mask)
        print(f"  - Mass range {mass_min:.2f}-{mass_max:.2f} GeV: {count} samples")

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
