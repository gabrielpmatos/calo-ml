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


# Mass ranges will be determined dynamically based on the data
def determine_mass_ranges(masses, n_bins=10):
    """
    Dynamically determine appropriate mass ranges based on the data
    """
    min_mass = masses.min()
    max_mass = masses.max()

    print(f"Data mass range: {min_mass:.4f} to {max_mass:.4f} GeV")

    # Create bins that cover the data range
    mass_ranges = []
    bin_width = (max_mass - min_mass) / n_bins

    for i in range(n_bins):
        bin_min = min_mass + i * bin_width
        bin_max = min_mass + (i + 1) * bin_width
        mass_ranges.append((bin_min, bin_max))

    return mass_ranges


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
    has_valid_curves = False

    # Plot overall ROC curve first
    try:
        fpr_all, tpr_all, _ = roc_curve(labels, predictions)
        roc_auc_all = auc(fpr_all, tpr_all)
        plt.plot(fpr_all, tpr_all, color="black", lw=3, label=f"All masses, AUC = {roc_auc_all:.2f}")
        has_valid_curves = True
        print(f"Overall AUC = {roc_auc_all:.2f} with {len(labels)} samples")
    except ValueError as e:
        print(f"Error calculating overall ROC: {e}")

    # Calculate ROC curve for each mass range
    for i, (mass_min, mass_max) in enumerate(mass_ranges):
        # Filter data by mass range
        mask = (masses >= mass_min) & (masses < mass_max)
        count = np.sum(mask)

        if count < 10:  # Skip if not enough samples
            print(f"Not enough samples in range {mass_min:.4f}-{mass_max:.4f} GeV (only {count})")
            continue

        # Get predictions and labels for this mass range
        range_preds = predictions[mask]
        range_labels = labels[mask]

        # Count unique labels to ensure we have both classes
        unique_labels = np.unique(range_labels)
        if len(unique_labels) < 2:
            print(f"Warning: Mass range {mass_min:.4f}-{mass_max:.4f} GeV only has label {unique_labels[0]}")
            continue

        try:
            # Calculate ROC curve and AUC
            fpr, tpr, _ = roc_curve(range_labels, range_preds)
            roc_auc = auc(fpr, tpr)

            # Store for summary
            valid_ranges.append((mass_min, mass_max))
            auc_values.append(roc_auc)
            has_valid_curves = True

            # Plot ROC curve with color gradient based on mass
            plt.plot(
                fpr, tpr, color=blues[i], lw=2, label=f"m_a = {mass_min:.4f}-{mass_max:.4f} GeV, AUC = {roc_auc:.2f}"
            )
            print(f"Mass range {mass_min:.4f}-{mass_max:.4f} GeV: AUC = {roc_auc:.2f} with {count} samples")

        except ValueError as e:
            print(f"Error calculating ROC for mass range {mass_min:.4f}-{mass_max:.4f} GeV: {e}")
            continue

    # If no valid curves, use an alternative approach
    if not has_valid_curves:
        print("No valid ROC curves could be generated. Trying an alternative approach...")
        return plot_alternative_analysis(predictions, labels, masses, save_path)

    # Add diagonal reference line
    plt.plot([0, 1], [0, 1], "r--", lw=2)

    # Set plot properties
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=14)
    plt.ylabel("True Positive Rate", fontsize=14)
    plt.title("Receiver Operating Characteristic (ROC) Curve by Mass Range", fontsize=16)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True)

    # Save the figure
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"ROC curves saved to {save_path}")

    # Print summary
    if valid_ranges:
        print("\nROC AUC Summary:")
        for i, ((mass_min, mass_max), roc_auc) in enumerate(zip(valid_ranges, auc_values)):
            print(f"Mass range {mass_min:.4f}-{mass_max:.4f} GeV: AUC = {roc_auc:.2f}")

    return save_path


def plot_alternative_analysis(predictions, labels, masses, save_path="output/alternative_analysis.png"):
    """
    Alternative visualization when ROC curves cannot be generated
    """
    plt.figure(figsize=(15, 10))

    # Use a scatter plot with mass vs prediction score
    plt.subplot(2, 2, 1)
    for label_value in np.unique(labels):
        mask = labels == label_value
        plt.scatter(masses[mask], predictions[mask], alpha=0.5, label=f"Class {int(label_value)}")
    plt.xlabel("Particle Mass (GeV)")
    plt.ylabel("CNN Score")
    plt.title("CNN Score vs Particle Mass")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Distribution of masses
    plt.subplot(2, 2, 2)
    for label_value in np.unique(labels):
        mask = labels == label_value
        plt.hist(masses[mask], bins=20, alpha=0.5, label=f"Class {int(label_value)}")
    plt.xlabel("Particle Mass (GeV)")
    plt.ylabel("Count")
    plt.title("Mass Distribution by Class")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Distribution of scores
    plt.subplot(2, 2, 3)
    for label_value in np.unique(labels):
        mask = labels == label_value
        plt.hist(predictions[mask], bins=20, alpha=0.5, label=f"Class {int(label_value)}")
    plt.xlabel("CNN Score")
    plt.ylabel("Count")
    plt.title("Score Distribution by Class")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 2D histogram
    plt.subplot(2, 2, 4)
    plt.hist2d(masses, predictions, bins=20, cmap="Blues")
    plt.colorbar(label="Count")
    plt.xlabel("Particle Mass (GeV)")
    plt.ylabel("CNN Score")
    plt.title("2D Histogram of Mass vs Score")
    plt.grid(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Alternative analysis saved to {save_path}")

    return save_path


def plot_score_distributions(predictions, labels, masses, save_path="output/score_distributions.png"):
    """
    Plot CNN score distributions for signal (ALPs) vs background (gammas)
    """
    plt.figure(figsize=(12, 7))

    # Check what classes we have
    unique_labels = np.unique(labels)
    classes = []

    # Define label names
    label_names = {0: "γ (Background)", 1: "ALPs (Signal)"}

    # Define colors for consistency
    label_colors = {0: "orange", 1: "blue"}

    # Plot histograms for each class
    for label in unique_labels:
        label_int = int(label)
        mask = labels == label
        scores = predictions[mask]

        # Get appropriate label name and color
        label_name = label_names.get(label_int, f"Class {label_int}")
        color = label_colors.get(label_int, None)

        plt.hist(scores, bins=50, alpha=0.5, density=True, label=f"{label_name} (N={sum(mask)})", color=color)

        classes.append(label_int)

    plt.xlabel("CNN Score", fontsize=14)
    plt.ylabel("Normalized Frequency", fontsize=14)

    # Adjust title based on what classes we have
    if set(classes) == {0, 1}:
        title = "Distribution of CNN Scores for ALPs vs γ"
    else:
        title = "Distribution of CNN Scores by Class"

    plt.title(title, fontsize=16)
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

    # Examine class distribution
    print(f"  - Class distribution: {np.bincount(labels.astype(int))}")

    # Determine mass ranges dynamically based on the data
    mass_ranges = determine_mass_ranges(masses, n_bins=10)
    print("\nDynamically determined mass ranges:")
    for i, (mass_min, mass_max) in enumerate(mass_ranges):
        mask = (masses >= mass_min) & (masses < mass_max)
        count = np.sum(mask)
        # Count labels in this range
        if count > 0:
            labels_in_range = labels[mask]
            label_counts = np.bincount(labels_in_range.astype(int))
            label_info = f", Labels: {label_counts}"
        else:
            label_info = ""
        print(f"  - Range {i+1}: {mass_min:.4f}-{mass_max:.4f} GeV: {count} samples{label_info}")

    # Check if we need to adjust our analysis approach
    unique_masses = np.unique(masses)
    if len(unique_masses) <= 2:
        print("\nWARNING: Very limited mass values detected. Adjusting analysis approach...")
        # Alternative approach: bin by prediction score instead of mass
        print("Using score-based binning instead of mass-based binning")
        return analyze_by_prediction_score(predictions, labels, masses)

    # Plot ROC curves by mass range
    print("\nPlotting ROC curves by mass range...")
    roc_path = plot_roc_by_mass_range(predictions, labels, masses, mass_ranges)

    # Plot score distributions
    print("Plotting score distributions...")
    dist_path = plot_score_distributions(predictions, labels, masses)

    print("Analysis complete!")
    print(f"ROC curves saved to: {roc_path}")
    print(f"Score distributions saved to: {dist_path}")


def analyze_by_prediction_score(predictions, labels, masses):
    """
    Alternative analysis when mass information isn't useful - bin by prediction score instead
    """
    print("\nAnalyzing by prediction score instead of mass...")

    # Plot distributions
    plt.figure(figsize=(12, 8))

    # Check what classes we have
    unique_labels = np.unique(labels)
    colors = ["blue", "orange", "green", "red"]

    # Plot histograms for each class
    for i, label in enumerate(unique_labels):
        mask = labels == label
        class_preds = predictions[mask]

        plt.hist(
            class_preds, bins=20, alpha=0.5, label=f"Class {int(label)} (N={sum(mask)})", color=colors[i % len(colors)]
        )

    plt.xlabel("CNN Score", fontsize=14)
    plt.ylabel("Count", fontsize=14)
    plt.title("Distribution of CNN Scores by Class", fontsize=16)
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Save the plot
    score_dist_path = "output/score_distribution_by_class.png"
    plt.savefig(score_dist_path, dpi=300)

    # Calculate ROC curve
    try:
        fpr, tpr, _ = roc_curve(labels, predictions)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
        plt.plot([0, 1], [0, 1], "r--", lw=2)
        plt.xlim([0.0, 1.05])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate", fontsize=14)
        plt.ylabel("True Positive Rate", fontsize=14)
        plt.title("Receiver Operating Characteristic", fontsize=16)
        plt.legend(loc="lower right", fontsize=12)
        plt.grid(True)

        # Save ROC curve
        roc_path = "output/overall_roc_curve.png"
        plt.savefig(roc_path, dpi=300)

        print(f"Overall ROC AUC: {roc_auc:.3f}")
        print(f"Score distribution saved to: {score_dist_path}")
        print(f"ROC curve saved to: {roc_path}")

        return roc_path, score_dist_path

    except Exception as e:
        print(f"Error calculating ROC curve: {e}")
        return score_dist_path, None


if __name__ == "__main__":
    main()
