import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, auc
import os
import matplotlib.cm as cm
from ChunkedPreprocessedDataset import ChunkedPreprocessedDataset
from CNNs.singleStreams import CalorimeterCNN

# paths
TEST_PATH = "/data/azamer/ALP_HDF5/preprocessed/test_data_metadata.json"
MODEL_PATH = "./output/final_model.pth"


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
    raw_h5_path = "/data/azamer/ALP_HDF5/alp_gamma_50_300_GeV_merged_TEST.h5"
    return raw_h5_path


def save_predictions_to_hdf5(predictions, indices, raw_h5_path):
    """
    Save CNN predictions directly to the original HDF5 file (vectorized)

    Args:
        predictions: numpy array of CNN scores
        indices: list of indices corresponding to the predictions
        raw_h5_path: path to the HDF5 file to modify
    """
    print(f"Saving {len(predictions)} predictions to {raw_h5_path}")

    with h5py.File(raw_h5_path, "r+") as h5_file:
        jets_dataset = h5_file["jets"]
        current_fields = list(jets_dataset.dtype.names)

        if "cnn_score" in current_fields:
            print("cnn_score field already exists - overwriting values")
            # Simply update the existing field using fancy indexing
            cnn_scores = jets_dataset["cnn_score"][:]
            cnn_scores[indices] = predictions.astype(np.float32)
            jets_dataset["cnn_score"][:] = cnn_scores

        else:
            print("Adding new cnn_score field - reading existing data...")
            # Read all data at once
            old_data = jets_dataset[:]

            # Create new dtype
            new_dtype = jets_dataset.dtype.descr + [("cnn_score", "<f4")]

            print("Creating new structured array...")
            # Create new array and initialize all fields
            new_full_data = np.empty(len(old_data), dtype=new_dtype)

            # Copy all old fields efficiently
            for field in current_fields:
                new_full_data[field] = old_data[field]

            # Initialize cnn_score to -1.0, then set predictions
            new_full_data["cnn_score"][:] = -1.0
            new_full_data["cnn_score"][indices] = predictions.astype(np.float32)

            print("Replacing dataset...")
            # Delete and recreate
            del h5_file["jets"]
            h5_file.create_dataset("jets", data=new_full_data)

        print(f"Successfully added cnn_score field with {len(predictions)} predictions")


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
        mass_data = h5_file["jets"]["particle_m"][:]

        # Check if indices are within range
        max_idx = len(mass_data) - 1
        valid_indices = [idx for idx in all_indices if idx <= max_idx]

        if len(valid_indices) < len(all_indices):
            print(f"Warning: {len(all_indices) - len(valid_indices)} indices out of range")
            all_preds = all_preds[: len(valid_indices)]
            all_labels = all_labels[: len(valid_indices)]

        masses = mass_data[valid_indices]

        print(f"Retrieved {len(masses)} mass values")

    return all_preds, all_labels, masses, valid_indices


def plot_roc_by_mass_point(predictions, labels, masses, save_path="output/mass_point_roc_curves.png"):
    """
    Plot ROC curves for binned continuous mass points
    """
    plt.figure(figsize=(12, 9))

    # Separate ALP and photon data
    alp_mask = labels == 1
    photon_mask = labels == 0

    alp_masses = masses[alp_mask]
    alp_predictions = predictions[alp_mask]

    photon_predictions = predictions[photon_mask]
    # photon_labels = labels[photon_mask]

    print(f"Total ALPs: {len(alp_masses)}, Total photons: {len(photon_predictions)}")
    print(f"ALP mass range: {alp_masses.min():.4f} to {alp_masses.max():.4f} GeV")

    # Plot overall ROC curve first
    fpr_all, tpr_all, _ = roc_curve(labels, predictions)
    roc_auc_all = auc(fpr_all, tpr_all)
    plt.plot(fpr_all, tpr_all, color="black", lw=4, linestyle="dashdot", label=f"All data, AUC = {roc_auc_all:.2f}")
    print(f"Overall AUC = {roc_auc_all:.2f}")

    # Create quantile-based bins (equal number of ALPs per bin)
    n_bins = 8  # Reasonable number for visualization

    # Calculate quantiles to create bins with roughly equal ALP counts
    quantiles = np.linspace(0, 100, n_bins + 1)
    mass_bin_edges = np.percentile(alp_masses, quantiles)

    # Ensure the edges capture the full range
    mass_bin_edges[0] = alp_masses.min() - 1e-6
    mass_bin_edges[-1] = alp_masses.max() + 1e-6

    print(f"\nUsing {n_bins} quantile-based mass bins:")
    for i in range(n_bins):
        print(f"  Bin {i+1}: {mass_bin_edges[i]:.4f} to {mass_bin_edges[i+1]:.4f} GeV")

    # Create colormap
    colors = cm.Blues(np.linspace(0.3, 1.0, n_bins))

    mass_auc_values = []

    # Process each mass bin
    for i in range(n_bins):
        bin_min = mass_bin_edges[i]
        bin_max = mass_bin_edges[i + 1]

        # Find ALPs in this mass bin
        if i == n_bins - 1:  # Last bin includes the upper edge
            bin_mask = (alp_masses >= bin_min) & (alp_masses <= bin_max)
        else:
            bin_mask = (alp_masses >= bin_min) & (alp_masses < bin_max)

        bin_alp_predictions = alp_predictions[bin_mask]
        bin_alp_count = len(bin_alp_predictions)

        if bin_alp_count == 0:
            print(f"  Bin {i+1}: No ALPs found, skipping")
            continue

        # Combine this bin's ALPs with all photons for ROC calculation
        combined_predictions = np.concatenate([bin_alp_predictions, photon_predictions])
        combined_labels = np.concatenate([np.ones(bin_alp_count), np.zeros(len(photon_predictions))])

        # Calculate ROC curve and AUC
        fpr, tpr, _ = roc_curve(combined_labels, combined_predictions)
        roc_auc = auc(fpr, tpr)

        # Store results
        bin_center = (bin_min + bin_max) / 2
        mass_auc_values.append((bin_center, roc_auc, bin_alp_count, bin_min, bin_max))

        # Plot ROC curve
        label_text = f"m ∈ [{bin_min:.3f}, {bin_max:.3f}] GeV\nAUC = {roc_auc:.2f}, N = {bin_alp_count}"
        plt.plot(fpr, tpr, color=colors[i], lw=2, label=label_text)

        print(f"  Bin {i+1}: {bin_alp_count} ALPs, AUC = {roc_auc:.3f}")

    # Add diagonal reference line
    plt.plot([0, 1], [0, 1], "r--", lw=2, alpha=0.5)

    # Set plot properties
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=14)
    plt.ylabel("True Positive Rate", fontsize=14)
    plt.title("ROC Curves by ALP Mass Bins (Quantile-Based)", fontsize=16)
    plt.legend(loc="lower right", fontsize=10, ncol=2)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"ROC curves saved to {save_path}")

    # Plot AUC vs Mass (bin centers)
    if mass_auc_values:
        plt.figure(figsize=(12, 6))

        bin_centers = [x[0] for x in mass_auc_values]
        aucs = [x[1] for x in mass_auc_values]
        counts = [x[2] for x in mass_auc_values]
        bin_mins = [x[3] for x in mass_auc_values]
        bin_maxs = [x[4] for x in mass_auc_values]

        # Create bar plot showing mass ranges
        bar_widths = [bin_maxs[i] - bin_mins[i] for i in range(len(bin_centers))]
        bars = plt.bar(
            bin_centers,
            aucs,
            width=bar_widths,
            alpha=0.7,
            color=colors[: len(bin_centers)],
            edgecolor="black",
            linewidth=1,
        )

        # Add count labels on bars
        for i, (bar, count) in enumerate(zip(bars, counts)):
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2.0, height + 0.01, f"N={count}", ha="center", va="bottom", fontsize=10
            )

        plt.xlabel("ALP Mass (GeV)", fontsize=14)
        plt.ylabel("ROC AUC Score", fontsize=14)
        plt.title("Model Performance vs. ALP Mass (Quantile-Based Bins)", fontsize=16)
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1.05)

        # Add trend line
        if len(bin_centers) > 2:
            from scipy.stats import linregress

            slope, intercept, r_value, _, _ = linregress(bin_centers, aucs)
            trend_x = np.linspace(min(bin_centers), max(bin_centers), 100)
            trend_y = slope * trend_x + intercept
            plt.plot(trend_x, trend_y, "r--", linewidth=2, alpha=0.8, label=f"Trend line (R² = {r_value**2:.3f})")
            plt.legend()

        auc_trend_path = save_path.replace(".png", "_auc_vs_mass.png")
        plt.tight_layout()
        plt.savefig(auc_trend_path, dpi=300, bbox_inches="tight")
        print(f"AUC vs. Mass plot saved to {auc_trend_path}")

    return save_path


def plot_score_distributions(predictions, labels, masses, save_path="output/score_distributions.png"):
    """
    Plot CNN score distributions for signal (ALPs) vs background (gammas)
    """
    plt.figure(figsize=(10, 7))

    # Check what classes we have
    unique_labels = np.unique(labels)
    classes = []

    # Define label names
    label_names = {0: "$\gamma$ (Background)", 1: "ALPs (Signal)"}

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
    plt.ylabel("Frequency", fontsize=14)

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


def plot_score_distributions_by_mass(predictions, labels, masses, save_path="output/score_distributions_by_mass.png"):
    """
    Plot CNN score distributions for different mass points
    """
    # Get unique mass values
    unique_masses = np.unique(masses)
    alp_masses = unique_masses[unique_masses > 0]

    # Create a colormap for masses
    colors = cm.plasma(np.linspace(0.3, 1.0, len(alp_masses)))

    # Create figure
    plt.figure(figsize=(12, 8))

    # Plot background distribution first
    bg_mask = labels == 0
    if np.sum(bg_mask) > 0:
        bg_scores = predictions[bg_mask]
        plt.hist(
            bg_scores,
            bins=50,
            alpha=0.7,
            density=True,
            label=f"γ (Background, m=0.0 GeV, N={np.sum(bg_mask)})",
            color="orange",
        )

    # Plot signal distributions for each mass point
    for i, mass in enumerate(alp_masses):
        mask = masses == mass
        if np.sum(mask) > 0:
            scores = predictions[mask]
            plt.hist(
                scores,
                bins=50,
                alpha=0.5,
                density=True,
                label=f"ALPs (m={mass:.2f} GeV, N={np.sum(mask)})",
                color=colors[i],
            )

    plt.xlabel("CNN Score", fontsize=14)
    plt.ylabel("Normalized Frequency", fontsize=14)
    plt.title("CNN Score Distributions by Mass", fontsize=16)
    # log scale lauren
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)

    # Save figure
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Score distributions by mass saved to {save_path}")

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
    test_loader = DataLoader(test_dataset, batch_size=32, num_workers=1, pin_memory=(device == "cuda"), drop_last=False)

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
    predictions, labels, masses, valid_indices = get_predictions_with_mass(model, test_loader, raw_h5_path, device)
    # Save predictions to HDF5 file
    save_predictions_to_hdf5(predictions, valid_indices, raw_h5_path)

    print("Data summary:")
    print(f"  - Predictions shape: {predictions.shape}")
    print(f"  - Labels shape: {labels.shape}")
    print(f"  - Masses shape: {masses.shape}")
    print(f"  - Mass range: {masses.min():.4f} to {masses.max():.4f} GeV")

    # Examine class distribution
    class_counts = np.bincount(labels.astype(int))
    print(f"  - Class distribution: {class_counts}")
    print(f"    Class 0 (background): {class_counts[0]} samples ({class_counts[0]/len(labels)*100:.1f}%)")
    if len(class_counts) > 1:
        print(f"    Class 1 (signal): {class_counts[1]} samples ({class_counts[1]/len(labels)*100:.1f}%)")

    # Plot ROC curves by discrete mass points
    print("\nPlotting ROC curves by discrete mass points...")
    roc_path = plot_roc_by_mass_point(predictions, labels, masses)

    # Plot score distributions by mass
    print("Plotting score distributions by mass...")
    # dist_path = plot_score_distributions_by_mass(predictions, labels, masses)

    # Add this code to generate the regular score distribution
    print("Plotting overall score distributions...")
    overall_dist_path = plot_score_distributions(predictions, labels, masses)

    print("Analysis complete!")
    print(f"ROC curves saved to: {roc_path}")
    # print(f"Score distributions by mass saved to: {dist_path}")
    print(f"Overall score distributions saved to: {overall_dist_path}")

    print("Analysis complete!")
    print(f"ROC curves saved to: {roc_path}")
    # print(f"Score distributions saved to: {dist_path}")


if __name__ == "__main__":
    main()
