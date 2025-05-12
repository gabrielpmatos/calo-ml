# score_mass_heatmap.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import h5py
from torch.utils.data import DataLoader
import os

# Import model architectures exactly as specified
from CNNs.multiStreamCNN import CalorimeterCNN as MultiStreamCNN
from CNNs.multiS3Layers import CalorimeterCNN as MultiStreamThreeLayers
from CNNs.singleStreams import CalorimeterCNN as SingleStreamCNN
from CNNs.singleStreams import SingleStreamCNN_FirstThreeLayers

# Import dataset
from ChunkedPreprocessedDataset import ChunkedPreprocessedDataset

# Set paths
TEST_PATH = "/data/azamer/ALP_HDF5/preprocessed/test_data_metadata.json"
PLOT_DIR = "score_mass_heatmaps"
os.makedirs(PLOT_DIR, exist_ok=True)

# Model definitions
MODEL_CONFIGS = {
    "MSAL": {
        "path": "/code/azamer/calo-ml/analysis/CNN/MSAL/best_model.pth",
        "model_class": MultiStreamCNN,
        "name": "Multi-Stream All Layers",
    },
    "MS3L": {
        "path": "/code/azamer/calo-ml/analysis/CNN/MS3L/best_model.pth",
        "model_class": MultiStreamThreeLayers,
        "name": "Multi-Stream 3 Layers",
    },
    "SSAL": {
        "path": "/code/azamer/calo-ml/analysis/CNN/SSAL/best_model.pth",
        "model_class": SingleStreamCNN,
        "name": "Single-Stream All Layers",
    },
    "SS3L": {
        "path": "/code/azamer/calo-ml/analysis/CNN/SS3L/best_model.pth",
        "model_class": SingleStreamCNN_FirstThreeLayers,
        "name": "Single-Stream 3 Layers",
    },
}


def load_model(config, device):
    """Load model with specified architecture and weights"""
    model = config["model_class"](input_shape=(6, 32, 32))
    model.load_state_dict(torch.load(config["path"], map_location=device))
    model.to(device)
    model.eval()
    return model


def get_predictions_with_mass(model, test_loader, raw_h5_path, device):
    """Get model predictions along with mass information"""
    model.eval()
    all_scores = []
    all_labels = []
    all_indices = []

    with torch.no_grad():
        for i, (data, labels) in enumerate(test_loader):
            batch_size = data.shape[0]
            batch_indices = list(range(i * batch_size, min((i + 1) * batch_size, len(test_loader.dataset))))

            data = data.to(device)
            outputs = model(data)

            batch_scores = outputs.cpu().numpy().flatten()
            batch_labels = labels.cpu().numpy().flatten()

            all_scores.extend(batch_scores)
            all_labels.extend(batch_labels)
            all_indices.extend(batch_indices)

            if i % 100 == 0:
                print(f"    Processed {i}/{len(test_loader)} batches")

    # Get mass information
    with h5py.File(raw_h5_path, "r") as h5_file:
        mass_data = h5_file["jets"]["particle_mass"][:]
        masses = mass_data[all_indices]

    return np.array(all_scores), np.array(all_labels), masses


def create_score_mass_heatmap(scores, labels, masses, model_name, save_path):
    """Create 2D histogram of CNN scores vs mass"""

    # Set up the figure
    fig, ax = plt.subplots(figsize=(12, 9))

    # Define bins
    # Mass bins: discrete values from 0.00 to 0.10 in steps of 0.01
    mass_bins = np.arange(0.0, 0.11, 0.01)  # Includes 0.00, 0.01, ..., 0.10
    # Score bins: fine-grained for better resolution
    score_bins = np.linspace(0.0, 1.0, 101)  # 100 bins for score

    # Create separate histograms for ALPs and photons
    alp_mask = labels == 1
    photon_mask = labels == 0

    # Compute 2D histograms
    alp_hist, mass_edges, score_edges = np.histogram2d(masses[alp_mask], scores[alp_mask], bins=[mass_bins, score_bins])

    photon_hist, _, _ = np.histogram2d(masses[photon_mask], scores[photon_mask], bins=[mass_bins, score_bins])

    # Combine histograms (you could also plot them separately)
    total_hist = alp_hist + photon_hist

    # Create the heatmap
    # Use log scale for better visibility of low-density regions
    im = ax.imshow(
        total_hist.T,
        origin="lower",
        aspect="auto",
        extent=[mass_edges[0], mass_edges[-1], score_edges[0], score_edges[-1]],
        cmap="viridis",
        interpolation="nearest",
    )

    # Add the pink box overlay for problematic low-mass region
    # (Based on your ROC analysis showing low masses perform worse)
    problem_box = plt.Rectangle(
        (0.0, 0.0), 0.03, 1.0, fill=False, edgecolor="magenta", linewidth=2, linestyle="--", alpha=0.8
    )
    ax.add_patch(problem_box)

    # Add text annotation for the problem region
    ax.text(
        0.015,
        0.1,
        "Low mass\nALPs\n(poor\nperformance)",
        transform=ax.transAxes,
        fontsize=12,
        color="magenta",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )

    # Customize the plot
    ax.set_xlabel("ALP Mass (GeV)", fontsize=14)
    ax.set_ylabel("CNN Score", fontsize=14)
    ax.set_title(f"{model_name} - Score Distribution by Mass", fontsize=16)

    # Add discrete mass values on x-axis
    ax.set_xticks(mass_bins)
    ax.set_xticklabels([f"{m:.2f}" for m in mass_bins], rotation=45)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Number of Events", fontsize=12)

    # Add grid for better readability
    ax.grid(True, alpha=0.3, which="both")

    # Add summary statistics
    total_alp = np.sum(alp_mask)
    total_photon = np.sum(photon_mask)
    textstr = f"Total ALPs: {total_alp}\nTotal photons: {total_photon}"
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.8)
    ax.text(
        0.98,
        0.97,
        textstr,
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=props,
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Also create a version with log scale for better visibility
    fig_log, ax_log = plt.subplots(figsize=(12, 9))

    # Plot with log normalization
    im_log = ax_log.imshow(
        total_hist.T + 1,  # Add 1 to avoid log(0)
        origin="lower",
        aspect="auto",
        extent=[mass_edges[0], mass_edges[-1], score_edges[0], score_edges[-1]],
        cmap="viridis",
        interpolation="nearest",
        norm=LogNorm(),
    )

    # Add the same annotations
    ax_log.add_patch(
        plt.Rectangle((0.0, 0.0), 0.03, 1.0, fill=False, edgecolor="magenta", linewidth=2, linestyle="--", alpha=0.8)
    )

    ax_log.set_xlabel("ALP Mass (GeV)", fontsize=14)
    ax_log.set_ylabel("CNN Score", fontsize=14)
    ax_log.set_title(f"{model_name} - Score Distribution by Mass (Log Scale)", fontsize=16)
    ax_log.set_xticks(mass_bins)
    ax_log.set_xticklabels([f"{m:.2f}" for m in mass_bins], rotation=45)
    ax_log.grid(True, alpha=0.3, which="both")
    ax_log.text(
        0.98,
        0.97,
        textstr,
        transform=ax_log.transAxes,
        fontsize=12,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=props,
    )

    cbar_log = plt.colorbar(im_log, ax=ax_log, fraction=0.046, pad=0.04)
    cbar_log.set_label("Number of Events (log scale)", fontsize=12)

    plt.tight_layout()
    log_save_path = save_path.replace(".png", "_log.png")
    plt.savefig(log_save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved heatmap to {save_path}")
    print(f"Saved log-scale heatmap to {log_save_path}")


def main():
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load test dataset
    print("Loading test dataset...")
    test_dataset = ChunkedPreprocessedDataset(TEST_PATH, max_chunks_in_memory=5)
    test_loader = DataLoader(test_dataset, batch_size=32, num_workers=1, pin_memory=(device == "cuda"), drop_last=False)

    # Path to raw HDF5 file for mass information
    raw_h5_path = "/data/azamer/ALP_HDF5/single_photon_alp_gnn_TEST.h5"

    # Process each model
    for model_key, config in MODEL_CONFIGS.items():
        print(f"\nProcessing {model_key} - {config['name']}...")

        # Load model
        model = load_model(config, device)

        # Get predictions with mass
        scores, labels, masses = get_predictions_with_mass(model, test_loader, raw_h5_path, device)

        # Print summary statistics
        alp_mask = labels == 1
        photon_mask = labels == 0
        print(f"  Total events: {len(labels)}")
        print(f"  ALPs: {np.sum(alp_mask)} ({np.sum(alp_mask)/len(labels)*100:.1f}%)")
        print(f"  Photons: {np.sum(photon_mask)} ({np.sum(photon_mask)/len(labels)*100:.1f}%)")
        print(f"  Mass range: {masses.min():.3f} to {masses.max():.3f} GeV")

        # Create heatmap
        save_path = os.path.join(PLOT_DIR, f"{model_key}_score_mass_heatmap.png")
        create_score_mass_heatmap(scores, labels, masses, config["name"], save_path)

    print("\nAll heatmaps generated successfully!")


if __name__ == "__main__":
    main()
