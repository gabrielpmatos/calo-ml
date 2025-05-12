# score_mass_heatmap.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import h5py
from torch.utils.data import DataLoader
import os
from collections import Counter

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


def analyze_mass_distribution(masses, labels):
    """Analyze and print the distribution of events by mass"""
    print("\n=== Mass Distribution Analysis ===")

    # Round masses to handle floating point precision
    masses_rounded = np.round(masses, 3)

    # Separate by class
    alp_mask = labels == 1
    photon_mask = labels == 0

    alp_masses = masses_rounded[alp_mask]
    photon_masses = masses_rounded[photon_mask]

    # Count events at each mass
    alp_mass_counts = Counter(alp_masses)
    photon_mass_counts = Counter(photon_masses)

    # Get all unique masses
    all_unique_masses = sorted(set(list(alp_mass_counts.keys()) + list(photon_mass_counts.keys())))

    print(f"\nTotal unique mass values: {len(all_unique_masses)}")
    print(f"Mass range: {min(all_unique_masses):.3f} to {max(all_unique_masses):.3f} GeV")

    print("\nEvent counts by mass:")
    print(f"{'Mass (GeV)':>12} | {'ALPs':>8} | {'Photons':>8} | {'Total':>8}")
    print("-" * 50)

    total_alps = 0
    total_photons = 0

    for mass in all_unique_masses:
        alp_count = alp_mass_counts.get(mass, 0)
        photon_count = photon_mass_counts.get(mass, 0)
        total_count = alp_count + photon_count

        total_alps += alp_count
        total_photons += photon_count

        print(f"{mass:>12.3f} | {alp_count:>8} | {photon_count:>8} | {total_count:>8}")

    print("-" * 50)
    print(f"{'TOTAL':>12} | {total_alps:>8} | {total_photons:>8} | {total_alps + total_photons:>8}")

    # Also print some statistics
    print("\nMass statistics:")
    print(f"  Number of events with mass = 0: {np.sum(masses_rounded == 0)}")
    print(f"  Number of events with mass > 0: {np.sum(masses_rounded > 0)}")
    print(f"  Minimum non-zero mass: {masses_rounded[masses_rounded > 0].min():.3f} GeV")
    print(f"  Maximum mass: {masses_rounded.max():.3f} GeV")

    return all_unique_masses, alp_mass_counts, photon_mass_counts


def create_score_mass_heatmap(scores, labels, masses, model_name, save_path):
    """Create 2D histogram of CNN scores vs mass with enhanced contrast"""

    # First, analyze the mass distribution
    unique_masses, alp_mass_counts, photon_mass_counts = analyze_mass_distribution(masses, labels)

    # Set up the figure
    fig, ax = plt.subplots(figsize=(12, 9))

    # Define bins based on actual data range
    # Since masses are discrete, center bins around the actual values
    mass_min = 0.0
    mass_max = 0.1
    mass_bins = np.linspace(mass_min - 0.005, mass_max + 0.005, 12)  # 11 bins for 0.00 to 0.10

    # Score bins: fine-grained for better resolution
    score_bins = np.linspace(0.0, 1.0, 101)

    # Create separate histograms for ALPs and photons
    alp_mask = labels == 1
    photon_mask = labels == 0

    # Compute 2D histograms
    alp_hist, mass_edges, score_edges = np.histogram2d(masses[alp_mask], scores[alp_mask], bins=[mass_bins, score_bins])

    photon_hist, _, _ = np.histogram2d(masses[photon_mask], scores[photon_mask], bins=[mass_bins, score_bins])

    # Combine histograms
    total_hist = alp_hist + photon_hist

    # Create the heatmap
    im = ax.imshow(
        total_hist.T,
        origin="lower",
        aspect="auto",
        extent=[mass_min, mass_max, 0.0, 1.0],
        cmap="plasma",  # Changed to plasma for better contrast
        interpolation="nearest",
    )

    # Set explicit axis limits
    ax.set_xlim(mass_min, mass_max)
    ax.set_ylim(0.0, 1.0)

    # Add the pink box overlay for problematic low-mass region
    problem_box = plt.Rectangle(
        (0.0, 0.0), 0.03, 1.0, fill=False, edgecolor="magenta", linewidth=2, linestyle="--", alpha=0.8
    )
    ax.add_patch(problem_box)

    # Add text annotation
    ax.text(
        0.015,
        0.5,
        "Low mass\nALPs\n(poor\nperformance)",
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

    # Set x-ticks at actual mass values
    mass_ticks = np.arange(0.0, 0.11, 0.01)
    ax.set_xticks(mass_ticks)
    ax.set_xticklabels([f"{m:.2f}" for m in mass_ticks], rotation=45)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Number of Events", fontsize=12)

    # Add grid
    ax.grid(True, alpha=0.3, which="both")

    # Add summary statistics
    total_alp = np.sum(alp_mask)
    total_photon = np.sum(photon_mask)
    actual_mass_min = masses.min()
    actual_mass_max = masses.max()

    textstr = f"Total ALPs: {total_alp}\nTotal photons: {total_photon}\nMass range: {actual_mass_min:.3f}-{actual_mass_max:.3f} GeV"
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.8)
    ax.text(
        0.98,
        0.02,
        textstr,
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox=props,
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Create enhanced contrast version with log scale
    fig_log, ax_log = plt.subplots(figsize=(12, 9))

    # Apply threshold and contrast enhancement
    hist_enhanced = total_hist.copy()

    # Option 1: Apply power transformation for better contrast
    # hist_enhanced = np.power(hist_enhanced, 0.7)  # Adjust exponent for contrast

    # Option 2: Apply percentile-based clipping
    vmin = np.percentile(hist_enhanced[hist_enhanced > 0], 5)  # 5th percentile
    vmax = np.percentile(hist_enhanced[hist_enhanced > 0], 95)  # 95th percentile

    # Plot with enhanced log normalization
    im_log = ax_log.imshow(
        hist_enhanced.T + 1,
        origin="lower",
        aspect="auto",
        extent=[mass_min, mass_max, 0.0, 1.0],
        cmap="hot",  # Hot colormap for high contrast
        interpolation="nearest",
        norm=LogNorm(vmin=vmin + 1, vmax=vmax + 1),  # Adjusted limits
    )

    # Add contour lines for better visualization of structure
    contour_levels = [10, 50, 100, 500, 1000]  # Adjust levels as needed
    contours = ax_log.contour(
        np.linspace(mass_min, mass_max, hist_enhanced.shape[0]),
        np.linspace(0, 1, hist_enhanced.shape[1]),
        hist_enhanced.T,
        levels=contour_levels,
        colors="white",
        alpha=0.3,
        linewidths=1,
    )
    ax_log.clabel(contours, inline=True, fontsize=8, fmt="%d")

    # Set the same axis limits and annotations
    ax_log.set_xlim(mass_min, mass_max)
    ax_log.set_ylim(0.0, 1.0)

    ax_log.add_patch(
        plt.Rectangle((0.0, 0.0), 0.03, 1.0, fill=False, edgecolor="magenta", linewidth=2, linestyle="--", alpha=0.8)
    )

    ax_log.set_xlabel("ALP Mass (GeV)", fontsize=14)
    ax_log.set_ylabel("CNN Score", fontsize=14)
    ax_log.set_title(f"{model_name} - Score Distribution by Mass (Enhanced Contrast)", fontsize=16)
    ax_log.set_xticks(mass_ticks)
    ax_log.set_xticklabels([f"{m:.2f}" for m in mass_ticks], rotation=45)
    ax_log.grid(True, alpha=0.3, which="both")
    ax_log.text(
        0.98,
        0.02,
        textstr,
        transform=ax_log.transAxes,
        fontsize=12,
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox=props,
    )

    cbar_log = plt.colorbar(im_log, ax=ax_log, fraction=0.046, pad=0.04)
    cbar_log.set_label("Number of Events (enhanced contrast)", fontsize=12)

    plt.tight_layout()
    log_save_path = save_path.replace(".png", "_enhanced.png")
    plt.savefig(log_save_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Create a third version with extreme contrast
    fig_extreme, ax_extreme = plt.subplots(figsize=(12, 9))

    # Apply more extreme transformation
    hist_extreme = total_hist.copy()
    hist_extreme = np.power(hist_extreme, 0.5)  # Square root transformation

    # Apply stronger threshold
    threshold = np.percentile(hist_extreme[hist_extreme > 0], 10)
    hist_extreme[hist_extreme < threshold] = 0

    im_extreme = ax_extreme.imshow(
        hist_extreme.T,
        origin="lower",
        aspect="auto",
        extent=[mass_min, mass_max, 0.0, 1.0],
        cmap="inferno",  # High contrast colormap
        interpolation="nearest",
        norm=LogNorm(vmin=1, vmax=hist_extreme.max() + 1),
    )

    # Same annotations
    ax_extreme.set_xlim(mass_min, mass_max)
    ax_extreme.set_ylim(0.0, 1.0)
    ax_extreme.add_patch(
        plt.Rectangle((0.0, 0.0), 0.03, 1.0, fill=False, edgecolor="magenta", linewidth=2, linestyle="--", alpha=0.8)
    )
    ax_extreme.set_xlabel("ALP Mass (GeV)", fontsize=14)
    ax_extreme.set_ylabel("CNN Score", fontsize=14)
    ax_extreme.set_title(f"{model_name} - Score Distribution by Mass (Extreme Contrast)", fontsize=16)
    ax_extreme.set_xticks(mass_ticks)
    ax_extreme.set_xticklabels([f"{m:.2f}" for m in mass_ticks], rotation=45)
    ax_extreme.grid(True, alpha=0.3, which="both")
    ax_extreme.text(
        0.98,
        0.02,
        textstr,
        transform=ax_extreme.transAxes,
        fontsize=12,
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox=props,
    )

    cbar_extreme = plt.colorbar(im_extreme, ax=ax_extreme, fraction=0.046, pad=0.04)
    cbar_extreme.set_label("Number of Events (extreme contrast)", fontsize=12)

    plt.tight_layout()
    extreme_save_path = save_path.replace(".png", "_extreme.png")
    plt.savefig(extreme_save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nSaved heatmap to {save_path}")
    print(f"Saved enhanced contrast heatmap to {log_save_path}")
    print(f"Saved extreme contrast heatmap to {extreme_save_path}")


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
        print(f"\n{'='*50}")
        print(f"Processing {model_key} - {config['name']}")
        print("=" * 50)

        # Load model
        model = load_model(config, device)

        # Get predictions with mass
        scores, labels, masses = get_predictions_with_mass(model, test_loader, raw_h5_path, device)

        # Print summary statistics
        alp_mask = labels == 1
        photon_mask = labels == 0
        print("\nDataset summary:")
        print(f"  Total events: {len(labels)}")
        print(f"  ALPs: {np.sum(alp_mask)} ({np.sum(alp_mask)/len(labels)*100:.1f}%)")
        print(f"  Photons: {np.sum(photon_mask)} ({np.sum(photon_mask)/len(labels)*100:.1f}%)")

        # Create heatmap (this function also prints detailed mass distribution)
        save_path = os.path.join(PLOT_DIR, f"{model_key}_score_mass_heatmap.png")
        create_score_mass_heatmap(scores, labels, masses, config["name"], save_path)

    print("\n" + "=" * 50)
    print("All heatmaps generated successfully!")
    print("=" * 50)


if __name__ == "__main__":
    main()
