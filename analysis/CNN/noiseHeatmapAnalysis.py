# score_noise_heatmap.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from torch.utils.data import DataLoader, Subset
import os
import time

# Import functions from existing files
from modelGroupAnalysis import load_model, NoisyDatasetWrapper, get_predictions
from ChunkedPreprocessedDataset import ChunkedPreprocessedDataset

# Set paths
TEST_PATH = "/data/azamer/ALP_HDF5/preprocessed/test_data_metadata.json"
OUTPUT_DIR = "score_noise_heatmaps"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Model paths (same as in modelGroupAnalysis)
MODEL_PATHS = {
    "MSAL": "/code/azamer/calo-ml/analysis/CNN/MSAL/best_model.pth",
    "MS3L": "/code/azamer/calo-ml/analysis/CNN/MS3L/best_model.pth",
    "SSAL": "/code/azamer/calo-ml/analysis/CNN/SSAL/best_model.pth",
    "SS3L": "/code/azamer/calo-ml/analysis/CNN/SS3L/best_model.pth",
}


def get_predictions_single_noise(model, dataset, noise_level, sample_fraction=0.2, batch_size=64):
    """Get predictions for a single noise level (optimized version)"""
    # Use only a fraction of the dataset for visualization
    n_samples = len(dataset)
    n_subset = int(n_samples * sample_fraction)
    indices = np.random.choice(n_samples, n_subset, replace=False)
    subset = Subset(dataset, indices)

    # Create noisy dataset wrapper
    noisy_dataset = NoisyDatasetWrapper(subset, noise_level=noise_level)
    noisy_loader = DataLoader(noisy_dataset, batch_size=batch_size, num_workers=2)

    # Get predictions
    preds, labels, scores = get_predictions(model, noisy_loader)

    return scores, labels


def create_score_noise_heatmap_fast(model_name, save_path, sample_fraction=0.2):
    """Create 2D histogram of CNN scores vs noise level (optimized version)"""

    start_time = time.time()

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    print(f"\nProcessing {model_name}...")
    model = load_model(model_name)

    # Load base dataset
    print("Loading dataset...")
    base_dataset = ChunkedPreprocessedDataset(TEST_PATH, max_chunks_in_memory=5)
    print(f"Dataset size: {len(base_dataset)} samples")
    print(f"Using {sample_fraction*100:.0f}% of data for visualization")

    # Define noise levels
    noise_levels = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05]

    # Collect predictions at each noise level
    all_scores_by_noise = {}
    all_labels_by_noise = {}

    print("Getting predictions for each noise level...")
    for i, noise_level in enumerate(noise_levels):
        print(f"  [{i+1}/{len(noise_levels)}] Noise level {noise_level:.3f}")
        scores, labels = get_predictions_single_noise(
            model,
            base_dataset,
            noise_level,
            sample_fraction=sample_fraction,
            batch_size=64 if device.type == "cuda" else 32,
        )
        all_scores_by_noise[noise_level] = scores
        all_labels_by_noise[noise_level] = labels

    print("Creating visualizations...")

    # Define bins
    noise_min = 0.0
    noise_max = 0.05
    score_bins = np.linspace(0.0, 1.0, 101)

    # Create the extreme contrast heatmap for combined data
    fig_extreme, ax_extreme = plt.subplots(figsize=(12, 9))

    # Create 2D histogram data
    hist_extreme = np.zeros((len(score_bins) - 1, len(noise_levels)))

    for i, noise_level in enumerate(noise_levels):
        scores = all_scores_by_noise[noise_level]
        hist, _ = np.histogram(scores, bins=score_bins)
        hist_extreme[:, i] = hist

    # Apply extreme transformation
    hist_extreme = np.power(hist_extreme, 0.5)

    # Apply threshold
    threshold = np.percentile(hist_extreme[hist_extreme > 0], 10)
    hist_extreme[hist_extreme < threshold] = 0

    # Create the plot
    im_extreme = ax_extreme.imshow(
        hist_extreme,
        origin="lower",
        aspect="auto",
        extent=[noise_min, noise_max, 0.0, 1.0],
        cmap="inferno",
        interpolation="nearest",
        norm=LogNorm(vmin=1, vmax=hist_extreme.max() + 1),
    )

    # Add decision boundary line at score=0.5
    ax_extreme.axhline(y=0.5, color="white", linestyle="--", linewidth=1, alpha=0.7)

    # Customize the plot
    ax_extreme.set_xlim(noise_min, noise_max)
    ax_extreme.set_ylim(0.0, 1.0)
    ax_extreme.set_xlabel("Noise Level", fontsize=14)
    ax_extreme.set_ylabel("CNN Score", fontsize=14)
    ax_extreme.set_title(f"{model_name} - Score Distribution by Noise Level (Extreme Contrast)", fontsize=16)

    # Set x-ticks
    noise_ticks = np.arange(0.0, 0.055, 0.005)
    ax_extreme.set_xticks(noise_ticks)
    ax_extreme.set_xticklabels([f"{n:.3f}" for n in noise_ticks], rotation=45)

    ax_extreme.grid(True, alpha=0.3, which="both")

    # Add summary statistics
    n_events_used = len(all_labels_by_noise[0.0])
    alp_count = np.sum(all_labels_by_noise[0.0] == 1)
    photon_count = np.sum(all_labels_by_noise[0.0] == 0)

    textstr = f"Events used: {n_events_used}\nALPs: {alp_count}\nPhotons: {photon_count}\n({sample_fraction*100:.0f}% of test set)"
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.8)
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

    # Create class-separated heatmaps with extreme contrast
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    # Separate data by class
    hist_data_photons = np.zeros((len(score_bins) - 1, len(noise_levels)))
    hist_data_alps = np.zeros((len(score_bins) - 1, len(noise_levels)))

    for i, noise_level in enumerate(noise_levels):
        scores = all_scores_by_noise[noise_level]
        labels = all_labels_by_noise[noise_level]

        photon_scores = scores[labels == 0]
        alp_scores = scores[labels == 1]

        hist_photons, _ = np.histogram(photon_scores, bins=score_bins)
        hist_alps, _ = np.histogram(alp_scores, bins=score_bins)

        hist_data_photons[:, i] = hist_photons
        hist_data_alps[:, i] = hist_alps

    # Apply extreme transformation to both
    hist_data_photons_extreme = np.power(hist_data_photons, 0.5)
    threshold_photons = np.percentile(hist_data_photons_extreme[hist_data_photons_extreme > 0], 10)
    hist_data_photons_extreme[hist_data_photons_extreme < threshold_photons] = 0

    hist_data_alps_extreme = np.power(hist_data_alps, 0.5)
    threshold_alps = np.percentile(hist_data_alps_extreme[hist_data_alps_extreme > 0], 10)
    hist_data_alps_extreme[hist_data_alps_extreme < threshold_alps] = 0

    # Plot photons with extreme contrast
    im1 = ax1.imshow(
        hist_data_photons_extreme,
        origin="lower",
        aspect="auto",
        extent=[noise_min, noise_max, 0.0, 1.0],
        cmap="Oranges",
        interpolation="nearest",
        norm=LogNorm(vmin=1, vmax=hist_data_photons_extreme.max() + 1),
    )
    ax1.set_xlabel("Noise Level", fontsize=14)
    ax1.set_ylabel("CNN Score", fontsize=14)
    ax1.set_title(f"{model_name} - Photon Scores by Noise Level (Extreme Contrast)", fontsize=16)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0.5, color="black", linestyle="--", linewidth=1, alpha=0.7)
    ax1.set_xticks(noise_ticks)
    ax1.set_xticklabels([f"{n:.3f}" for n in noise_ticks], rotation=45)
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # Plot ALPs with extreme contrast
    im2 = ax2.imshow(
        hist_data_alps_extreme,
        origin="lower",
        aspect="auto",
        extent=[noise_min, noise_max, 0.0, 1.0],
        cmap="Blues",
        interpolation="nearest",
        norm=LogNorm(vmin=1, vmax=hist_data_alps_extreme.max() + 1),
    )
    ax2.set_xlabel("Noise Level", fontsize=14)
    ax2.set_ylabel("CNN Score", fontsize=14)
    ax2.set_title(f"{model_name} - ALP Scores by Noise Level (Extreme Contrast)", fontsize=16)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0.5, color="black", linestyle="--", linewidth=1, alpha=0.7)
    ax2.set_xticks(noise_ticks)
    ax2.set_xticklabels([f"{n:.3f}" for n in noise_ticks], rotation=45)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    class_save_path = save_path.replace(".png", "_by_class_extreme.png")
    plt.savefig(class_save_path, dpi=300, bbox_inches="tight")
    plt.close()

    elapsed_time = time.time() - start_time
    print(f"  Completed in {elapsed_time:.1f} seconds")
    print(f"  Saved extreme heatmap to {extreme_save_path}")
    print(f"  Saved class-separated extreme heatmap to {class_save_path}")

    return all_scores_by_noise, all_labels_by_noise


def main():
    """Generate score vs noise heatmaps for all models (fast version)"""

    print("Generating Score vs Noise Heatmaps (Clean Version)")
    print("=" * 50)

    # You can adjust the sample fraction here
    sample_fraction = 0.2

    total_start = time.time()

    # Process each model
    for model_name in MODEL_PATHS.keys():
        save_path = os.path.join(OUTPUT_DIR, f"{model_name}_score_noise_heatmap.png")
        create_score_noise_heatmap_fast(model_name, save_path, sample_fraction=sample_fraction)

    total_time = time.time() - total_start
    print(f"\nTotal execution time: {total_time:.1f} seconds")
    print("=" * 50)
    print("All heatmaps generated successfully!")
    print("=" * 50)


if __name__ == "__main__":
    main()
