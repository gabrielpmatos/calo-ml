# score_noise_heatmap.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import os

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


def create_score_noise_heatmap(model_name, save_path):
    """Create 2D histogram of CNN scores vs noise level for a single model"""

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    print(f"\nProcessing {model_name}...")
    model = load_model(model_name)

    # Load base dataset
    base_dataset = ChunkedPreprocessedDataset(TEST_PATH, max_chunks_in_memory=5)

    # Define noise levels
    noise_levels = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05]

    # Collect predictions at each noise level
    all_scores_by_noise = {}
    all_labels_by_noise = {}

    for noise_level in noise_levels:
        print(f"  Testing with noise level {noise_level}")

        # Create noisy dataset wrapper
        noisy_dataset = NoisyDatasetWrapper(base_dataset, noise_level=noise_level)
        noisy_loader = DataLoader(noisy_dataset, batch_size=32)

        # Get predictions using the existing function
        preds, labels, scores = get_predictions(model, noisy_loader)

        all_scores_by_noise[noise_level] = scores
        all_labels_by_noise[noise_level] = labels

        # Print statistics
        print(f"    Mean score: {np.mean(scores):.3f} ± {np.std(scores):.3f}")
        print(f"    Score range: [{np.min(scores):.3f}, {np.max(scores):.3f}]")

    # Create the heatmap
    fig, ax = plt.subplots(figsize=(12, 9))

    # Define bins
    score_bins = np.linspace(0.0, 1.0, 101)

    # Create 2D histogram data
    hist_data = np.zeros((len(noise_levels), len(score_bins) - 1))

    for i, noise_level in enumerate(noise_levels):
        scores = all_scores_by_noise[noise_level]
        hist, _ = np.histogram(scores, bins=score_bins)
        hist_data[i, :] = hist

    # Create the heatmap
    im = ax.imshow(
        hist_data.T,
        origin="lower",
        aspect="auto",
        extent=[noise_levels[0], noise_levels[-1], 0.0, 1.0],
        cmap="plasma",
        interpolation="nearest",
    )

    # Customize the plot
    ax.set_xlabel("Noise Level", fontsize=14)
    ax.set_ylabel("CNN Score", fontsize=14)
    ax.set_title(f"{model_name} - Score Distribution by Noise Level", fontsize=16)

    # Add vertical line at noise=0.005 where multi-stream models fail
    ax.axvline(x=0.005, color="red", linestyle="--", linewidth=2, alpha=0.7)
    ax.text(
        0.006,
        0.9,
        "Critical noise\nlevel",
        fontsize=11,
        color="red",
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )

    # Add horizontal line at score=0.5 (decision boundary)
    ax.axhline(y=0.5, color="white", linestyle="--", linewidth=1, alpha=0.7)
    ax.text(0.045, 0.52, "Decision boundary", fontsize=10, color="white", ha="center", va="bottom")

    # Add grid
    ax.grid(True, alpha=0.3, which="both")

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Number of Events", fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Create class-separated heatmaps
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    # Separate data by class
    hist_data_photons = np.zeros((len(noise_levels), len(score_bins) - 1))
    hist_data_alps = np.zeros((len(noise_levels), len(score_bins) - 1))

    for i, noise_level in enumerate(noise_levels):
        scores = all_scores_by_noise[noise_level]
        labels = all_labels_by_noise[noise_level]

        photon_scores = scores[labels == 0]
        alp_scores = scores[labels == 1]

        hist_photons, _ = np.histogram(photon_scores, bins=score_bins)
        hist_alps, _ = np.histogram(alp_scores, bins=score_bins)

        hist_data_photons[i, :] = hist_photons
        hist_data_alps[i, :] = hist_alps

    # Plot photons
    im1 = ax1.imshow(
        hist_data_photons.T,
        origin="lower",
        aspect="auto",
        extent=[noise_levels[0], noise_levels[-1], 0.0, 1.0],
        cmap="Oranges",
        interpolation="nearest",
    )
    ax1.set_xlabel("Noise Level", fontsize=14)
    ax1.set_ylabel("CNN Score", fontsize=14)
    ax1.set_title(f"{model_name} - Photon Scores by Noise Level", fontsize=16)
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=0.005, color="red", linestyle="--", linewidth=2, alpha=0.7)
    ax1.axhline(y=0.5, color="black", linestyle="--", linewidth=1, alpha=0.7)
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # Plot ALPs
    im2 = ax2.imshow(
        hist_data_alps.T,
        origin="lower",
        aspect="auto",
        extent=[noise_levels[0], noise_levels[-1], 0.0, 1.0],
        cmap="Blues",
        interpolation="nearest",
    )
    ax2.set_xlabel("Noise Level", fontsize=14)
    ax2.set_ylabel("CNN Score", fontsize=14)
    ax2.set_title(f"{model_name} - ALP Scores by Noise Level", fontsize=16)
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=0.005, color="red", linestyle="--", linewidth=2, alpha=0.7)
    ax2.axhline(y=0.5, color="black", linestyle="--", linewidth=1, alpha=0.7)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    class_save_path = save_path.replace(".png", "_by_class.png")
    plt.savefig(class_save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"  Saved heatmap to {save_path}")
    print(f"  Saved class-separated heatmap to {class_save_path}")

    return all_scores_by_noise, all_labels_by_noise


def main():
    """Generate score vs noise heatmaps for all models"""

    print("Generating Score vs Noise Heatmaps")
    print("=" * 50)

    # Process each model
    for model_name in MODEL_PATHS.keys():
        save_path = os.path.join(OUTPUT_DIR, f"{model_name}_score_noise_heatmap.png")
        create_score_noise_heatmap(model_name, save_path)

    print("\n" + "=" * 50)
    print("All heatmaps generated successfully!")
    print("=" * 50)


if __name__ == "__main__":
    main()
