# score_mass_heatmap.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import os
from collections import Counter

# Import model architectures exactly as specified
# from CNNs.multiS3Layers import CalorimeterCNN as MultiStreamThreeLayers
# from CNNs.multiStreamCNN import CalorimeterCNN as MultiStreamCNN
# from CNNs.singleStreams import SingleStreamCNN_FirstThreeLayers
# from CNNs.singleStreams import CalorimeterCNN as SingleStreamCNN
from rocCurveAnalysis import get_predictions_with_mass
from spCNN.spConvDataset import SpConvDataset, get_dataloader
from spCNN.SS3L import CalorimeterCNN
from spCNN.SS3L_3D import CalorimeterCNN as CalorimeterCNN3D
# Import dataset

# Set paths
MAIN_PATH = os.environ.get("ALP_DATA_PATH", "/home/azamer/data/ALP_HDF5")
TEST_PATH = MAIN_PATH + "/preprocessed/test_data_metadata.json"
# PLOT_DIR will be set per model in main() function
PLOT_DIR_BASE = "./output/score_mass_heatmaps"
SPCONV_PATH = MAIN_PATH + "/rawCords"
TEST_PATH = SPCONV_PATH + "/preprocessed/test_data_metadata_spconv.json"
os.makedirs(PLOT_DIR_BASE, exist_ok=True)

# Model definitions
MODEL_CONFIGS = {
    # "MSAL": {
    #     "path": "/code/azamer/calo-ml/analysis/CNN/oldDataModels/MSAL/best_model.pth",
    #     "model_class": MultiStreamCNN,
    #     "name": "Multi-Stream All Layers",
    # },
    #    "MS3L": {
    #        "path": "./output/MS3L/final_model.pth",
    #        "model_class": MultiStreamThreeLayers,
    #        "name": "Multi-Stream 3 Layers",
    #    },
    # "SSAL": {
    #     "path": "./output/SSAL/continued_model.pth",
    #     "model_class": SingleStreamCNN,
    #     "name": "Single-Stream All Layers",
    # },
    "spSS3L_worker": {
    "SpConv_SS3L_continued": {        "path": "/eos/user/a/azamer/calo-ml/analysis/CNN/output/SpConv_SS3L/continued_model.pth",        "model_class": CalorimeterCNN,        "name": "SpConv SS3L Continued Model",    },
        "path": "/eos/user/a/azamer/calo-ml/analysis/CNN/output/SpConv_SS3L/continued_model.pth",
        "model_class": CalorimeterCNN,
        "name": "Single-Stream 3 Layers",
    },
#    "SpConv_SS3L_3D": {
#        "path": "/eos/user/a/azamer/calo-ml/analysis/CNN/output/SpConv_SS3L_3D_3d_fixed_pooling/best_model.pth",
#        "model_class": CalorimeterCNN3D,
#        "name": "3D Sparse Conv Single-Stream 3 Layers",
#    },
}


def load_model(config, device):
    """Load model with specified architecture and weights"""
    grid_size = 64
    # Handle different input shapes for 2D vs 3D models
    if 'SS3L_3D' in config.get('name', ''):
        # 3D models expect (1, 144, 64) - only energy channel
        input_shape = (1, 144, grid_size)
    else:
        # 2D models expect (3, 144, 64) - energy, x, y channels
        input_shape = (3, 144, grid_size)
    
    model = config["model_class"](input_shape=input_shape)
    model.load_state_dict(torch.load(config["path"], map_location=device))
    model.to(device)
    model.eval()
    return model


def analyze_mass_distribution(masses, labels):
    """Analyze and print the distribution of events by mass"""
    print("\n=== Mass Distribution Analysis ===")

    masses_rounded = np.round(masses, 3)

    alp_mask = labels == 1
    photon_mask = labels == 0

    alp_masses = masses_rounded[alp_mask]
    photon_masses = masses_rounded[photon_mask]

    alp_mass_counts = Counter(alp_masses)
    photon_mass_counts = Counter(photon_masses)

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

    print("\nMass statistics:")
    print(f"  Number of events with mass = 0: {np.sum(masses_rounded == 0)}")
    print(f"  Number of events with mass > 0: {np.sum(masses_rounded > 0)}")
    print(f"  Minimum non-zero mass: {masses_rounded[masses_rounded > 0].min():.3f} GeV")
    print(f"  Maximum mass: {masses_rounded.max():.3f} GeV")

    return all_unique_masses, alp_mass_counts, photon_mass_counts


def create_score_mass_heatmap(scores, labels, masses, model_name, save_path):
    """Create 2D histogram of CNN scores vs mass with enhanced contrast"""

    unique_masses, alp_mass_counts, photon_mass_counts = analyze_mass_distribution(masses, labels)

    # Set up the figure
    fig, ax = plt.subplots(figsize=(12, 9))

    mass_min = 0.0
    mass_max = 2.5
    bin_width = 0.01  # 10 MeV bin width

    mass_bins = mass_bins = np.arange(mass_min, mass_max + bin_width, bin_width)  # 11 bins for 0.00 to 0.10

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

    im = ax.imshow(
        total_hist.T,
        origin="lower",
        aspect="auto",
        extent=[mass_min, mass_max, 0.0, 1.0],
        cmap="plasma",  
        interpolation="nearest",
    )

    ax.set_xlim(mass_min, mass_max)
    ax.set_ylim(0.0, 1.0)

    ax.set_xlabel("ALP Mass (GeV)", fontsize=14)
    ax.set_ylabel("CNN Score", fontsize=14)
    ax.set_title(f"{model_name} - Score Distribution by Mass", fontsize=16)

    # Set x-ticks at actual mass values
    mass_ticks = np.arange(0.0, 2.6, 0.25)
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

    fig_log, ax_log = plt.subplots(figsize=(12, 9))

    hist_enhanced = total_hist.copy()

    # Option 2: Apply percentile-based clipping
    vmin = np.percentile(hist_enhanced[hist_enhanced > 0], 5)  # 5th percentile
    vmax = np.percentile(hist_enhanced[hist_enhanced > 0], 95)  # 95th percentile

    # Plot with enhanced log normalization
    im_log = ax_log.imshow(
        hist_enhanced.T + 1,
        origin="lower",
        aspect="auto",
        extent=[mass_min, mass_max, 0.0, 1.0],
        cmap="hot",  
        interpolation="nearest",
        norm=LogNorm(vmin=vmin + 1, vmax=vmax + 1),  
    )

    contour_levels = [10, 50, 100, 500, 1000]  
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

    ax_log.set_xlim(mass_min, mass_max)
    ax_log.set_ylim(0.0, 1.0)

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

    hist_extreme = total_hist.copy()
    hist_extreme = np.power(hist_extreme, 0.5)  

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
    # Load appropriate dataset based on model types
    has_3d_model = any("SS3L_3D" in config.get("name", "") for config in MODEL_CONFIGS.values())
    if has_3d_model:
        # Use 3D dataset for 3D models
        test_path_3d = MAIN_PATH + "/rawCords3D/preprocessed/test_data_metadata_spconv.json"
        test_dataset = SpConvDataset(test_path_3d, max_chunks_in_memory=5)
    else:
        test_dataset = SpConvDataset(TEST_PATH, max_chunks_in_memory=5)
    test_loader = get_dataloader(test_dataset, batch_size=32, num_workers=0, device=device, shuffle=False)

    raw_h5_path = "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/alp_gamma_50_300_GeV_merged_2M_TEST.h5"

    for model_key, config in MODEL_CONFIGS.items():
        print(f"\n{'='*50}")
        print(f"Processing {model_key} - {config['name']}")
        print("=" * 50)

        model = load_model(config, device)

        scores, labels, masses, valid_indices = get_predictions_with_mass(model, test_loader, raw_h5_path, device)

        alp_mask = labels == 1
        photon_mask = labels == 0
        print("\nDataset summary:")
        print(f"  Total events: {len(labels)}")
        print(f"  ALPs: {np.sum(alp_mask)} ({np.sum(alp_mask)/len(labels)*100:.1f}%)")
        print(f"  Photons: {np.sum(photon_mask)} ({np.sum(photon_mask)/len(labels)*100:.1f}%)")

        
        # Apply sigmoid to convert logits to probabilities (0-1 range)
        scores = torch.sigmoid(torch.tensor(scores)).numpy()
        
        # Create model-specific output directory
        model_plot_dir = f"{PLOT_DIR_BASE}_{model_key}"
        os.makedirs(model_plot_dir, exist_ok=True)
        
        print(f"Score range: {scores.min():.4f} to {scores.max():.4f}")
        
        save_path = os.path.join(model_plot_dir, f"{model_key}_score_mass_heatmap.png")
        create_score_mass_heatmap(scores, labels, masses, config["name"], save_path)

    print("\n" + "=" * 50)
    print("All heatmaps generated successfully!")
    print("=" * 50)


if __name__ == "__main__":
    main()
