import torch
import numpy as np
import matplotlib.pyplot as plt
import h5py
from torch.utils.data import DataLoader
import os
import argparse
from ChunkedPreprocessedDataset import ChunkedPreprocessedDataset

# Import model architectures
from CNNs.multiStreamCNN import CalorimeterCNN as MultiStreamCNN
from CNNs.multiS3Layers import CalorimeterCNN as MultiStreamThreeLayers
from CNNs.singleStreams import CalorimeterCNN as SingleStreamCNN
from CNNs.singleStreams import SingleStreamCNN_FirstThreeLayers


# Path constants
TEST_PATH = "/data/azamer/ALP_HDF5/preprocessed/test_data_metadata.json"
RAW_H5_PATH = "/data/azamer/ALP_HDF5/single_photon_alp_gnn_TEST.h5"
OUTPUT_DIR = "heatmap_output"
MODEL_PATHS = {
    "MSAL": "./MSAL/best_model.pth",
    "MS3L": "./MS3L/best_model.pth",
    "SSAL": "./SSAL/best_model.pth",
    "SS3L": "./SS3L/best_model.pth",
}


def load_model(model_name, device):
    """Load the specified model architecture and weights"""
    if model_name == "MSAL":
        model = MultiStreamCNN(input_shape=(6, 32, 32))
        model_path = MODEL_PATHS["MSAL"]
    elif model_name == "MS3L":
        model = MultiStreamThreeLayers(input_shape=(6, 32, 32))
        model_path = MODEL_PATHS["MS3L"]
    elif model_name == "SSAL":
        model = SingleStreamCNN(input_shape=(6, 32, 32))
        model_path = MODEL_PATHS["SSAL"]
    elif model_name == "SS3L":
        model = SingleStreamCNN_FirstThreeLayers(input_shape=(6, 32, 32))
        model_path = MODEL_PATHS["SS3L"]
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    print(f"Loading model from {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def get_predictions_with_mass(model, test_loader, raw_h5_path, device):
    """Get model predictions along with mass information"""
    model.eval()
    all_preds = []
    all_labels = []
    all_indices = []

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
        mass_data = h5_file["jets"]["particle_mass"][:]

        # Check if indices are within range
        max_idx = len(mass_data) - 1
        valid_indices = [idx for idx in all_indices if idx <= max_idx]

        if len(valid_indices) < len(all_indices):
            print(f"Warning: {len(all_indices) - len(valid_indices)} indices out of range")
            all_preds = all_preds[: len(valid_indices)]
            all_labels = all_labels[: len(valid_indices)]

        masses = mass_data[valid_indices]

    return all_preds, all_labels, masses


def plot_score_vs_mass_heatmap(model_name, device, test_loader, raw_h5_path, save_path=None):
    """
    Create a heatmap visualization of CNN scores vs ALP mass

    Args:
        model_name: Name of the model to visualize (MSAL, MS3L, SSAL, SS3L)
        device: Computation device
        test_loader: DataLoader for test dataset
        raw_h5_path: Path to raw HDF5 file
        save_path: Path to save the plot (optional)
    """
    # Load the appropriate model
    model = load_model(model_name, device)

    # Get predictions with masses
    predictions, labels, masses = get_predictions_with_mass(model, test_loader, raw_h5_path, device)

    # Filter for only ALP events (signal)
    alp_mask = labels == 1
    alp_scores = predictions[alp_mask]
    alp_masses = masses[alp_mask]

    # Get mass range and unique mass points for plotting
    min_mass = np.min(alp_masses)
    max_mass = np.max(alp_masses)
    unique_masses = np.unique(alp_masses)

    print(f"Creating heatmap with {len(alp_masses)} ALP events")
    print(f"Mass range: {min_mass:.3f} to {max_mass:.3f} GeV")
    print(f"Unique mass points: {unique_masses}")

    # Set plot range with slight padding
    plot_min_mass = 0
    plot_max_mass = max_mass * 1.05

    # Create 2D histogram/heatmap
    plt.figure(figsize=(12, 10))

    # Use hexbin with appropriate gridsize for discrete mass points
    plt.hexbin(
        alp_masses,
        alp_scores,
        gridsize=[len(unique_masses) * 2, 100],  # More bins in y direction, specific to mass points in x
        cmap="viridis",
        bins="log",  # Use log scale for color mapping
        mincnt=1,  # Minimum count to display
        extent=[plot_min_mass, plot_max_mass, 0, 1.0],  # Set display ranges based on data
    )

    # Add a colorbar
    plt.colorbar(label="Event Count (log scale)")

    plt.xlabel("ALP Mass [GeV]", fontsize=14)
    plt.ylabel("CNN Score", fontsize=14)
    plt.title(f"{model_name} Model: CNN Score vs ALP Mass", fontsize=16)
    plt.xlim(plot_min_mass, plot_max_mass)
    plt.ylim(0, 1.0)
    plt.grid(alpha=0.3)

    # Add ticks at each unique mass point for better readability
    plt.xticks(unique_masses)

    plt.tight_layout()

    # Save if a path is provided
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Plot saved to {save_path}")

    return plt.gcf()


def main():
    """Main function to run the heatmap visualization"""
    parser = argparse.ArgumentParser(description="Generate CNN Score vs ALP Mass heatmap")
    parser.add_argument(
        "--model",
        type=str,
        choices=["MSAL", "MS3L", "SSAL", "SS3L"],
        required=True,
        help="Model architecture to visualize",
    )
    parser.add_argument("--test-path", type=str, default=TEST_PATH, help="Path to test data metadata")
    parser.add_argument("--raw-h5", type=str, default=RAW_H5_PATH, help="Path to raw HDF5 file")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR, help="Directory to save output")

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load test dataset
    print(f"Loading test dataset from {args.test_path}")
    test_dataset = ChunkedPreprocessedDataset(args.test_path, max_chunks_in_memory=5)
    test_loader = DataLoader(test_dataset, batch_size=32, num_workers=1, pin_memory=(device == "cuda"), drop_last=False)

    # Create save path
    save_path = os.path.join(args.output_dir, f"{args.model}_score_vs_mass_heatmap.png")

    # Generate and save the heatmap
    plot_score_vs_mass_heatmap(args.model, device, test_loader, args.raw_h5, save_path)

    print("Heatmap generation complete!")


if __name__ == "__main__":
    main()
