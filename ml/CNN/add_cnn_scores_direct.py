#!/usr/bin/env python3
"""
Script to add CNN scores directly to HDF5 files by processing events on-the-fly
Uses preprocessing methods to convert HDF5 events to tensor format for inference
"""

import torch
import numpy as np
import h5py
import os
import argparse
from spCNN.SS3L import CalorimeterCNN
from preprocess import create_spconv_2d_data, create_spconv_3d_data  # Import preprocessing functions


def load_model_auto_detect(model_path, device):
    """
    Load model with automatic architecture detection from checkpoint
    """
    print(f"Loading checkpoint to detect architecture...")
    checkpoint = torch.load(model_path, map_location="cpu")

    # Detect input channels from first layer weight
    first_layer_weight = checkpoint["sparse_conv1.0.weight"]
    input_channels = first_layer_weight.shape[-1]

    # Detect flattened features from shared_fc layer
    shared_fc_weight = checkpoint["shared_fc.0.weight"]
    expected_flattened_features = shared_fc_weight.shape[1]

    print(f"Detected architecture:")
    print(f"  Input channels: {input_channels}")
    print(f"  Expected flattened features: {expected_flattened_features}")

    # Try to determine grid size from flattened features
    if expected_flattened_features == 18432:  # 128 * 18 * 8
        grid_size = 64
        print(f"  Detected grid_size: {grid_size} (standard)")
    elif expected_flattened_features == 8192:  # 128 * 8 * 8
        grid_size = 32
        print(f"  Detected grid_size: {grid_size} (compact)")
    else:
        print(f"  Unknown flattened features: {expected_flattened_features}")
        grid_size = 64
        print(f"  Using default grid_size: {grid_size} (may not work)")

    # Initialize model with detected parameters
    input_shape = (input_channels, 144, grid_size)
    model = CalorimeterCNN(input_shape=input_shape)
    model.to(device)

    # Load the weights
    try:
        model.load_state_dict(checkpoint)
        model.eval()
        print(f"✅ Model loaded successfully from {model_path}")
        return model, input_channels, grid_size
    except RuntimeError as e:
        print(f"❌ Failed to load model: {e}")
        return None, None, None


def preprocess_event(consts_event, normalization="cluster", n_layers=3, grid_size=64, format_type="2d"):
    """
    Preprocess a single event from HDF5 format to tensor format
    Uses the same preprocessing logic as the training data
    """
    # Extract cell data
    x = consts_event["cell_x"]
    y = consts_event["cell_y"]
    layer = consts_event["cell_l"]

    # Get energy values based on normalization
    if normalization == "cluster":
        e = consts_event["cell_e_div_cluster_e"]
    elif normalization == "max_cell":
        e = consts_event["cell_e_div_max_e_cell_e"]
    else:  # raw
        e = consts_event["cell_e"]

    # Filter valid entries (non-zero energy)
    valid_mask = e > 0
    if not np.any(valid_mask):
        # Return empty tensors for events with no energy
        if format_type == "3d":
            return torch.zeros((0, 1)), torch.zeros((0, 3)), 0  # 3D: (energy), (x,y,layer)
        else:
            return torch.zeros((0, n_layers)), torch.zeros((0, 2)), 0  # 2D: (layer_energies), (x,y)

    e_valid = e[valid_mask]
    x_valid = x[valid_mask]
    y_valid = y[valid_mask]
    l_valid = layer[valid_mask]

    # Use preprocessing functions from preprocess.py with correct signatures
    if format_type == "3d":
        features, indices, num_points = create_spconv_3d_data(x_valid, y_valid, e_valid, l_valid, n_layers)
    else:
        features, indices, num_points = create_spconv_2d_data(x_valid, y_valid, e_valid, l_valid, n_layers)

    return features, indices, num_points


def create_sparse_tensor(features, indices, spatial_shape, device):
    """
    Create sparse tensor for model input
    """
    import spconv.pytorch as spconv

    if len(features) == 0:
        # Handle empty events
        batch_indices = torch.zeros((0, 1), dtype=torch.int32)
        spatial_indices = torch.zeros((0, len(spatial_shape)), dtype=torch.int32)
        indices_with_batch = torch.cat([batch_indices, spatial_indices], dim=1)

        sparse_tensor = spconv.SparseConvTensor(
            features=torch.zeros((0, features.shape[1] if len(features.shape) > 1 else 1), dtype=torch.float32).to(device),
            indices=indices_with_batch.to(device),
            spatial_shape=spatial_shape,
            batch_size=1
        )
        return sparse_tensor

    # Add batch dimension (always 0 for single event)
    batch_indices = torch.zeros((len(features), 1), dtype=torch.int32)

    if indices.shape[1] == 2:  # 2D format
        indices_with_batch = torch.cat([batch_indices, indices], dim=1)
    else:  # 3D format
        indices_with_batch = torch.cat([batch_indices, indices], dim=1)

    sparse_tensor = spconv.SparseConvTensor(
        features=features.to(device),
        indices=indices_with_batch.to(device),
        spatial_shape=spatial_shape,
        batch_size=1
    )

    return sparse_tensor


def process_h5_file_with_cnn(input_h5_path, output_h5_path, model, model_config, device, field_name="cnn_score"):
    """
    Process HDF5 file event by event, adding CNN scores
    """
    input_channels, grid_size = model_config
    n_layers = input_channels  # Assume n_layers = input_channels for now

    print(f"Processing HDF5 file with CNN scores...")
    print(f"  Input: {input_h5_path}")
    print(f"  Output: {output_h5_path}")
    print(f"  Model config: {input_channels} channels, grid_size {grid_size}")

    with h5py.File(input_h5_path, "r") as input_file:
        # Load all data
        consts_data = input_file["consts"][:]
        jets_data = input_file["jets"][:]
        n_events = len(jets_data)

        print(f"Found {n_events} events to process")

        # Determine spatial shape
        if input_channels == 3:  # 2D format
            spatial_shape = [144, grid_size]
            format_type = "2d"
        else:  # Assume 3D format for other cases
            spatial_shape = [144, grid_size, n_layers]
            format_type = "3d"

        # Process events and collect CNN scores
        cnn_scores = []

        print("Processing events...")
        for event_idx in range(n_events):
            # Get event data
            consts_event = consts_data[event_idx]

            # Preprocess event to tensor format
            features, indices, num_points = preprocess_event(
                consts_event,
                normalization="cluster",  # Use same normalization as training
                n_layers=n_layers,
                grid_size=grid_size,
                format_type=format_type
            )

            if num_points == 0:
                # Empty event, assign default score
                cnn_scores.append(0.0)
            else:
                # Create sparse tensor
                sparse_tensor = create_sparse_tensor(features, indices, spatial_shape, device)

                # Get CNN prediction
                with torch.no_grad():
                    outputs = model(sparse_tensor)
                    if isinstance(outputs, tuple):  # Multi-task model
                        classification_outputs, mass_outputs = outputs
                        outputs = classification_outputs

                    # Convert to probability
                    probability = torch.sigmoid(outputs).cpu().item()
                    cnn_scores.append(probability)

            # Progress update
            if event_idx % 1000 == 0:
                print(f"  Processed {event_idx}/{n_events} events")

        cnn_scores = np.array(cnn_scores)
        print(f"Generated {len(cnn_scores)} CNN scores")
        print(f"Score range: [{cnn_scores.min():.4f}, {cnn_scores.max():.4f}]")

        # Create output file with CNN scores
        with h5py.File(output_h5_path, "w") as output_file:
            # Copy consts dataset
            output_file.create_dataset("consts", data=consts_data)

            # Create new jets dataset with CNN scores
            original_dtype = jets_data.dtype
            new_dtype = original_dtype.descr + [(field_name, '<f8')]  # Add float64 field

            new_jets_data = np.empty(n_events, dtype=new_dtype)

            # Copy all original fields
            for field_name_orig in original_dtype.names:
                new_jets_data[field_name_orig] = jets_data[field_name_orig]

            # Add CNN scores
            new_jets_data[field_name] = cnn_scores

            # Create new dataset
            output_file.create_dataset("jets", data=new_jets_data)

            print(f"✅ Added '{field_name}' field to jets dataset")


def main():
    parser = argparse.ArgumentParser(description="Add CNN scores to HDF5 file by direct event processing")
    parser.add_argument("--model-path", required=True, help="Path to trained model (.pth file)")
    parser.add_argument("--input-h5", required=True, help="Input HDF5 file path")
    parser.add_argument("--output-h5", required=True, help="Output HDF5 file path")
    parser.add_argument("--field-name", default="cnn_score", help="Name for CNN score field")

    args = parser.parse_args()

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model with auto-detection
    print("Loading model...")
    model, input_channels, grid_size = load_model_auto_detect(args.model_path, device)
    if model is None:
        print("Failed to load model. Exiting.")
        return

    # Process HDF5 file
    model_config = (input_channels, grid_size)
    process_h5_file_with_cnn(args.input_h5, args.output_h5, model, model_config, device, args.field_name)

    print("✅ Process completed successfully!")
    print(f"Enhanced HDF5 file saved to: {args.output_h5}")


if __name__ == "__main__":
    main()