#!/usr/bin/env python3
"""
Script to add CNN scores to HDF5 files
Loads a trained model, gets predictions on test data, and adds scores as a new field
"""

import torch
import numpy as np
import h5py
import os
import argparse
from torch.utils.data import DataLoader
from spCNN.spConvDataset import SpConvDataset as ChunkedPreprocessedDataset, get_dataloader
from spCNN.SS3L import CalorimeterCNN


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
    # Formula: flattened_features = output_channels * height * width
    # For SpConv SS3L: typically 128 output channels after conv layers
    if expected_flattened_features == 18432:  # 128 * 18 * 8
        grid_size = 64
        print(f"  Detected grid_size: {grid_size} (standard)")
    elif expected_flattened_features == 8192:  # 128 * 8 * 8
        grid_size = 32
        print(f"  Detected grid_size: {grid_size} (compact)")
    else:
        print(f"  Unknown flattened features: {expected_flattened_features}")
        # Try grid_size 64 as default, might fail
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
        return model
    except RuntimeError as e:
        print(f"❌ Failed to load model: {e}")
        return None


def get_cnn_predictions(model, test_loader, device):
    """
    Get CNN predictions for all test data
    Returns: predictions array matching the order of the original HDF5 file
    """
    model.eval()
    all_predictions = []

    print("Getting CNN predictions...")
    with torch.no_grad():
        for i, batch_data in enumerate(test_loader):
            # Handle different batch formats
            if len(batch_data) == 3:  # (data, labels, masses)
                data, labels, masses = batch_data
            else:  # (data, labels)
                data, labels = batch_data

            if hasattr(data, "batch_size"):
                batch_size = data.batch_size
            else:
                batch_size = data.shape[0]
                data = data.to(device)

            # Get model outputs
            outputs = model(data)
            if isinstance(outputs, tuple):  # Multi-task model
                classification_outputs, mass_outputs = outputs
                outputs = classification_outputs

            # Convert to probabilities (sigmoid for binary classification)
            probabilities = torch.sigmoid(outputs)
            batch_predictions = probabilities.cpu().numpy().flatten()

            all_predictions.extend(batch_predictions)

            if i % 50 == 0:
                print(f"  Processed {i}/{len(test_loader)} batches")

    predictions = np.array(all_predictions)
    print(f"Generated {len(predictions)} predictions")
    return predictions


def add_scores_to_hdf5(input_h5_path, output_h5_path, cnn_scores, field_name="cnn_score"):
    """
    Add CNN scores as a new field to the HDF5 file
    """
    print(f"Adding CNN scores to HDF5 file...")
    print(f"  Input: {input_h5_path}")
    print(f"  Output: {output_h5_path}")
    print(f"  Field name: {field_name}")

    with h5py.File(input_h5_path, "r") as input_file:
        with h5py.File(output_h5_path, "w") as output_file:
            # Copy all existing datasets
            for key in input_file.keys():
                print(f"  Copying dataset: {key}")
                input_file.copy(key, output_file)

            # Get the jets dataset to add the new field
            jets_data = input_file["jets"][:]
            n_events = len(jets_data)

            print(f"  Found {n_events} events in original file")
            print(f"  CNN scores array length: {len(cnn_scores)}")

            if len(cnn_scores) != n_events:
                print(f"⚠️  Warning: Mismatch between events ({n_events}) and predictions ({len(cnn_scores)})")
                # Truncate or pad as needed
                if len(cnn_scores) > n_events:
                    cnn_scores = cnn_scores[:n_events]
                    print(f"  Truncated predictions to {len(cnn_scores)}")
                else:
                    # Pad with NaN for missing predictions
                    padding = np.full(n_events - len(cnn_scores), np.nan)
                    cnn_scores = np.concatenate([cnn_scores, padding])
                    print(f"  Padded predictions with NaN to {len(cnn_scores)}")

            # Remove the old jets dataset and create new one with CNN scores
            del output_file["jets"]

            # Create new dtype with the additional CNN score field
            original_dtype = jets_data.dtype
            new_dtype = original_dtype.descr + [(field_name, '<f8')]  # Add float64 field

            # Create new array with the additional field
            new_jets_data = np.empty(n_events, dtype=new_dtype)

            # Copy all original fields
            for field_name_orig in original_dtype.names:
                new_jets_data[field_name_orig] = jets_data[field_name_orig]

            # Add CNN scores
            new_jets_data[field_name] = cnn_scores

            # Create new dataset
            output_file.create_dataset("jets", data=new_jets_data)

            print(f"✅ Added '{field_name}' field to jets dataset")
            print(f"  CNN score range: [{cnn_scores.min():.4f}, {cnn_scores.max():.4f}]")


def main():
    parser = argparse.ArgumentParser(description="Add CNN scores to HDF5 test file")
    parser.add_argument("--model-path", required=True, help="Path to trained model (.pth file)")
    parser.add_argument("--test-data", required=True, help="Path to test data metadata JSON")
    parser.add_argument("--input-h5", required=True, help="Input HDF5 file path")
    parser.add_argument("--output-h5", required=True, help="Output HDF5 file path")
    parser.add_argument("--field-name", default="cnn_score", help="Name for CNN score field")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for prediction")

    args = parser.parse_args()

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model with auto-detection
    print("Loading model...")
    model = load_model_auto_detect(args.model_path, device)
    if model is None:
        print("Failed to load model. Exiting.")
        return

    # Load test dataset
    print("Loading test dataset...")
    test_dataset = ChunkedPreprocessedDataset(args.test_data, max_chunks_in_memory=5)
    test_loader = get_dataloader(test_dataset, batch_size=args.batch_size,
                                num_workers=0, shuffle=False, device=device)

    # Get predictions
    cnn_scores = get_cnn_predictions(model, test_loader, device)

    # Add scores to HDF5
    add_scores_to_hdf5(args.input_h5, args.output_h5, cnn_scores, args.field_name)

    print("✅ Process completed successfully!")
    print(f"Enhanced HDF5 file saved to: {args.output_h5}")


if __name__ == "__main__":
    main()