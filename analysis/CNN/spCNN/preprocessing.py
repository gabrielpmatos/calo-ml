# hdf5_to_spconv_preprocess.py
# Direct HDF5 to SpConv preprocessing for 3-layer calorimeter data with 5 features per voxel

import h5py
import numpy as np
import torch
import time
import os
import argparse
import json


def calculate_coordinate_ranges(h5file, n_events, batch_size, normalization, verbose=True):
    """
    Calculate global x, y coordinate ranges from the dataset using cell_x and cell_y
    (NOT the barycenter versions - we use cell_x/cell_y for spatial binning)
    """
    consts = h5file["consts"]
    n_batches = (n_events + batch_size - 1) // batch_size

    x_min, x_max = float("inf"), float("-inf")
    y_min, y_max = float("inf"), float("-inf")

    batch_times = []

    for batch_idx in range(n_batches):
        batch_start_time = time.time()

        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, n_events)

        # Get batch of events
        batch_consts = consts[start_idx:end_idx]

        for event_idx in range(len(batch_consts)):
            # Get energy values based on normalization (same as original)
            if normalization == "cluster":
                e_values = batch_consts[event_idx]["cell_e_div_cluster_e"]
            elif normalization == "max_cell":
                e_values = batch_consts[event_idx]["cell_e_div_max_e_cell_e"]
            else:  # default to raw
                e_values = batch_consts[event_idx]["cell_e"]

            # Get coordinates - NOTE: Using cell_x and cell_y (not barycenter versions)
            x_values = batch_consts[event_idx]["cell_x"]
            y_values = batch_consts[event_idx]["cell_y"]

            # Identify cells with non-zero energy
            valid_mask = e_values > 0

            # Update coordinate ranges
            x_valid = x_values[valid_mask]
            y_valid = y_values[valid_mask]

            if len(x_valid) > 0:
                x_min = min(x_min, np.min(x_valid))
                x_max = max(x_max, np.max(x_valid))

            if len(y_valid) > 0:
                y_min = min(y_min, np.min(y_valid))
                y_max = max(y_max, np.max(y_valid))

        # Calculate timing and ETA for coordinate range calculation
        batch_end_time = time.time()
        batch_duration = batch_end_time - batch_start_time
        batch_times.append(batch_duration)

        # Progress update with ETA (same style as original)
        if verbose and (batch_idx + 1) % 10 == 0 and batch_idx > 0:
            # Calculate ETA based on recent batches
            recent_times = batch_times[-10:]
            avg_time_per_batch = sum(recent_times) / len(recent_times)
            remaining_batches = n_batches - (batch_idx + 1)
            eta_seconds = avg_time_per_batch * remaining_batches

            # Format time as hours:minutes:seconds
            eta_hours, remainder = divmod(eta_seconds, 3600)
            eta_minutes, eta_seconds = divmod(remainder, 60)
            eta_str = f"{int(eta_hours):02d}:{int(eta_minutes):02d}:{int(eta_seconds):02d}"

            # Calculate progress percentage
            progress_pct = ((batch_idx + 1) / n_batches) * 100

            print(
                f"  Processed {batch_idx+1}/{n_batches} batches for coordinate ranges "
                f"({progress_pct:.1f}%) | ETA: {eta_str}"
            )

    if verbose:
        print(f"Coordinate ranges: x=[{x_min:.2f}, {x_max:.2f}], y=[{y_min:.2f}, {y_max:.2f}]")

    return x_min, x_max, y_min, y_max


def create_spconv_data_vectorized(x, y, e, layer, x_sub_barycenter, y_sub_barycenter, 
                                 x_bins, y_bins, grid_size, normalization):
    """
    Vectorized SpConv data creation with 5 features per voxel
    
    Features per voxel (5 total):
    1. energy (normalized)
    2. cell_x_sub_barycenter 
    3. cell_y_sub_barycenter
    4. cell_x (raw)
    5. cell_y (raw)
    
    Spatial coordinates for 3D convolution: [layer, x_grid_idx, y_grid_idx]
    Uses cell_x and cell_y for spatial binning (layers 0,1,2 only for SS3L)
    """
    # Filter cells with non-zero energy
    valid = e > 0
    x_valid = x[valid]
    y_valid = y[valid]
    e_valid = e[valid]
    l_valid = layer[valid].astype(int)
    x_sub_barycenter_valid = x_sub_barycenter[valid]
    y_sub_barycenter_valid = y_sub_barycenter[valid]
    
    # Only keep first 3 layers (SS3L)
    layer_mask = (l_valid >= 1) & (l_valid <= 3)  # layers 1,2,3 -> indices 0,1,2
    if not np.any(layer_mask):
        # No valid cells in first 3 layers, return empty
        empty_features = torch.zeros((0, 5), dtype=torch.float32)
        empty_indices = torch.zeros((0, 3), dtype=torch.int32)
        return empty_features, empty_indices, 0
    
    # Apply layer mask
    x_valid = x_valid[layer_mask]
    y_valid = y_valid[layer_mask] 
    e_valid = e_valid[layer_mask]
    l_valid = l_valid[layer_mask]
    x_sub_barycenter_valid = x_sub_barycenter_valid[layer_mask]
    y_sub_barycenter_valid = y_sub_barycenter_valid[layer_mask]
    
    if len(e_valid) == 0:
        # No valid cells after filtering
        empty_features = torch.zeros((0, 5), dtype=torch.float32)
        empty_indices = torch.zeros((0, 3), dtype=torch.int32)
        return empty_features, empty_indices, 0

    # Digitize coordinates using cell_x and cell_y (same as original)
    x_idx = np.clip(np.digitize(x_valid, x_bins) - 1, 0, grid_size - 1)
    y_idx = np.clip(np.digitize(y_valid, y_bins) - 1, 0, grid_size - 1)
    l_idx = np.clip(l_valid - 1, 0, 2)  # layers 1,2,3 -> indices 0,1,2

    # Create SpConv indices: [layer, x, y] (batch index added later during batching)
    indices = torch.IntTensor(np.vstack([l_idx, x_idx, y_idx])).T  # Shape: [N, 3]
    
    features = torch.FloatTensor(np.vstack([
        e_valid,                
        x_sub_barycenter_valid, 
        y_sub_barycenter_valid,     
    ]).T)  # Shape: [N, 5]
    
    num_points = features.shape[0]
    
    return features, indices, num_points


def preprocess_spconv_dataset(
    input_h5_path,
    output_pt_path, 
    normalization="cluster",
    grid_size=64,
    batch_size=100,
    max_events=None,
    chunk_size=10000,
    verbose=True,
):
    """
    Preprocess HDF5 dataset and save as SpConv tensors in chunks
    
    Args:
        input_h5_path: Path to input HDF5 file
        output_pt_path: Path to output PT file
        normalization: Normalization method ('cluster', 'max_cell', 'raw')
        grid_size: Size of grid for each dimension (64)
        batch_size: Batch size for processing
        max_events: Maximum number of events to process (None for all)
        chunk_size: Number of events per saved chunk file
        verbose: Whether to print progress
    """
    start_time = time.time()

    if verbose:
        print(f"Preprocessing {input_h5_path} to SpConv format at {output_pt_path}")

    # Create output directory if needed
    output_dir = os.path.dirname(output_pt_path)
    os.makedirs(output_dir, exist_ok=True)

    # Extract base name for chunk files
    base_name = os.path.splitext(os.path.basename(output_pt_path))[0]

    # Open HDF5 file
    with h5py.File(input_h5_path, "r") as h5_file:
        n_events = len(h5_file["jets"])

        if max_events is not None:
            n_events = min(n_events, max_events)
            if verbose:
                print(f"Processing {n_events} events (limited by max_events)")
        else:
            if verbose:
                print(f"Processing all {n_events} events")

        # Calculate how many chunks we'll need
        n_chunks = (n_events + chunk_size - 1) // chunk_size
        if verbose:
            print(f"Data will be saved in {n_chunks} chunks of up to {chunk_size} events each")

        # Get truth labels
        labels = h5_file["jets"]["truth_label"][:n_events]

        # Calculate coordinate ranges
        if verbose:
            print("Calculating coordinate ranges...")

        x_min, x_max, y_min, y_max = calculate_coordinate_ranges(h5_file, n_events, batch_size, normalization, verbose)

        # Create bins once
        x_bins = np.linspace(x_min, x_max, grid_size + 1)
        y_bins = np.linspace(y_min, y_max, grid_size + 1)

        # Process events in batches, saving in chunks
        process_start_time = time.time()
        batch_times = []

        current_chunk_features = []
        current_chunk_indices = []
        current_chunk_labels = []
        current_chunk_point_counts = []
        chunk_idx = 0

        for batch_idx, batch_start in enumerate(range(0, n_events, batch_size)):
            batch_start_time = time.time()

            batch_end = min(batch_start + batch_size, n_events)

            try:
                # Load batch of events
                consts_batch = h5_file["consts"][batch_start:batch_end]

                # Process each event
                for i in range(len(consts_batch)):
                    # Get all required fields
                    x = consts_batch[i]["cell_x"]
                    y = consts_batch[i]["cell_y"]
                    x_sub_barycenter = consts_batch[i]["cell_x_sub_barycenter"]
                    y_sub_barycenter = consts_batch[i]["cell_y_sub_barycenter"]
                    layer = consts_batch[i]["cell_l"]

                    # Get energy values based on normalization
                    if normalization == "cluster":
                        e = consts_batch[i]["cell_e_div_cluster_e"]
                    elif normalization == "max_cell":
                        e = consts_batch[i]["cell_e_div_max_e_cell_e"]
                    else:  # default to raw
                        e = consts_batch[i]["cell_e"]

                    # Create SpConv data
                    features, indices, num_points = create_spconv_data_vectorized(
                        x, y, e, layer, x_sub_barycenter, y_sub_barycenter, 
                        x_bins, y_bins, grid_size, normalization
                    )

                    # Add to current chunk
                    current_chunk_features.append(features)
                    current_chunk_indices.append(indices)
                    current_chunk_labels.append(labels[batch_start + i])
                    current_chunk_point_counts.append(num_points)

                    # Save chunk if it's full or we're at the end
                    if len(current_chunk_features) >= chunk_size or (batch_start + i + 1) == n_events:
                        chunk_file = f"{output_dir}/{base_name}_chunk{chunk_idx}_spconv.pt"
                        if verbose:
                            print(f"  Saving chunk {chunk_idx} with {len(current_chunk_features)} events to {chunk_file}")

                        # Calculate chunk statistics
                        total_points = sum(current_chunk_point_counts)
                        empty_events = sum(1 for count in current_chunk_point_counts if count == 0)

                        # Save SpConv chunk
                        torch.save(
                            {
                                "features": current_chunk_features,  # List of [N_i, 5] tensors
                                "indices": current_chunk_indices,    # List of [N_i, 3] tensors
                                "labels": torch.tensor(current_chunk_labels, dtype=torch.float32),
                                "point_counts": current_chunk_point_counts,
                                "spatial_shape": (3, grid_size, grid_size),  # SS3L: 3 layers
                                "n_events": len(current_chunk_features),
                                "total_points": total_points,
                                "empty_events": empty_events,
                                "chunk_idx": chunk_idx,
                                "x_min": x_min,
                                "x_max": x_max,
                                "y_min": y_min,
                                "y_max": y_max,
                                "normalization": normalization,
                                "grid_size": grid_size,
                                "is_spconv": True,  # Flag to identify SpConv format
                            },
                            chunk_file,
                        )

                        # Clear chunk data to free memory
                        current_chunk_features = []
                        current_chunk_indices = []
                        current_chunk_labels = []
                        current_chunk_point_counts = []
                        chunk_idx += 1

                # Calculate timing and ETA (same style as original)
                batch_end_time = time.time()
                batch_duration = batch_end_time - batch_start_time
                batch_times.append(batch_duration)

                # Only start ETA estimates after a few batches
                if verbose and (batch_idx % 10 == 0 or batch_idx == 0) and batch_idx > 0:
                    # Calculate ETA based on recent batches (use last 50 batches max)
                    recent_times = batch_times[-50:]
                    avg_time_per_batch = sum(recent_times) / len(recent_times)
                    remaining_batches = (n_events - batch_end) // batch_size + 1
                    eta_seconds = avg_time_per_batch * remaining_batches

                    # Format time as hours:minutes:seconds
                    eta_hours, remainder = divmod(eta_seconds, 3600)
                    eta_minutes, eta_seconds = divmod(remainder, 60)
                    eta_str = f"{int(eta_hours):02d}:{int(eta_minutes):02d}:{int(eta_seconds):02d}"

                    # Calculate progress percentage
                    progress_pct = (batch_end / n_events) * 100

                    print(
                        f"  Processing events {batch_start} to {batch_end} of {n_events} "
                        f"({progress_pct:.1f}%) | "
                        f"Batch time: {batch_duration:.3f}s | "
                        f"ETA: {eta_str}"
                    )

            except Exception as e:
                print(f"Error processing batch {batch_idx} (events {batch_start}-{batch_end}): {e}")
                print("Skipping to next batch...")
                continue

        process_time = time.time() - process_start_time

        # Create metadata file with chunk information (same style as original)
        metadata_file = f"{output_dir}/{base_name}_metadata_spconv.json"
        metadata = {
            "n_events": n_events,
            "n_chunks": chunk_idx,
            "chunk_size": chunk_size,
            "spatial_shape": [3, grid_size, grid_size],  # SS3L: 3 layers
            "x_min": float(x_min),
            "x_max": float(x_max),
            "y_min": float(y_min),
            "y_max": float(y_max),
            "normalization": normalization,
            "grid_size": grid_size,
            "chunk_files": [f"{base_name}_chunk{i}_spconv.pt" for i in range(chunk_idx)],
            "format": "spconv",
            "features_per_voxel": 3,
            "feature_names": ["energy", "x_sub_barycenter", "y_sub_barycenter"],
        }

        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)

        total_time = time.time() - start_time

        # Format total time (same style as original)
        total_hours, remainder = divmod(total_time, 3600)
        total_minutes, total_seconds = divmod(remainder, 60)
        total_time_str = f"{int(total_hours):02d}:{int(total_minutes):02d}:{int(total_seconds):02d}"

        if verbose:
            print(f"Processed {n_events} events into {chunk_idx} SpConv chunks")
            print(f"Processing time: {process_time:.2f}s ({process_time/n_events:.4f}s per event)")
            print(f"Total elapsed time: {total_time_str}")
            print(f"Metadata saved to {metadata_file}")

        return {
            "n_events": n_events,
            "n_chunks": chunk_idx,
            "process_time": process_time,
            "total_time": total_time,
            "metadata_file": metadata_file,
        }


def main():
    parser = argparse.ArgumentParser(description="Preprocess HDF5 datasets directly to SpConv format for faster loading")
    parser.add_argument(
        "--train",
        dest="train_path",
        default="/data/azamer/ALP_HDF5/single_photon_alp_gnn_TRAIN.h5",
        help="Path to training HDF5 file",
    )
    parser.add_argument(
        "--val",
        dest="val_path",
        default="/data/azamer/ALP_HDF5/single_photon_alp_gnn_VAL.h5",
        help="Path to validation HDF5 file",
    )
    parser.add_argument(
        "--test",
        dest="test_path",
        default="/data/azamer/ALP_HDF5/single_photon_alp_gnn_TEST.h5",
        help="Path to test HDF5 file",
    )
    parser.add_argument(
        "--out-dir",
        dest="out_dir",
        default="/data/azamer/ALP_HDF5/spconv_preprocessed",
        help="Output directory for preprocessed SpConv files",
    )
    parser.add_argument("--grid-size", dest="grid_size", type=int, default=64, help="Grid size for calorimeter data")
    parser.add_argument(
        "--norm",
        dest="normalization",
        default="cluster",
        choices=["cluster", "max_cell", "raw"],
        help="Energy normalization method",
    )
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=100, help="Batch size for processing")
    parser.add_argument(
        "--chunk-size", dest="chunk_size", type=int, default=10000, help="Number of events per chunk file"
    )
    parser.add_argument(
        "--test-only", action="store_true", help="Only preprocess test data (smaller) for speed testing"
    )
    parser.add_argument(
        "--max-events",
        dest="max_events",
        type=int,
        default=None,
        help="Maximum number of events to process per file (for testing)",
    )

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)

    # If testing with a small subset
    if args.max_events is not None and args.max_events > 0:
        print(f"=== TEST MODE: Processing only {args.max_events} events per file ===")

    # Process files based on arguments
    if args.test_only:
        # Only preprocess test data for speed testing
        test_out_path = os.path.join(args.out_dir, "test_data_spconv")
        preprocess_spconv_dataset(
            args.test_path,
            test_out_path,
            normalization=args.normalization,
            grid_size=args.grid_size,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            max_events=args.max_events,
        )
    else:
        # Process all datasets in order of expected size (largest first) - same style as original
        print("=== Processing datasets in order of size (largest first) ===")

        # Process training data (largest)
        train_out_path = os.path.join(args.out_dir, "train_data_spconv")
        print("\n=== STEP 1/3: Processing training data (largest) ===")
        try:
            preprocess_spconv_dataset(
                args.train_path,
                train_out_path,
                normalization=args.normalization,
                grid_size=args.grid_size,
                batch_size=args.batch_size,
                chunk_size=args.chunk_size,
                max_events=args.max_events,
            )
        except Exception as e:
            print(f"Error processing training data: {e}")
            print("Continuing with validation data...")

        # Process validation data
        val_out_path = os.path.join(args.out_dir, "val_data_spconv")
        print("\n=== STEP 2/3: Processing validation data ===")
        try:
            preprocess_spconv_dataset(
                args.val_path,
                val_out_path,
                normalization=args.normalization,
                grid_size=args.grid_size,
                batch_size=args.batch_size,
                chunk_size=args.chunk_size,
                max_events=args.max_events,
            )
        except Exception as e:
            print(f"Error processing validation data: {e}")
            print("Continuing with test data...")

        # Process test data (smallest)
        test_out_path = os.path.join(args.out_dir, "test_data_spconv")
        print("\n=== STEP 3/3: Processing test data (smallest) ===")
        try:
            preprocess_spconv_dataset(
                args.test_path,
                test_out_path,
                normalization=args.normalization,
                grid_size=args.grid_size,
                batch_size=args.batch_size,
                chunk_size=args.chunk_size,
                max_events=args.max_events,
            )
        except Exception as e:
            print(f"Error processing test data: {e}")


if __name__ == "__main__":
    main()