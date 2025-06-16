# spconv_preprocess.py
import h5py
import numpy as np
import torch
import time
import os
import argparse
import json
import multiprocessing as mp
from functools import partial
import psutil


def preprocess_dataset(
    input_h5_path,
    output_pt_path,
    normalization="cluster",
    grid_size=64,
    batch_size=100,
    max_events=None,
    chunk_size=10000,
    verbose=True,
    n_layers=3,  # For SS3L, only use first 3 layers
):
    """
    Preprocess HDF5 dataset and save as SpConv 2D format tensors in chunks

    Args:
        input_h5_path: Path to input HDF5 file
        output_pt_path: Path to output PT file
        normalization: Normalization method ('cluster', 'max_cell', 'raw')
        grid_size: Size of grid for each dimension
        batch_size: Batch size for processing
        max_events: Maximum number of events to process (None for all)
        chunk_size: Number of events per saved chunk file
        verbose: Whether to print progress
        n_layers: Number of calorimeter layers to use (3 for SS3L)
    """
    start_time = time.time()

    if verbose:
        print(f"Preprocessing {input_h5_path} to {output_pt_path}")
        print(f"Using SpConv 2D format with {n_layers} layers as channels")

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
        # Get truth labels and masses
        labels = h5_file["jets"]["truth_label"][:n_events]
        masses = h5_file["jets"]["particle_m"][:n_events]

        if verbose:
            print(f"Loaded {n_events} events with labels and masses")
            print(f"Mass range: {masses.min():.4f} to {masses.max():.4f} GeV")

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
        current_chunk_masses = []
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
                    # Get cell coordinates and values
                    x = consts_batch[i]["cell_x_sub_barycenter"]
                    y = consts_batch[i]["cell_y_sub_barycenter"]
                    layer = consts_batch[i]["cell_l"]

                    # Get energy values based on normalization
                    if normalization == "cluster":
                        e = consts_batch[i]["cell_e_div_cluster_e"]
                    elif normalization == "max_cell":
                        e = consts_batch[i]["cell_e_div_max_e_cell_e"]
                    else:  # default to raw
                        e = consts_batch[i]["cell_e"]

                    # Create SpConv 2D format data
                    features, indices, num_points = create_spconv_2d_data(
                        x, y, e, layer, x_bins, y_bins, grid_size, n_layers
                    )

                    current_chunk_features.append(features)
                    current_chunk_indices.append(indices)
                    current_chunk_point_counts.append(num_points)
                    current_chunk_masses.append(masses[batch_start + i])

                # Add labels for this batch
                current_chunk_labels.extend(labels[batch_start:batch_end])

                # Save chunk if it's full or we're at the end
                if len(current_chunk_features) >= chunk_size or batch_end == n_events:
                    chunk_file = f"{output_dir}/{base_name}_chunk{chunk_idx}_spconv.pt"
                    if verbose:
                        print(f"  Saving chunk {chunk_idx} with {len(current_chunk_features)} events to {chunk_file}")

                    # Calculate chunk statistics
                    total_points = sum(current_chunk_point_counts)
                    empty_events = sum(1 for pc in current_chunk_point_counts if pc == 0)

                    # Convert labels to tensor
                    labels_tensor = torch.tensor(current_chunk_labels, dtype=torch.float32)

                    # Save SpConv chunk
                    torch.save(
                        {
                            "features": current_chunk_features,  # List of [N_i, n_layers] tensors
                            "indices": current_chunk_indices,  # List of [N_i, 2] tensors
                            "labels": labels_tensor,
                            "point_counts": current_chunk_point_counts,
                            "masses": torch.tensor(current_chunk_masses, dtype=torch.float32),
                            "spatial_shape": (grid_size, grid_size),
                            "n_channels": n_layers,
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
                            "format": "spconv_2d",
                        },
                        chunk_file,
                    )

                    # Clear chunk data to free memory
                    current_chunk_features = []
                    current_chunk_indices = []
                    current_chunk_labels = []
                    current_chunk_point_counts = []
                    current_chunk_masses = []
                    chunk_idx += 1

                # Calculate timing and ETA
                batch_end_time = time.time()
                batch_duration = batch_end_time - batch_start_time
                batch_times.append(batch_duration)

                # Progress updates
                if verbose and (batch_idx % 10 == 0 or batch_idx == 0) and batch_idx > 0:
                    recent_times = batch_times[-50:]
                    avg_time_per_batch = sum(recent_times) / len(recent_times)
                    remaining_batches = (n_events - batch_end) // batch_size + 1
                    eta_seconds = avg_time_per_batch * remaining_batches

                    eta_hours, remainder = divmod(eta_seconds, 3600)
                    eta_minutes, eta_seconds = divmod(remainder, 60)
                    eta_str = f"{int(eta_hours):02d}:{int(eta_minutes):02d}:{int(eta_seconds):02d}"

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

        # Create metadata file with chunk information
        metadata_file = f"{output_dir}/{base_name}_metadata_spconv.json"
        metadata = {
            "n_events": n_events,
            "n_chunks": chunk_idx,
            "chunk_size": chunk_size,
            "x_min": float(x_min),
            "x_max": float(x_max),
            "y_min": float(y_min),
            "y_max": float(y_max),
            "normalization": normalization,
            "grid_size": grid_size,
            "spatial_shape": [grid_size, grid_size],
            "n_channels": n_layers,
            "format": "spconv_2d",
            "chunk_files": [f"{base_name}_chunk{i}_spconv.pt" for i in range(chunk_idx)],
        }

        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)

        total_time = time.time() - start_time

        # Format total time
        total_hours, remainder = divmod(total_time, 3600)
        total_minutes, total_seconds = divmod(remainder, 60)
        total_time_str = f"{int(total_hours):02d}:{int(total_minutes):02d}:{int(total_seconds):02d}"

        if verbose:
            print(f"Processed {n_events} events into {chunk_idx} chunks")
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


def process_event_batch(batch_data, x_bins, y_bins, grid_size, n_layers, normalization):
    """
    Process a batch of events in parallel
    Returns list of (features, indices, num_points, label, mass) tuples
    """
    results = []

    consts_batch, labels_batch, masses_batch = batch_data

    for i, (consts, label, mass) in enumerate(zip(consts_batch, labels_batch, masses_batch)):
        # Extract data same as your original code
        x = consts["cell_x_sub_barycenter"]
        y = consts["cell_y_sub_barycenter"]
        layer = consts["cell_l"]

        # Get energy values based on normalization
        if normalization == "cluster":
            e = consts["cell_e_div_cluster_e"]
        elif normalization == "max_cell":
            e = consts["cell_e_div_max_e_cell_e"]
        else:  # default to raw
            e = consts["cell_e"]

        # Create SpConv data (reuse your existing function)
        features, indices, num_points = create_spconv_2d_data(x, y, e, layer, x_bins, y_bins, grid_size, n_layers)

        results.append((features, indices, num_points, label, mass))

    return results


def preprocess_dataset_parallel(
    input_h5_path,
    output_pt_path,
    normalization="cluster",
    grid_size=64,
    batch_size=500,  # Larger batches for parallel processing
    max_events=None,
    chunk_size=10000,
    verbose=True,
    n_layers=3,
    n_workers=None,  # Number of parallel workers
):
    """
    Parallel version of your preprocessing function
    """
    start_time = time.time()

    # Determine number of workers
    if n_workers is None:
        n_workers = min(psutil.cpu_count(logical=False), 8)  # Physical cores, max 8

    if verbose:
        print(f"Preprocessing {input_h5_path} to {output_pt_path}")
        print(f"Using {n_workers} parallel workers")
        print(f"Using SpConv 2D format with {n_layers} layers as channels")

    # Create output directory
    output_dir = os.path.dirname(output_pt_path)
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(output_pt_path))[0]

    with h5py.File(input_h5_path, "r") as h5_file:
        n_events = len(h5_file["jets"])

        if max_events is not None:
            n_events = min(n_events, max_events)

        if verbose:
            print(f"Processing {n_events} events")

        # Get labels and masses
        labels = h5_file["jets"]["truth_label"][:n_events]
        masses = h5_file["jets"]["particle_m"][:n_events]

        if verbose:
            print(f"Mass range: {masses.min():.4f} to {masses.max():.4f} GeV")

        # Calculate coordinate ranges (single-threaded, relatively fast)
        if verbose:
            print("Calculating coordinate ranges...")
        x_min, x_max, y_min, y_max = calculate_coordinate_ranges(h5_file, n_events, batch_size, normalization, verbose)

        # Create bins
        x_bins = np.linspace(x_min, x_max, grid_size + 1)
        y_bins = np.linspace(y_min, y_max, grid_size + 1)

        # Prepare data for parallel processing
        if verbose:
            print("Preparing data for parallel processing...")

        # Read all data into memory (faster than parallel HDF5 access)
        all_consts = h5_file["consts"][:n_events]

        # Split into batches for parallel processing
        n_batches = (n_events + batch_size - 1) // batch_size
        batch_data_list = []

        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, n_events)

            batch_data = (all_consts[start_idx:end_idx], labels[start_idx:end_idx], masses[start_idx:end_idx])
            batch_data_list.append(batch_data)

        # Create partial function with fixed parameters
        process_func = partial(
            process_event_batch,
            x_bins=x_bins,
            y_bins=y_bins,
            grid_size=grid_size,
            n_layers=n_layers,
            normalization=normalization,
        )

        # Process batches in parallel
        if verbose:
            print(f"Processing {n_batches} batches with {n_workers} workers...")

        process_start_time = time.time()

        # Use multiprocessing Pool
        with mp.Pool(n_workers) as pool:
            # Process batches in parallel with progress tracking
            results = []
            for i, batch_result in enumerate(pool.imap(process_func, batch_data_list)):
                results.extend(batch_result)

                if verbose and (i + 1) % max(1, n_batches // 20) == 0:
                    elapsed = time.time() - process_start_time
                    progress = (i + 1) / n_batches
                    eta = elapsed / progress - elapsed if progress > 0 else 0
                    print(
                        f"  Processed {i+1}/{n_batches} batches ({progress*100:.1f}%) | "
                        f"Elapsed: {elapsed/60:.1f}min | ETA: {eta/60:.1f}min"
                    )

        process_time = time.time() - process_start_time

        # Save results to chunks (single-threaded, I/O bound)
        if verbose:
            print("Saving processed data to chunks...")

        n_chunks = (len(results) + chunk_size - 1) // chunk_size

        for chunk_idx in range(n_chunks):
            start_idx = chunk_idx * chunk_size
            end_idx = min(start_idx + chunk_size, len(results))
            chunk_results = results[start_idx:end_idx]

            # Separate the results
            chunk_features = [r[0] for r in chunk_results]
            chunk_indices = [r[1] for r in chunk_results]
            chunk_point_counts = [r[2] for r in chunk_results]
            chunk_labels = [r[3] for r in chunk_results]
            chunk_masses = [r[4] for r in chunk_results]

            # Calculate statistics
            total_points = sum(chunk_point_counts)
            empty_events = sum(1 for pc in chunk_point_counts if pc == 0)

            # Save chunk
            chunk_file = f"{output_dir}/{base_name}_chunk{chunk_idx}_spconv.pt"
            torch.save(
                {
                    "features": chunk_features,
                    "indices": chunk_indices,
                    "labels": torch.tensor(chunk_labels, dtype=torch.float32),
                    "masses": torch.tensor(chunk_masses, dtype=torch.float32),
                    "point_counts": chunk_point_counts,
                    "spatial_shape": (grid_size, grid_size),
                    "n_channels": n_layers,
                    "n_events": len(chunk_results),
                    "total_points": total_points,
                    "empty_events": empty_events,
                    "chunk_idx": chunk_idx,
                    "x_min": x_min,
                    "x_max": x_max,
                    "y_min": y_min,
                    "y_max": y_max,
                    "normalization": normalization,
                    "grid_size": grid_size,
                    "format": "spconv_2d",
                },
                chunk_file,
            )

            if verbose:
                print(f"  Saved chunk {chunk_idx+1}/{n_chunks}")

        # Save metadata
        metadata_file = f"{output_dir}/{base_name}_metadata_spconv.json"
        metadata = {
            "n_events": n_events,
            "n_chunks": n_chunks,
            "chunk_size": chunk_size,
            "x_min": float(x_min),
            "x_max": float(x_max),
            "y_min": float(y_min),
            "y_max": float(y_max),
            "normalization": normalization,
            "grid_size": grid_size,
            "spatial_shape": [grid_size, grid_size],
            "n_channels": n_layers,
            "format": "spconv_2d",
            "chunk_files": [f"{base_name}_chunk{i}_spconv.pt" for i in range(n_chunks)],
        }

        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)

        total_time = time.time() - start_time

        if verbose:
            print("\nPreprocessing complete!")
            print(f"  Total time: {total_time/60:.1f} minutes")
            print(f"  Processing time: {process_time/60:.1f} minutes")
            print(f"  Speedup: {len(batch_data_list) * 0.3 / process_time:.1f}x (estimated)")
            print(f"  Events/second: {n_events/process_time:.1f}")
            print(f"  Processed {n_events} events into {n_chunks} chunks")

        return {
            "n_events": n_events,
            "n_chunks": n_chunks,
            "process_time": process_time,
            "total_time": total_time,
            "metadata_file": metadata_file,
        }


def calculate_coordinate_ranges(h5file, n_events, batch_size, normalization, verbose=True):
    """Calculate global x, y coordinate ranges from the dataset"""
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
            # Get energy values based on normalization
            if normalization == "cluster":
                e_values = batch_consts[event_idx]["cell_e_div_cluster_e"]
            elif normalization == "max_cell":
                e_values = batch_consts[event_idx]["cell_e_div_max_e_cell_e"]
            else:  # default to raw
                e_values = batch_consts[event_idx]["cell_e"]

            # Get coordinates
            x_values = batch_consts[event_idx]["cell_x_sub_barycenter"]
            y_values = batch_consts[event_idx]["cell_y_sub_barycenter"]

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

        # Progress update with ETA
        if verbose and (batch_idx + 1) % 10 == 0 and batch_idx > 0:
            recent_times = batch_times[-10:]
            avg_time_per_batch = sum(recent_times) / len(recent_times)
            remaining_batches = n_batches - (batch_idx + 1)
            eta_seconds = avg_time_per_batch * remaining_batches

            eta_hours, remainder = divmod(eta_seconds, 3600)
            eta_minutes, eta_seconds = divmod(remainder, 60)
            eta_str = f"{int(eta_hours):02d}:{int(eta_minutes):02d}:{int(eta_seconds):02d}"

            progress_pct = ((batch_idx + 1) / n_batches) * 100

            print(
                f"  Processed {batch_idx+1}/{n_batches} batches for coordinate ranges "
                f"({progress_pct:.1f}%) | ETA: {eta_str}"
            )

    if verbose:
        print(f"Coordinate ranges: x=[{x_min:.2f}, {x_max:.2f}], y=[{y_min:.2f}, {y_max:.2f}]")

    return x_min, x_max, y_min, y_max


def create_spconv_2d_data(x, y, e, layer, x_bins, y_bins, grid_size, n_layers=3):
    """
    Create SpConv 2D format data with layers as channels

    Returns:
        features: [N, n_layers] tensor where N is number of unique spatial locations
        indices: [N, 2] tensor with [x, y] coordinates
        num_points: number of unique spatial locations
    """
    # Filter cells with non-zero energy
    valid = e > 0
    x_valid = x[valid]
    y_valid = y[valid]
    e_valid = e[valid]
    l_valid = layer[valid].astype(int)

    if len(e_valid) == 0:
        # No valid cells
        empty_features = torch.zeros((0, n_layers), dtype=torch.float32)
        empty_indices = torch.zeros((0, 2), dtype=torch.int32)
        return empty_features, empty_indices, 0

    # Digitize coordinates
    x_idx = np.clip(np.digitize(x_valid, x_bins) - 1, 0, grid_size - 1)
    y_idx = np.clip(np.digitize(y_valid, y_bins) - 1, 0, grid_size - 1)

    # Only use first n_layers (3 for SS3L)
    l_idx = np.clip(l_valid - 1, 0, n_layers - 1)

    # Create a dictionary to accumulate energy values at each spatial location
    spatial_dict = {}

    for i in range(len(e_valid)):
        # Skip if layer is beyond n_layers
        if l_valid[i] > n_layers:
            continue

        spatial_key = (x_idx[i], y_idx[i])

        if spatial_key not in spatial_dict:
            # Initialize with zeros for all layers
            spatial_dict[spatial_key] = np.zeros(n_layers, dtype=np.float32)

        # Add energy to the appropriate layer channel
        spatial_dict[spatial_key][l_idx[i]] += e_valid[i]

    # Convert dictionary to tensors
    num_points = len(spatial_dict)

    if num_points == 0:
        empty_features = torch.zeros((0, n_layers), dtype=torch.float32)
        empty_indices = torch.zeros((0, 2), dtype=torch.int32)
        return empty_features, empty_indices, 0

    # Create feature and index tensors
    features = torch.zeros((num_points, n_layers), dtype=torch.float32)
    indices = torch.zeros((num_points, 2), dtype=torch.int32)

    for i, ((x_pos, y_pos), layer_energies) in enumerate(spatial_dict.items()):
        indices[i, 0] = x_pos
        indices[i, 1] = y_pos
        features[i, :] = torch.from_numpy(layer_energies)

    return features, indices, num_points


def main():
    parser = argparse.ArgumentParser(description="Preprocess HDF5 datasets for SpConv 2D format")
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
        default="/data/azamer/ALP_HDF5/preprocessed",
        help="Output directory for preprocessed files",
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
    parser.add_argument(
        "--n-layers",
        dest="n_layers",
        type=int,
        default=3,
        help="Number of calorimeter layers to use (3 for SS3L)",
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
        test_out_path = os.path.join(args.out_dir, "test_data")
        preprocess_dataset_parallel(
            args.test_path,
            test_out_path,
            normalization=args.normalization,
            grid_size=args.grid_size,
            batch_size=500,
            chunk_size=args.chunk_size,
            max_events=args.max_events,
            n_layers=args.n_layers,
            n_workers=10,
        )
    else:
        # Process all datasets in order of expected size (largest first)
        print("=== Processing datasets in SpConv 2D format ===")
        print(f"Using {args.n_layers} calorimeter layers as channels")

        # Process training data (largest)
        train_out_path = os.path.join(args.out_dir, "train_data")
        print("\n=== STEP 1/3: Processing training data (largest) ===")
        try:
            preprocess_dataset_parallel(
                args.train_path,
                train_out_path,
                normalization=args.normalization,
                grid_size=args.grid_size,
                batch_size=args.batch_size,
                chunk_size=args.chunk_size,
                max_events=args.max_events,
                n_layers=args.n_layers,
                n_workers=10,
            )
        except Exception as e:
            print(f"Error processing training data: {e}")
            print("Continuing with validation data...")

        # Process validation data
        val_out_path = os.path.join(args.out_dir, "val_data")
        print("\n=== STEP 2/3: Processing validation data ===")
        try:
            preprocess_dataset_parallel(
                args.val_path,
                val_out_path,
                normalization=args.normalization,
                grid_size=args.grid_size,
                batch_size=args.batch_size,
                chunk_size=args.chunk_size,
                max_events=args.max_events,
                n_layers=args.n_layers,
                n_workers=10,
            )
        except Exception as e:
            print(f"Error processing validation data: {e}")
            print("Continuing with test data...")

        # Process test data (smallest)
        test_out_path = os.path.join(args.out_dir, "test_data")
        print("\n=== STEP 3/3: Processing test data (smallest) ===")
        try:
            preprocess_dataset_parallel(
                args.test_path,
                test_out_path,
                normalization=args.normalization,
                grid_size=args.grid_size,
                batch_size=args.batch_size,
                chunk_size=args.chunk_size,
                max_events=args.max_events,
                n_layers=args.n_layers,
                n_workers=10,
            )
        except Exception as e:
            print(f"Error processing test data: {e}")


if __name__ == "__main__":
    main()
