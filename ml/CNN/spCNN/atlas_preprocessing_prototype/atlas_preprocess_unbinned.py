"""
ATLAS Dataset Preprocessing - Unbinned Approach
================================================

Preprocesses ATLAS H→γγ dataset with truly unbinned cells:
- Each cell is a separate sparse tensor point (no aggregation)
- 5-feature vectors: [E_layer0, E_layer1, E_layer2, eta, phi]
- Barycenter-subtracted eta/phi coordinates
- Integer discretization for SpConv compatibility (1000×1000 grid)

Key Differences from Old Preprocessing:
- No spatial aggregation (each cell preserved individually)
- 5 feature channels instead of 3
- Uses barycenter-relative coordinates for translation invariance
- Larger spatial grid (1000×1000) but fewer cells per event (~79 vs ~200)
"""

import h5py
import numpy as np
import torch
import time
import os
import argparse
import json
import sys

# Import reusable functions from parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preprocess import timeUpdates, save_metadata


def create_unbinned_atlas_tensor(
    cell_E, cell_eta_sub, cell_phi_sub, cell_layer,
    eta_min=-0.08, eta_max=0.08,
    phi_min=-0.70, phi_max=0.70,
    grid_size=1000,
    n_layers=3,
    normalization="raw"
):
    """
    Create unbinned sparse tensor from ATLAS cells with 5-feature vectors

    Args:
        cell_E: Energy values for all cells
        cell_eta_sub: Barycenter-subtracted eta coordinates
        cell_phi_sub: Barycenter-subtracted phi coordinates
        cell_layer: Layer IDs (0, 1, 2 for EM layers)
        eta_min, eta_max: Range for eta discretization
        phi_min, phi_max: Range for phi discretization
        grid_size: Number of bins in each dimension (creates grid_size × grid_size)
        n_layers: Number of EM layers to use (default 3)

    Returns:
        features: [N_cells, 5] tensor with [E_L0, E_L1, E_L2, eta, phi]
        indices: [N_cells, 2] tensor with [eta_bin, phi_bin]
        num_points: Number of valid cells
    """
    # Filter for valid cells (E > 0 and EM layers only)
    valid = (cell_E > 0) & (cell_layer >= 0) & (cell_layer < n_layers)

    if not np.any(valid):
        # Empty event
        empty_features = torch.zeros((0, 5), dtype=torch.float32)
        empty_indices = torch.zeros((0, 2), dtype=torch.int32)
        return empty_features, empty_indices, 0

    # Extract valid cells
    E_valid = cell_E[valid]
    eta_valid = cell_eta_sub[valid]
    phi_valid = cell_phi_sub[valid]
    layer_valid = cell_layer[valid].astype(int)

    num_cells = len(E_valid)

    # Discretize eta/phi to integer grid indices
    # Map continuous coords to [0, grid_size-1]
    eta_idx = ((eta_valid - eta_min) / (eta_max - eta_min) * (grid_size - 1)).astype(int)
    phi_idx = ((phi_valid - phi_min) / (phi_max - phi_min) * (grid_size - 1)).astype(int)

    # Clip to valid range (handles outliers)
    eta_idx = np.clip(eta_idx, 0, grid_size - 1)
    phi_idx = np.clip(phi_idx, 0, grid_size - 1)

    # Build feature vectors: [E_L0, E_L1, E_L2, eta, phi]
    features = np.zeros((num_cells, 5), dtype=np.float32)

    # Fill energy channels (one-hot encoding for layers)
    for i in range(num_cells):
        layer_id = layer_valid[i]
        features[i, layer_id] = E_valid[i]  # Energy in appropriate layer channel
        features[i, 3] = eta_valid[i]        # Raw eta coordinate
        features[i, 4] = phi_valid[i]        # Raw phi coordinate

    # Build indices array
    indices = np.stack([eta_idx, phi_idx], axis=1).astype(np.int32)

    # Convert to torch tensors
    features_tensor = torch.from_numpy(features)
    indices_tensor = torch.from_numpy(indices)

    return features_tensor, indices_tensor, num_cells


def preprocess_atlas_dataset(
    input_h5_path,
    output_pt_path,
    normalization="raw",
    batch_size=100,
    max_events=None,
    chunk_size=10000,
    verbose=True,
    n_layers=3,
    grid_size=1000,
    eta_range=(-0.08, 0.08),
    phi_range=(-0.70, 0.70)
):
    """
    Preprocess ATLAS HDF5 dataset and save as unbinned SpConv format tensors

    Args:
        input_h5_path: Path to ATLAS HDF5 file
        output_pt_path: Base path for output files
        batch_size: Number of events to process at once
        max_events: Maximum events to process (None for all)
        chunk_size: Events per chunk file
        verbose: Print progress
        n_layers: Number of EM layers (0, 1, 2)
        grid_size: Spatial grid dimension (creates grid_size × grid_size)
        eta_range: (min, max) for eta discretization
        phi_range: (min, max) for phi discretization
    """
    start_time = time.time()

    if verbose:
        print(f"Preprocessing ATLAS dataset: {input_h5_path}")
        print(f"Output: {output_pt_path}")
        print(f"Using unbinned approach with 5-feature vectors")
        print(f"Normalization: {normalization}")
        print(f"Spatial grid: {grid_size} × {grid_size}")
        print(f"Eta range: {eta_range}, Phi range: {phi_range}")

    # Create output directory
    output_dir = os.path.dirname(output_pt_path)
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(output_pt_path))[0]

    with h5py.File(input_h5_path, "r") as h5_file:
        n_events = len(h5_file["jets"])

        if max_events is not None:
            n_events = min(n_events, max_events)
            if verbose:
                print(f"Processing {n_events} events (limited by max_events)")
        else:
            if verbose:
                print(f"Processing all {n_events} events")

        # Calculate chunks
        n_chunks = (n_events + chunk_size - 1) // chunk_size
        if verbose:
            print(f"Data will be saved in {n_chunks} chunks of up to {chunk_size} events each")

        # Get labels (set masses to zero as requested)
        labels = h5_file["jets"]["truth_label"][:n_events]
        masses = np.zeros(n_events, dtype=np.float32)  # Zero out masses

        if verbose:
            print(f"Loaded {n_events} events with labels")
            print(f"Masses set to zero (beta=0 training)")

        # Processing loop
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
                # Load batch of cell and event-level data
                consts_batch = h5_file["consts"][batch_start:batch_end]
                jets_batch = h5_file["jets"][batch_start:batch_end]

                # Process each event
                for i in range(len(consts_batch)):
                    # Extract ATLAS-specific fields
                    cell_E_raw = consts_batch[i]["ph_cells_E"]
                    cell_eta_sub = consts_batch[i]["ph_cells_eta_barycenter_sub"]
                    cell_phi_sub = consts_batch[i]["ph_cells_phi_barycenter_sub"]
                    cell_layer = consts_batch[i]["ph_cells_layer"]

                    # Apply normalization
                    if normalization == "cluster":
                        cluster_e = jets_batch[i]["ph_caloCluster_e"]
                        cell_E = cell_E_raw / cluster_e if cluster_e > 0 else cell_E_raw
                    elif normalization == "max_cell":
                        max_e = jets_batch[i]["ph_maxEcell_E"]
                        cell_E = cell_E_raw / max_e if max_e > 0 else cell_E_raw
                    else:  # raw
                        cell_E = cell_E_raw

                    # Create unbinned tensor
                    features, indices, num_points = create_unbinned_atlas_tensor(
                        cell_E, cell_eta_sub, cell_phi_sub, cell_layer,
                        eta_min=eta_range[0], eta_max=eta_range[1],
                        phi_min=phi_range[0], phi_max=phi_range[1],
                        grid_size=grid_size,
                        n_layers=n_layers,
                        normalization=normalization
                    )

                    current_chunk_features.append(features)
                    current_chunk_indices.append(indices)
                    current_chunk_point_counts.append(num_points)
                    current_chunk_masses.append(masses[batch_start + i])

                # Add labels for this batch
                current_chunk_labels.extend(labels[batch_start:batch_end])

                # Save chunk if full or at end
                if len(current_chunk_features) >= chunk_size or batch_end == n_events:
                    chunk_file = f"{output_dir}/{base_name}_chunk{chunk_idx}_spconv.pt"
                    if verbose:
                        print(f"  Saving chunk {chunk_idx} with {len(current_chunk_features)} events to {chunk_file}")

                    save_atlas_chunk(
                        current_chunk_features,
                        current_chunk_indices,
                        current_chunk_labels,
                        current_chunk_masses,
                        current_chunk_point_counts,
                        chunk_file,
                        spatial_shape=(grid_size, grid_size),
                        n_channels=5,
                        normalization=normalization
                    )

                    # Clear for next chunk
                    current_chunk_features.clear()
                    current_chunk_indices.clear()
                    current_chunk_labels.clear()
                    current_chunk_masses.clear()
                    current_chunk_point_counts.clear()
                    chunk_idx += 1

                # Timing updates
                batch_end_time = time.time()
                batch_duration = batch_end_time - batch_start_time
                timeUpdates(batch_size, verbose, n_events, batch_times, batch_idx,
                           batch_duration, batch_start, batch_end)

            except Exception as e:
                print(f"Error processing batch {batch_idx} (events {batch_start}-{batch_end}): {e}")
                import traceback
                traceback.print_exc()
                continue

        process_time = time.time() - process_start_time

        # Create metadata
        metadata = {
            "n_events": n_events,
            "n_chunks": chunk_idx,
            "chunk_size": chunk_size,
            "normalization": normalization,
            "grid_size": grid_size,
            "spatial_shape": [grid_size, grid_size],
            "n_channels": 5,
            "format": "spconv_2d_unbinned",
            "chunk_files": [f"{base_name}_chunk{i}_spconv.pt" for i in range(chunk_idx)],
            "coordinate_meaning": ["eta_bin", "phi_bin"],
            "feature_meaning": ["E_layer0", "E_layer1", "E_layer2", "eta_barycenter_sub", "phi_barycenter_sub"],
            "layer_info": {
                "n_layers": n_layers,
                "encoding": "one_hot_in_features"
            },
            "preprocessing": {
                "approach": "unbinned",
                "grid_size": grid_size,
                "eta_range": list(eta_range),
                "phi_range": list(phi_range),
                "coordinates": "barycenter_subtracted"
            }
        }

        metadata_file = f"{output_dir}/{base_name}_metadata_spconv.json"
        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)

        total_time = time.time() - start_time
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
            "metadata_file": metadata_file
        }


def save_atlas_chunk(features_list, indices_list, labels_list, masses_list,
                     point_counts, chunk_file, spatial_shape, n_channels, normalization):
    """Save chunk of ATLAS preprocessed data"""
    total_points = sum(point_counts)
    empty_events = sum(1 for pc in point_counts if pc == 0)

    labels_tensor = torch.tensor(labels_list, dtype=torch.float32)
    masses_tensor = torch.tensor(masses_list, dtype=torch.float32)

    torch.save(
        {
            "features": features_list,
            "indices": indices_list,
            "labels": labels_tensor,
            "point_counts": point_counts,
            "masses": masses_tensor,
            "spatial_shape": spatial_shape,
            "n_channels": n_channels,
            "n_events": len(features_list),
            "total_points": total_points,
            "empty_events": empty_events,
            "format": "spconv_2d_unbinned",
            "normalization": normalization,
        },
        chunk_file
    )


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess ATLAS H→γγ dataset with unbinned approach"
    )
    parser.add_argument(
        "--train",
        dest="train_path",
        default="/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/ATLAS-test/photon_h2yy_s2a4y_TRAIN.h5",
        help="Path to training HDF5 file"
    )
    parser.add_argument(
        "--val",
        dest="val_path",
        default="/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/ATLAS-test/photon_h2yy_s2a4y_VAL.h5",
        help="Path to validation HDF5 file"
    )
    parser.add_argument(
        "--test",
        dest="test_path",
        default="/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/ATLAS-test/photon_h2yy_s2a4y_TEST.h5",
        help="Path to test HDF5 file"
    )
    parser.add_argument(
        "--out-dir",
        dest="out_dir",
        default="./atlas_preprocessed",
        help="Output directory for preprocessed files"
    )
    parser.add_argument(
        "--grid-size",
        dest="grid_size",
        type=int,
        default=1000,
        help="Spatial grid size (creates grid_size × grid_size)"
    )
    parser.add_argument(
        "--batch-size",
        dest="batch_size",
        type=int,
        default=100,
        help="Batch size for processing"
    )
    parser.add_argument(
        "--chunk-size",
        dest="chunk_size",
        type=int,
        default=10000,
        help="Events per chunk file"
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Only preprocess test data for quick validation"
    )
    parser.add_argument(
        "--max-events",
        dest="max_events",
        type=int,
        default=None,
        help="Maximum events per file (for testing)"
    )
    parser.add_argument(
        "--n-layers",
        dest="n_layers",
        type=int,
        default=3,
        help="Number of EM layers (default 3: layers 0, 1, 2)"
    )
    parser.add_argument(
        "--norm",
        dest="normalization",
        default="max_cell",
        choices=["cluster", "max_cell", "raw"],
        help="Energy normalization method"
    )

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)

    if args.max_events is not None:
        print(f"=== TEST MODE: Processing only {args.max_events} events per file ===")

    # Process files
    if args.test_only:
        print("\n=== Processing TEST data only ===")
        test_out_path = os.path.join(args.out_dir, "test_data")
        preprocess_atlas_dataset(
            args.test_path,
            test_out_path,
            normalization=args.normalization,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            max_events=args.max_events,
            n_layers=args.n_layers,
            grid_size=args.grid_size
        )
    else:
        print("\n=== Processing ATLAS datasets with unbinned approach ===")
        print(f"Grid size: {args.grid_size} × {args.grid_size}")
        print(f"Features: [E_L0, E_L1, E_L2, eta, phi] (5 channels)")

        # Process all splits
        for split_name, split_path in [
            ("TRAIN", args.train_path),
            ("VAL", args.val_path),
            ("TEST", args.test_path)
        ]:
            print(f"\n=== Processing {split_name} data ===")
            out_path = os.path.join(args.out_dir, f"{split_name.lower()}_data")
            try:
                preprocess_atlas_dataset(
                    split_path,
                    out_path,
                    normalization=args.normalization,
                    batch_size=args.batch_size,
                    chunk_size=args.chunk_size,
                    max_events=args.max_events,
                    n_layers=args.n_layers,
                    grid_size=args.grid_size
                )
            except Exception as e:
                print(f"Error processing {split_name}: {e}")
                continue


if __name__ == "__main__":
    main()
