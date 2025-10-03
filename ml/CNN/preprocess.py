# spconv_preprocess.py
import h5py
import numpy as np
import torch
import time
import os
import argparse
import json


def preprocess_dataset(
    input_h5_path,
    output_pt_path,
    normalization="cluster",
    batch_size=100,
    max_events=None,
    chunk_size=10000,
    verbose=True,
    n_layers=3,
    format_type="2d",  
    grid_size=64
):
    """
    Preprocess HDF5 dataset and save as SpConv 2D format tensors in chunks

    Args:
        input_h5_path: Path to input HDF5 file
        output_pt_path: Path to output PT file
        normalization: Normalization method ('cluster', 'max_cell', 'raw')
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
                event_processing(normalization, n_layers, masses, 
                 current_chunk_features, current_chunk_indices, current_chunk_masses,
                 current_chunk_point_counts, batch_start, consts_batch, format_type)

                # Add labels for this batch
                current_chunk_labels.extend(labels[batch_start:batch_end])

                # Save chunk if it's full or we're at the end
                if len(current_chunk_features) >= chunk_size or batch_end == n_events:
                    chunk_file = f"{output_dir}/{base_name}_chunk{chunk_idx}_spconv.pt"
                    if verbose:
                        print(f"  Saving chunk {chunk_idx} with {len(current_chunk_features)} events to {chunk_file}")
                        chunk_idx = save_chunk(normalization, grid_size, n_layers, current_chunk_features, 
                                        current_chunk_indices, current_chunk_labels, current_chunk_masses, 
                                        current_chunk_point_counts, chunk_file, chunk_idx, format_type)

                

                # Calculate timing and ETA
                batch_end_time = time.time()
                batch_duration = batch_end_time - batch_start_time
                timeUpdates(batch_size, verbose, n_events, batch_times, batch_idx, 
                            batch_duration,batch_start, batch_end)

            except Exception as e:
                print(f"Error processing batch {batch_idx} (events {batch_start}-{batch_end}): {e}")
                print("Skipping to next batch...")
                continue

        process_time = time.time() - process_start_time

        # Create metadata file with chunk information
        metadata_file = save_metadata(normalization, chunk_size, n_layers, 
                        output_dir, base_name, n_events, chunk_idx, grid_size,
                        format_type)

        total_time = time.time() - start_time
        # Format total time
        total_hours, remainder = divmod(total_time, 3600)
        total_minutes, total_seconds = divmod(remainder, 60)
        total_time_str = f"{int(total_hours):02d}:{int(total_minutes):02d}: {int(total_seconds):02d}"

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

def save_metadata(normalization, chunk_size, n_layers, output_dir, base_name, 
                  n_events, n_chunks, grid_size,format_type="2d"):  
    """
    Save metadata with format-specific information
    """
    metadata_file = f"{output_dir}/{base_name}_metadata_spconv.json"
    
    if format_type == "3d":
        metadata = {
            "n_events": n_events,
            "n_chunks": n_chunks,
            "chunk_size": chunk_size,
            "normalization": normalization,
            "grid_size": grid_size,
            "spatial_shape": [144, 64, n_layers],  # 3D: x, y, layer
            "n_channels": 1,  # Single energy channel
            "format": "spconv_3d",
            "chunk_files": [f"{base_name}_chunk{i}_spconv.pt" for i in range(n_chunks)],
            "coordinate_meaning": ["x_detector", "y_detector", "layer_id"],
            "layer_info": {
                "n_layers": n_layers,
                "layer_indexing": "0-based (layer 1 -> index 0)"
            }
        }
    else:  # 2d format
        metadata = {
            "n_events": n_events,
            "n_chunks": n_chunks,
            "chunk_size": chunk_size,
            "normalization": normalization,
            "grid_size": grid_size,
            "spatial_shape": [144, 64],  # 2D: x, y
            "n_channels": n_layers,  # Layers as channels
            "format": "spconv_2d",
            "chunk_files": [f"{base_name}_chunk{i}_spconv.pt" for i in range(n_chunks)],
            "coordinate_meaning": ["x_detector", "y_detector"],
            "layer_info": {
                "n_layers": n_layers,
                "encoding": "layers_as_channels"
            }
        }

    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=2)
    return metadata_file
def timeUpdates(batch_size, verbose, n_events, batch_times, 
                batch_idx, batch_duration,batch_start,batch_end):
    """this method is responsible for reporting back the time taken to process a given batch.

    Args:
        batch_size (int): the size of the batch being processed
        
        verbose (boolean): Determines whether or not to print the progress updates
        n_events (int): the number of particle events
        batch_times (float): the time taken to process each batch
        batch_idx (int): the current batch inde
        batch_duration (float): the time taken to process the batch
        batch_start (int): the batch started on
        
        batch_end (int): the batch ended on
    """
    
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

        if verbose:
            print(
                f"  Processing events {batch_start} to {batch_end} of {n_events} "
                f"({progress_pct:.1f}%) | "
                f"Batch time: {batch_duration:.3f}s | "
                f"ETA: {eta_str}"
            )


def event_processing(normalization, n_layers, masses, current_chunk_features,
                     current_chunk_indices, current_chunk_masses, current_chunk_point_counts, 
                     batch_start, consts_batch, format_type="2d"):
    for i in range(len(consts_batch)):
        # Get cell coordinates and values
        x = consts_batch[i]["cell_x"]
        y = consts_batch[i]["cell_y"]
        layer = consts_batch[i]["cell_l"]

        # Get energy values based on normalization
        if normalization == "cluster":
            e = consts_batch[i]["cell_e_div_cluster_e"]
        elif normalization == "max_cell":
            e = consts_batch[i]["cell_e_div_max_e_cell_e"]
        else:  
            e = consts_batch[i]["cell_e"]

        # Choose format based on argument
        if format_type == "3d":
            features, indices, num_points = create_spconv_3d_data(
                x, y, e, layer, n_layers
            )
        else:  # default to 2d
            features, indices, num_points = create_spconv_2d_data(
                x, y, e, layer, n_layers
            )

        current_chunk_features.append(features)
        current_chunk_indices.append(indices)
        current_chunk_point_counts.append(num_points)
        current_chunk_masses.append(masses[batch_start + i])


def tensor_construction(n_layers, e_valid, l_valid, x_idx, y_idx, l_idx):
    """
    Build sparse tensors from processed cell data with layers as feature channels
    Returns: features, indices, num_points
    Format: features=[energy_layer1, energy_layer2, ..., energy_layerN], indices=(x,y)
    """

    # Filter for valid layers
    layer_mask = l_valid <= n_layers
    e_filtered = e_valid[layer_mask]
    x_filtered = x_idx[layer_mask]
    y_filtered = y_idx[layer_mask]
    l_filtered = l_idx[layer_mask]

    if len(e_filtered) == 0:
        empty_features = torch.zeros((0, n_layers), dtype=torch.float32)
        empty_indices = torch.zeros((0, 2), dtype=torch.int32)
        return empty_features, empty_indices, 0

    # Create a dictionary to accumulate energy values at each spatial location
    spatial_dict = {}

    for i in range(len(e_filtered)):
        spatial_key = (x_filtered[i], y_filtered[i])

        if spatial_key not in spatial_dict:
            # Initialize with zeros for all layers
            spatial_dict[spatial_key] = np.zeros(n_layers, dtype=np.float32)

        # Add energy to the appropriate layer channel
        spatial_dict[spatial_key][l_filtered[i]] += e_filtered[i]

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


def save_chunk(normalization, grid_size, n_layers, current_chunk_features, 
               current_chunk_indices, current_chunk_labels, current_chunk_masses, 
               current_chunk_point_counts, chunk_file, chunk_idx, format_type="2d"):
    """
    Save chunk data with format-specific spatial shape
    """
    total_points = sum(current_chunk_point_counts)
    empty_events = sum(1 for pc in current_chunk_point_counts if pc == 0)
    labels_tensor = torch.tensor(current_chunk_labels, dtype=torch.float32)

    if format_type == "3d":
        spatial_shape = (144, 64, n_layers)  # 3D shape
        n_channels = 1  # Single energy channel
    else:
        spatial_shape = (144, 64)  # 2D shape  
        n_channels = n_layers  # Layers as channels

    torch.save(
        {
            "features": current_chunk_features,
            "indices": current_chunk_indices,
            "labels": labels_tensor,
            "point_counts": current_chunk_point_counts,
            "masses": torch.tensor(current_chunk_masses, dtype=torch.float32),
            "spatial_shape": spatial_shape,
            "n_channels": n_channels,
            "n_events": len(current_chunk_features),
            "total_points": total_points,
            "empty_events": empty_events,
            "chunk_idx": chunk_idx,
            "normalization": normalization,
            "grid_size": grid_size,
            "format": f"spconv_{format_type}",
        },
        chunk_file,
    )

    # Clear the lists in-place
    current_chunk_features.clear()
    current_chunk_indices.clear()
    current_chunk_labels.clear()
    current_chunk_point_counts.clear()
    current_chunk_masses.clear()
    
    return chunk_idx + 1

def create_spconv_2d_data(x, y, e, layer, n_layers=3):
    """
    Create SpConv 2D format data using native detector coordinates
    No cropping - use full detector dimensions
    """
    # Data cleaning
    valid = e > 0
    x_valid = x[valid]
    y_valid = y[valid]
    e_valid = e[valid]
    l_valid = layer[valid].astype(int)

    # Safety check for empty data
    if len(e_valid) == 0:
        empty_features = torch.zeros((0, n_layers), dtype=torch.float32)
        empty_indices = torch.zeros((0, 2), dtype=torch.int32)
        return empty_features, empty_indices, 0

    # Use raw coordinates with safety clipping
    x_idx = x_valid.astype(int)
    y_idx = y_valid.astype(int)
    x_idx = np.clip(x_idx, 0, 143) 
    y_idx = np.clip(y_idx, 0, 63)   
    
    l_idx = np.clip(l_valid - 1, 0, n_layers - 1)
    
    return tensor_construction(n_layers, e_valid, l_valid, x_idx, y_idx, l_idx)
def create_spconv_3d_data(x, y, e, layer, n_layers=3):
    """
    Create SpConv 3D format data using native detector coordinates
    Format: (x, y, layer) -> [energy] (no artificial layer alignment)
    """
    # Data cleaning
    valid = e > 0
    x_valid = x[valid]
    y_valid = y[valid]
    e_valid = e[valid]
    l_valid = layer[valid].astype(int)

    # Safety check for empty data
    if len(e_valid) == 0:
        empty_features = torch.zeros((0, 1), dtype=torch.float32)  # Single energy feature
        empty_indices = torch.zeros((0, 3), dtype=torch.int32)      # 3D indices: x, y, layer
        return empty_features, empty_indices, 0

    # Filter to desired layers
    layer_mask = (l_valid >= 1) & (l_valid <= n_layers)
    x_valid = x_valid[layer_mask]
    y_valid = y_valid[layer_mask]
    e_valid = e_valid[layer_mask]
    l_valid = l_valid[layer_mask]

    if len(e_valid) == 0:
        empty_features = torch.zeros((0, 1), dtype=torch.float32)
        empty_indices = torch.zeros((0, 3), dtype=torch.int32)
        return empty_features, empty_indices, 0

    # Use raw coordinates with safety clipping
    x_idx = np.clip(x_valid.astype(int), 0, 143)  # Layer 1 max width
    y_idx = np.clip(y_valid.astype(int), 0, 63)   # Max height
    l_idx = l_valid - 1  # Convert to 0-indexed (layer 1->0, layer 2->1, layer 3->2)
    
    return tensor_construction_3d(e_valid, x_idx, y_idx, l_idx)
def tensor_construction_3d(e_valid, x_idx, y_idx, l_idx):
    """
    Build 3D sparse tensors from processed cell data
    Each voxel at (x, y, layer) has energy feature
    No artificial alignment between layers
    """
    # Create spatial dictionary for 3D coordinates
    spatial_dict = {}
    for i in range(len(e_valid)):
        spatial_key = (x_idx[i], y_idx[i], l_idx[i])
        if spatial_key in spatial_dict:
            spatial_dict[spatial_key] += e_valid[i]  # Sum energies if multiple cells map to same voxel
        else:
            spatial_dict[spatial_key] = e_valid[i]

    num_points = len(spatial_dict)
    if num_points == 0:
        empty_features = torch.zeros((0, 1), dtype=torch.float32)
        empty_indices = torch.zeros((0, 3), dtype=torch.int32)
        return empty_features, empty_indices, 0

    # Build tensors
    features = torch.zeros((num_points, 1), dtype=torch.float32)  # Single energy channel
    indices = torch.zeros((num_points, 3), dtype=torch.int32)     # 3D coordinates

    for i, ((x_pos, y_pos, l_pos), energy) in enumerate(spatial_dict.items()):
        indices[i, 0] = x_pos
        indices[i, 1] = y_pos  
        indices[i, 2] = l_pos
        features[i, 0] = energy
    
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
    parser.add_argument(
        "--norm",
        dest="normalization",
        default="cluster",
        choices=["cluster", "max_cell", "raw"],
        help="Energy normalization method",
    )
    parser.add_argument("--grid-size", dest="grid_size", type=int, default=64, help="Grid size for calorimeter data")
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
    parser.add_argument(
        "--format",
        dest="format_type", 
        default="2d",
        choices=["2d", "3d"],
        help="SpConv format: '2d' (layers as channels) or '3d' (true 3D coordinates)"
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
        preprocess_dataset(
            args.test_path,
            test_out_path,
            normalization=args.normalization,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            max_events=args.max_events,
            n_layers=args.n_layers,
            format_type=args.format_type, 
            grid_size=args.grid_size, 
        )

    else:
        # Process all datasets in order of expected size (largest first)
        print("=== Processing datasets in SpConv 2D format ===")
        print(f"Using {args.n_layers} calorimeter layers as channels")

        # Process training data (largest)
        train_out_path = os.path.join(args.out_dir, "train_data")
        print("\n=== STEP 1/3: Processing training data (largest) ===")
        try:
            preprocess_dataset(
                args.train_path,
                train_out_path,
                normalization=args.normalization,
                batch_size=args.batch_size,
                chunk_size=args.chunk_size,
                max_events=args.max_events,
                n_layers=args.n_layers,
                format_type=args.format_type,
                grid_size=args.grid_size, 
            )
        except Exception as e:
            print(f"Error processing training data: {e}")
            print("Continuing with validation data...")

        # Process validation data
        val_out_path = os.path.join(args.out_dir, "val_data")
        print("\n=== STEP 2/3: Processing validation data ===")
        try:
            preprocess_dataset(
                args.val_path,
                val_out_path,
                normalization=args.normalization,
                batch_size=args.batch_size,
                chunk_size=args.chunk_size,
                max_events=args.max_events,
                n_layers=args.n_layers,
                format_type=args.format_type,
                grid_size=args.grid_size, 
            )
        except Exception as e:
            print(f"Error processing validation data: {e}")
            print("Continuing with test data...")

        # Process test data (smallest)
        test_out_path = os.path.join(args.out_dir, "test_data")
        print("\n=== STEP 3/3: Processing test data (smallest) ===")
        try:
            preprocess_dataset(
                args.test_path,
                test_out_path,
                normalization=args.normalization,
                batch_size=args.batch_size,
                chunk_size=args.chunk_size,
                max_events=args.max_events,
                n_layers=args.n_layers,
                format_type=args.format_type,
                grid_size=args.grid_size, 
            )
        except Exception as e:
            print(f"Error processing test data: {e}")


if __name__ == "__main__":
    main()
