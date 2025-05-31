# preprocess.py
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import time
import os
import argparse
import json


def preprocess_dataset(
    input_h5_path,
    output_pt_path,
    normalization="cluster",
    grid_size=32,
    batch_size=100,
    max_events=None,
    chunk_size=10000,
    verbose=True,
):
    """
    Preprocess HDF5 dataset and save as PyTorch tensors in chunks

    Args:
        input_h5_path: Path to input HDF5 file
        output_pt_path: Path to output PT file
        normalization: Normalization mehod ('cluster', 'max_cell', 'raw')
        grid_size: Size of grid for each dimension
        batch_size: Batch size for processing
        max_events: Maximum number of events to process (None for all)
        chunk_size: Number of events per saved chunk file
        verbose: Whether to print progress
    """
    start_time = time.time()

    if verbose:
        print(f"Preprocessing {input_h5_path} to {output_pt_path}")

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

        current_chunk = []
        current_chunk_labels = []
        chunk_idx = 0

        for batch_idx, batch_start in enumerate(range(0, n_events, batch_size)):
            batch_start_time = time.time()

            batch_end = min(batch_start + batch_size, n_events)

            try:
                # Load batch of events
                consts_batch = h5_file["consts"][batch_start:batch_end]

                # Process each event
                batch_grids = []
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

                    # Create grid
                    grid = create_grid_vectorized(x, y, e, layer, x_bins, y_bins, grid_size)
                    batch_grids.append(grid)

                # Add to current chunk
                current_chunk.extend(batch_grids)
                current_chunk_labels.extend(labels[batch_start:batch_end])

                # Save chunk if it's full or we're at the end
                if len(current_chunk) >= chunk_size or batch_end == n_events:
                    chunk_file = f"{output_dir}/{base_name}_chunk{chunk_idx}.pt"
                    if verbose:
                        print(f"  Saving chunk {chunk_idx} with {len(current_chunk)} events to {chunk_file}")

                    # Convert to tensors
                    try:
                        grids_tensor = torch.stack(current_chunk)
                        labels_tensor = torch.tensor(current_chunk_labels, dtype=torch.float32)

                        # Save chunk
                        torch.save(
                            {
                                "grids": current_chunk,
                                # list of sparse tensors i think
                                "labels": labels_tensor,
                                "chunk_idx": chunk_idx,
                                "x_min": x_min,
                                "x_max": x_max,
                                "y_min": y_min,
                                "y_max": y_max,
                                "normalization": normalization,
                                "grid_size": grid_size,
                                "is_sparse": True,
                                # HEY AZAL NEW LABEL! Backwards compatibility
                            },
                            chunk_file,
                        )

                        # Clear chunk data to free memory
                        current_chunk = []
                        current_chunk_labels = []
                        chunk_idx += 1

                    except RuntimeError as e:
                        print(f"Error saving chunk {chunk_idx}: {e}")
                        print("Trying to save a smaller chunk...")

                        # Try saving half the chunk
                        half_size = len(current_chunk) // 2
                        if half_size > 0:
                            try:
                                grids_tensor = torch.stack(current_chunk[:half_size])
                                labels_tensor = torch.tensor(current_chunk_labels[:half_size], dtype=torch.float32)

                                chunk_file = f"{output_dir}/{base_name}_chunk{chunk_idx}_half.pt"
                                torch.save(
                                    {
                                        "grids": grids_tensor,
                                        "labels": labels_tensor,
                                        "chunk_idx": chunk_idx,
                                        "x_min": x_min,
                                        "x_max": x_max,
                                        "y_min": y_min,
                                        "y_max": y_max,
                                        "normalization": normalization,
                                        "grid_size": grid_size,
                                    },
                                    chunk_file,
                                )

                                print(f"  Saved partial chunk with {half_size} events")

                                # Keep the remaining events
                                current_chunk = current_chunk[half_size:]
                                current_chunk_labels = current_chunk_labels[half_size:]
                                chunk_idx += 1

                            except RuntimeError as e2:
                                print(f"Error saving partial chunk: {e2}")
                                print("Discarding current chunk and continuing...")
                                current_chunk = []
                                current_chunk_labels = []
                                chunk_idx += 1

                # Calculate timing and ETA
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

        # Create metadata file with chunk information
        metadata_file = f"{output_dir}/{base_name}_metadata.json"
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
            "chunk_files": [f"{base_name}_chunk{i}.pt" for i in range(chunk_idx)],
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


def create_grid_vectorized(x, y, e, layer, x_bins, y_bins, grid_size):
    """Vectorized grid creation (faster than iterative approach)"""
    # Filter cells with non-zero energy
    valid = e > 0
    x_valid = x[valid]
    y_valid = y[valid]
    e_valid = e[valid]
    l_valid = layer[valid].astype(int)

    if len(e_valid) == 0:
        # No valid cells, return zeros
        indices = torch.LongTensor([[], [], []])
        values = torch.FloatTensor([])
        return torch.sparse_coo_tensor(indices, values, (6, grid_size, grid_size))

    # Digitize coordinates
    x_idx = np.clip(np.digitize(x_valid, x_bins) - 1, 0, grid_size - 1)
    y_idx = np.clip(np.digitize(y_valid, y_bins) - 1, 0, grid_size - 1)
    l_idx = np.clip(l_valid - 1, 0, 5)


    # it's possible that the way that my way im binning my data up
    # i might be be changing the energy values. 
    # go with the finest binning possible. 
    # can i go down to autoressing to the finest layer where i get the strip information

    # I can set that up through CONDOR and run from there
    # 
    # tes

    # 



    indices = torch.LongTensor(np.vstack([l_idx, x_idx, y_idx]))
    values = torch.FloatTensor(e_valid)
    # Create energy grid with vectorized filling

    sparse_grid = torch.sparse_coo_tensor(indices, values, (6, grid_size, grid_size))
    return sparse_grid


class PreprocessedDataset(Dataset):
    """Dataset for preprocessed data"""

    def __init__(self, pt_file_path):
        print(f"Loading preprocessed data from {pt_file_path}")
        self.data = torch.load(pt_file_path, weights_only=False)
        self.grids = self.data["grids"]
        self.labels = self.data["labels"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.grids[idx], self.labels[idx]


def test_loading_speed(pt_path, batch_size=16, num_batches=50):
    """
    Test loading speed of preprocessed data
    """
    print("\n=== Testing Preprocessed Loading Speed ===")

    # Load preprocessed data
    print(f"Loading preprocessed data from {pt_path}")
    preprocessed_dataset = PreprocessedDataset(pt_path)
    preprocessed_loader = DataLoader(preprocessed_dataset, batch_size=batch_size, shuffle=True)

    # Test preprocessed data loading time
    print(f"\nTesting preprocessed data loading ({num_batches} batches):")
    start_time = time.time()
    for i, (data, labels) in enumerate(preprocessed_loader):
        if i >= num_batches:
            break
        if i % 10 == 0:
            print(f"  Batch {i}/{num_batches} loaded")

    preprocessed_time = time.time() - start_time
    print(f"Preprocessed loading time: {preprocessed_time:.2f}s " f"({preprocessed_time/num_batches:.4f}s per batch)")

    # Compare to your reported original times (0.26s per batch)
    original_time_per_batch = 0.26  # from your timing data
    speedup = original_time_per_batch / (preprocessed_time / num_batches)

    print(f"\nEstimated speedup factor: {speedup:.2f}x compared to original ~0.26s/batch")
    print(f"Estimated training time reduction: {100*(1-1/speedup):.1f}%")

    return {
        "preprocessed_time": preprocessed_time,
        "preprocessed_time_per_batch": preprocessed_time / num_batches,
        "original_time_per_batch": original_time_per_batch,
        "speedup": speedup,
    }


def main():
    parser = argparse.ArgumentParser(description="Preprocess HDF5 datasets for faster loading")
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
    parser.add_argument("--grid-size", dest="grid_size", type=int, default=32, help="Grid size for calorimeter data")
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
        test_out_path = os.path.join(args.out_dir, "test_data")
        preprocess_dataset(
            args.test_path,
            test_out_path,
            normalization=args.normalization,
            grid_size=args.grid_size,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            max_events=args.max_events,
        )
    else:
        # Process all datasets in order of expected size (largest first)
        print("=== Processing datasets in order of size (largest first) ===")

        # Process training data (largest)
        train_out_path = os.path.join(args.out_dir, "train_data")
        print("\n=== STEP 1/3: Processing training data (largest) ===")
        try:
            preprocess_dataset(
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
        val_out_path = os.path.join(args.out_dir, "val_data")
        print("\n=== STEP 2/3: Processing validation data ===")
        try:
            preprocess_dataset(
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
        test_out_path = os.path.join(args.out_dir, "test_data")
        print("\n=== STEP 3/3: Processing test data (smallest) ===")
        try:
            preprocess_dataset(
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
