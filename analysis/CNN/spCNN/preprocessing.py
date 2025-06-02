# spconv_preprocessing.py
# Convert existing PyTorch sparse tensors to SpConv format and cache them

import torch
import numpy as np
import os
import json
import time
import argparse


def pytorch_sparse_to_spconv_ss3l(pytorch_sparse_tensor):
    """
    Convert PyTorch sparse COO tensor to SpConv format for SS3L (3 layers only)
    
    Args:
        pytorch_sparse_tensor: torch.sparse_coo_tensor with shape (6, 64, 64)
    
    Returns:
        features: [N, 1] tensor where N is number of non-zero voxels in first 3 layers
        indices: [N, 3] tensor with [layer, x, y] coordinates (batch index added later)
        spatial_shape: (3, 64, 64) - only first 3 layers
        num_points: number of non-zero points
    """
    # Convert to dense first, then back to sparse to ensure coalesced format
    dense = pytorch_sparse_tensor.to_dense()
    
    # Only keep first 3 layers (SS3L)
    dense_3layers = dense[:3, :, :]  # Shape: (3, 64, 64)
    sparse_tensor = dense_3layers.to_sparse()
    
    # Get indices and values
    indices = sparse_tensor.indices()  # Shape: [3, num_nonzero] = [layer, x, y]
    values = sparse_tensor.values()    # Shape: [num_nonzero]
    
    num_points = indices.shape[1]
    if num_points == 0:
        # Handle empty tensors
        empty_features = torch.zeros((0, 1), dtype=torch.float32)
        empty_indices = torch.zeros((0, 3), dtype=torch.int32)  # No batch dim yet
        return empty_features, empty_indices, (3, 64, 64), 0
    
    # SpConv indices: [layer, height, width] (batch index will be added during batching)
    spconv_indices = torch.stack([
        indices[0].int(),  # layer (0-2)
        indices[1].int(),  # x (height)
        indices[2].int()   # y (width) 
    ], dim=1)  # Shape: [num_points, 3]
    
    # Features are just the energy values
    features = values.unsqueeze(1).float()  # Shape: [num_points, 1]
    
    spatial_shape = (3, 64, 64)  # (layers, height, width)
    
    return features, spconv_indices, spatial_shape, num_points


def preprocess_spconv_chunk(input_chunk_path, output_chunk_path, verbose=True):
    """
    Convert a single chunk from PyTorch sparse to SpConv format
    
    Args:
        input_chunk_path: Path to input PyTorch chunk
        output_chunk_path: Path to output SpConv chunk
        verbose: Whether to print progress
    """
    if verbose:
        print(f"Processing chunk: {os.path.basename(input_chunk_path)}")
    
    # Load the original chunk
    chunk_data = torch.load(input_chunk_path, weights_only=False, map_location="cpu")
    
    grids = chunk_data["grids"]
    labels = chunk_data["labels"]
    n_events = len(grids)
    
    # Convert each grid to SpConv format
    spconv_features = []
    spconv_indices = []
    spconv_point_counts = []
    spatial_shape = None
    
    total_points = 0
    empty_events = 0
    
    for i in range(n_events):
        grid = grids[i]
        
        # Handle both sparse and dense grids
        if grid.is_sparse:
            sparse_grid = grid
        else:
            sparse_grid = grid.to_sparse()
        
        # Convert to SpConv format
        features, indices, shape, num_points = pytorch_sparse_to_spconv_ss3l(sparse_grid)
        
        if spatial_shape is None:
            spatial_shape = shape
        
        spconv_features.append(features)
        spconv_indices.append(indices)
        spconv_point_counts.append(num_points)
        total_points += num_points
        
        if num_points == 0:
            empty_events += 1
    
    # Save SpConv chunk
    spconv_chunk_data = {
        "features": spconv_features,  # List of [N_i, 1] tensors
        "indices": spconv_indices,    # List of [N_i, 3] tensors  
        "labels": labels,             # Same as original
        "point_counts": spconv_point_counts,  # Number of points per event
        "spatial_shape": spatial_shape,       # (3, 64, 64)
        "n_events": n_events,
        "total_points": total_points,
        "empty_events": empty_events,
        "original_chunk_info": {
            "chunk_idx": chunk_data.get("chunk_idx", -1),
            "x_min": chunk_data.get("x_min", 0),
            "x_max": chunk_data.get("x_max", 0),
            "y_min": chunk_data.get("y_min", 0),
            "y_max": chunk_data.get("y_max", 0),
            "normalization": chunk_data.get("normalization", "unknown"),
            "grid_size": chunk_data.get("grid_size", 64),
        }
    }
    
    torch.save(spconv_chunk_data, output_chunk_path)
    
    if verbose:
        avg_points = total_points / n_events if n_events > 0 else 0
        print(f"  Converted {n_events} events, {total_points} total points ({avg_points:.1f} avg)")
        print(f"  Empty events: {empty_events}/{n_events} ({empty_events/n_events*100:.1f}%)")
    
    return {
        "n_events": n_events,
        "total_points": total_points,
        "empty_events": empty_events,
        "avg_points_per_event": avg_points
    }


def preprocess_spconv_dataset(input_metadata_path, output_dir, verbose=True):
    """
    Convert entire dataset from PyTorch sparse to SpConv format
    
    Args:
        input_metadata_path: Path to input dataset metadata JSON
        output_dir: Output directory for SpConv chunks and metadata
        verbose: Whether to print progress
    """
    # Load input metadata
    with open(input_metadata_path, 'r') as f:
        input_metadata = json.load(f)
    
    input_base_dir = os.path.dirname(input_metadata_path)
    os.makedirs(output_dir, exist_ok=True)
    
    if verbose:
        print(f"Converting dataset: {os.path.basename(input_metadata_path)}")
        print(f"Input chunks: {len(input_metadata['chunk_files'])}")
        print(f"Output directory: {output_dir}")
    
    # Process each chunk
    output_chunk_files = []
    dataset_stats = {
        "total_events": 0,
        "total_points": 0,
        "empty_events": 0,
        "chunk_stats": []
    }
    
    start_time = time.time()
    
    for i, input_chunk_file in enumerate(input_metadata["chunk_files"]):
        input_chunk_path = os.path.join(input_base_dir, input_chunk_file)
        
        # Create output chunk filename
        base_name = os.path.splitext(input_chunk_file)[0]
        output_chunk_file = f"{base_name}_spconv.pt"
        output_chunk_path = os.path.join(output_dir, output_chunk_file)
        
        # Convert chunk
        chunk_stats = preprocess_spconv_chunk(input_chunk_path, output_chunk_path, verbose)
        
        # Update dataset stats
        dataset_stats["total_events"] += chunk_stats["n_events"]
        dataset_stats["total_points"] += chunk_stats["total_points"]
        dataset_stats["empty_events"] += chunk_stats["empty_events"]
        dataset_stats["chunk_stats"].append(chunk_stats)
        
        output_chunk_files.append(output_chunk_file)
        
        if verbose and (i + 1) % 5 == 0:
            elapsed = time.time() - start_time
            print(f"  Processed {i+1}/{len(input_metadata['chunk_files'])} chunks ({elapsed:.1f}s)")
    
    # Create output metadata
    output_metadata = {
        "n_events": dataset_stats["total_events"],
        "n_chunks": len(output_chunk_files),
        "chunk_size": input_metadata.get("chunk_size", "unknown"),
        "spatial_shape": [3, 64, 64],  # Always 3 layers for SS3L
        "chunk_files": output_chunk_files,
        "preprocessing_info": {
            "source_metadata": input_metadata_path,
            "conversion_time": time.time() - start_time,
            "total_points": dataset_stats["total_points"],
            "empty_events": dataset_stats["empty_events"],
            "avg_points_per_event": dataset_stats["total_points"] / dataset_stats["total_events"],
            "sparsity_percent": dataset_stats["total_points"] / (dataset_stats["total_events"] * 3 * 64 * 64) * 100
        },
        "original_metadata": input_metadata
    }
    
    # Save output metadata
    dataset_name = os.path.splitext(os.path.basename(input_metadata_path))[0]
    output_metadata_path = os.path.join(output_dir, f"{dataset_name}_spconv.json")
    
    with open(output_metadata_path, 'w') as f:
        json.dump(output_metadata, f, indent=2)
    
    total_time = time.time() - start_time
    
    if verbose:
        print(f"\n=== Conversion Complete ===")
        print(f"Processed {dataset_stats['total_events']} events in {total_time:.1f}s")
        print(f"Total sparse points: {dataset_stats['total_points']:,}")
        print(f"Average points per event: {output_metadata['preprocessing_info']['avg_points_per_event']:.1f}")
        print(f"Sparsity: {output_metadata['preprocessing_info']['sparsity_percent']:.3f}%")
        print(f"Empty events: {dataset_stats['empty_events']} ({dataset_stats['empty_events']/dataset_stats['total_events']*100:.1f}%)")
        print(f"Output metadata: {output_metadata_path}")
    
    return output_metadata_path


def process_all_datasets(input_dir, output_dir, verbose=True):
    """
    Find and convert all datasets (train, test, val) in input directory
    
    Args:
        input_dir: Directory containing metadata JSON files
        output_dir: Single output directory for all converted chunks
        verbose: Whether to print progress
    """
    if not os.path.exists(input_dir):
        raise ValueError(f"Input directory does not exist: {input_dir}")
    
    # Find all metadata JSON files
    json_files = []
    for filename in os.listdir(input_dir):
        if filename.endswith('val_data_metadata.json'):
            json_files.append(filename)
    
    if not json_files:
        raise ValueError(f"No metadata JSON files found in {input_dir}")
    
    # Sort to get consistent order (test, train, val typically)
    json_files.sort()
    
    os.makedirs(output_dir, exist_ok=True)
    
    if verbose:
        print(f"=== Processing All Datasets ===")
        print(f"Input directory: {input_dir}")
        print(f"Output directory: {output_dir}")
        print(f"Found {len(json_files)} datasets: {json_files}")
    
    # Process each dataset
    all_output_metadata = {}
    total_start_time = time.time()
    
    for json_file in json_files:
        input_metadata_path = os.path.join(input_dir, json_file)
        dataset_name = os.path.splitext(json_file)[0]  # Remove .json extension
        
        if verbose:
            print(f"\n--- Processing {dataset_name} ---")
        
        # Process this dataset
        output_metadata_path = preprocess_spconv_dataset(
            input_metadata_path, 
            output_dir, 
            verbose=verbose
        )
        
        # Store metadata path for summary
        all_output_metadata[dataset_name] = output_metadata_path
    
    # Create summary metadata file
    total_time = time.time() - total_start_time
    
    summary_metadata = {
        "conversion_summary": {
            "input_directory": input_dir,
            "output_directory": output_dir,
            "datasets_processed": list(all_output_metadata.keys()),
            "total_conversion_time": total_time,
            "conversion_timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        },
        "dataset_metadata_files": all_output_metadata
    }
    
    summary_path = os.path.join(output_dir, "spconv_conversion_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary_metadata, f, indent=2)
    
    if verbose:
        print(f"\n=== All Datasets Converted ===")
        print(f"Total time: {total_time/60:.1f} minutes")
        print(f"Datasets processed: {len(json_files)}")
        print(f"Summary saved to: {summary_path}")
        
        # Print file structure
        print(f"\nOutput directory structure:")
        all_files = os.listdir(output_dir)
        json_files_out = [f for f in all_files if f.endswith('.json')]
        pt_files = [f for f in all_files if f.endswith('.pt')]
        print(f"  JSON metadata files: {len(json_files_out)}")
        print(f"  PyTorch chunk files: {len(pt_files)}")
    
    return summary_path


def main():
    parser = argparse.ArgumentParser(description="Convert PyTorch sparse tensors to SpConv format")
    parser.add_argument("--input-dir", required=True, help="Directory containing metadata JSON files (train, test, val)")
    parser.add_argument("--output-dir", required=True, help="Output directory for all SpConv chunks")
    parser.add_argument("--quiet", action="store_true", help="Suppress verbose output")
    
    args = parser.parse_args()
    
    try:
        summary_path = process_all_datasets(
            args.input_dir,
            args.output_dir,
            verbose=not args.quiet
        )
        print(f"✅ All datasets converted successfully!")
        print(f"Summary: {summary_path}")
        return 0
        
    except Exception as e:
        print(f"❌ Conversion failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())