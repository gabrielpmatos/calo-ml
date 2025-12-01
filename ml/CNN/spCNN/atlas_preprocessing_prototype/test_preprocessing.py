"""
Test ATLAS Preprocessing
=========================

Quick validation script to test the unbinned preprocessing on a small sample
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from atlas_preprocess_unbinned import preprocess_atlas_dataset
import torch
import json
import numpy as np


def test_preprocessing(max_events=1000):
    """
    Test preprocessing on small sample and print statistics
    """
    print("="*70)
    print("ATLAS PREPROCESSING TEST")
    print("="*70)

    # Use test file (smallest)
    input_file = "/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/ATLAS-test/photon_h2yy_s2a4y_TEST.h5"
    output_dir = "./atlas_test_output"

    print(f"\nInput: {input_file}")
    print(f"Output: {output_dir}")
    print(f"Processing {max_events} events...\n")

    # Run preprocessing
    result = preprocess_atlas_dataset(
        input_h5_path=input_file,
        output_pt_path=os.path.join(output_dir, "test_data"),
        batch_size=100,
        max_events=max_events,
        chunk_size=10000,
        verbose=True,
        n_layers=3,
        grid_size=1000
    )

    print("\n" + "="*70)
    print("PREPROCESSING COMPLETE - ANALYZING RESULTS")
    print("="*70)

    # Load and analyze first chunk
    metadata_file = result["metadata_file"]
    with open(metadata_file, "r") as f:
        metadata = json.load(f)

    print(f"\nMetadata:")
    print(f"  Total events: {metadata['n_events']}")
    print(f"  Chunks: {metadata['n_chunks']}")
    print(f"  Spatial shape: {metadata['spatial_shape']}")
    print(f"  Feature channels: {metadata['n_channels']}")
    print(f"  Format: {metadata['format']}")

    # Load first chunk for analysis
    chunk_file = os.path.join(output_dir, metadata['chunk_files'][0])
    print(f"\nLoading chunk: {chunk_file}")
    chunk_data = torch.load(chunk_file, weights_only=False)

    print(f"\nChunk statistics:")
    print(f"  Events in chunk: {chunk_data['n_events']}")
    print(f"  Total points (cells): {chunk_data['total_points']}")
    print(f"  Empty events: {chunk_data['empty_events']}")
    print(f"  Avg points/event: {chunk_data['total_points'] / chunk_data['n_events']:.1f}")

    # Analyze a few events
    print(f"\n" + "="*70)
    print("SAMPLE EVENT ANALYSIS")
    print("="*70)

    for i in range(min(5, len(chunk_data['features']))):
        features = chunk_data['features'][i]
        indices = chunk_data['indices'][i]
        label = chunk_data['labels'][i]
        n_points = chunk_data['point_counts'][i]

        print(f"\nEvent {i}:")
        print(f"  Label: {label.item():.0f}")
        print(f"  Cells: {n_points}")

        if n_points > 0:
            # Analyze features
            features_np = features.numpy()
            E_L0 = features_np[:, 0]
            E_L1 = features_np[:, 1]
            E_L2 = features_np[:, 2]
            eta_vals = features_np[:, 3]
            phi_vals = features_np[:, 4]

            print(f"  Energy per layer:")
            print(f"    Layer 0: {np.sum(E_L0 > 0)} cells, total E = {np.sum(E_L0):.2e}")
            print(f"    Layer 1: {np.sum(E_L1 > 0)} cells, total E = {np.sum(E_L1):.2e}")
            print(f"    Layer 2: {np.sum(E_L2 > 0)} cells, total E = {np.sum(E_L2):.2e}")

            print(f"  Coordinate ranges:")
            print(f"    Eta: [{eta_vals.min():.4f}, {eta_vals.max():.4f}]")
            print(f"    Phi: [{phi_vals.min():.4f}, {phi_vals.max():.4f}]")

            # Analyze indices
            indices_np = indices.numpy()
            eta_idx = indices_np[:, 0]
            phi_idx = indices_np[:, 1]
            print(f"  Index ranges:")
            print(f"    Eta bins: [{eta_idx.min()}, {eta_idx.max()}]")
            print(f"    Phi bins: [{phi_idx.min()}, {phi_idx.max()}]")

            # Check for duplicates (should be none with unbinned approach)
            unique_positions = len(np.unique(indices_np, axis=0))
            print(f"  Unique positions: {unique_positions}/{n_points} ", end="")
            if unique_positions == n_points:
                print("✓ (all cells separate)")
            else:
                print(f"✗ WARNING: {n_points - unique_positions} cells share positions!")

    # Overall statistics
    print(f"\n" + "="*70)
    print("OVERALL STATISTICS")
    print("="*70)

    all_point_counts = chunk_data['point_counts']
    print(f"\nCells per event:")
    print(f"  Mean: {np.mean(all_point_counts):.1f}")
    print(f"  Median: {np.median(all_point_counts):.1f}")
    print(f"  Min: {np.min(all_point_counts)}")
    print(f"  Max: {np.max(all_point_counts)}")
    print(f"  Std: {np.std(all_point_counts):.1f}")

    # Feature statistics
    print(f"\nFeature value ranges across all events:")
    all_features = []
    for i in range(len(chunk_data['features'])):
        if chunk_data['point_counts'][i] > 0:
            all_features.append(chunk_data['features'][i].numpy())

    if len(all_features) > 0:
        all_features_concat = np.concatenate(all_features, axis=0)
        for ch_idx, ch_name in enumerate(['E_L0', 'E_L1', 'E_L2', 'eta', 'phi']):
            ch_vals = all_features_concat[:, ch_idx]
            if ch_idx < 3:  # Energy channels
                non_zero = ch_vals[ch_vals > 0]
                if len(non_zero) > 0:
                    print(f"  {ch_name}: {len(non_zero)} non-zero, range [{non_zero.min():.2e}, {non_zero.max():.2e}]")
                else:
                    print(f"  {ch_name}: 0 non-zero cells")
            else:  # Coordinate channels
                print(f"  {ch_name}: range [{ch_vals.min():.4f}, {ch_vals.max():.4f}]")

    # Label distribution
    labels = chunk_data['labels'].numpy()
    unique_labels, counts = np.unique(labels, return_counts=True)
    print(f"\nLabel distribution:")
    for label, count in zip(unique_labels, counts):
        print(f"  Label {int(label)}: {count} events ({100*count/len(labels):.1f}%)")

    print(f"\n" + "="*70)
    print("TEST COMPLETE")
    print("="*70)
    print(f"\nPreprocessed data saved to: {output_dir}")
    print(f"Metadata: {metadata_file}")
    print(f"\nNext steps:")
    print(f"  1. Review statistics above to verify correctness")
    print(f"  2. Check that cells per event matches expectations (~79 avg)")
    print(f"  3. Verify no duplicate positions (unbinned approach)")
    print(f"  4. If all looks good, run on full dataset")
    print(f"  5. Update model: change first conv layer from 3 to 5 input channels")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Test ATLAS preprocessing")
    parser.add_argument("--max-events", type=int, default=1000,
                       help="Number of events to process for test")
    args = parser.parse_args()

    test_preprocessing(max_events=args.max_events)
