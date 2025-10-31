#!/usr/bin/env python3
"""
Verify that preprocessed tensor order matches original HDF5 order
If this passes, you can use add_cnn_scores.py safely with sequential mapping
"""

import torch
import numpy as np
import h5py
import argparse
import json
from spCNN.spConvDataset import SpConvDataset, get_dataloader


def verify_sequential_matching(tensor_metadata_path, h5_path, n_check=1000):
    """
    Check if first n_check events match between tensors and HDF5

    Returns:
        True if sequential matching works, False otherwise
    """
    print(f"Loading tensor dataset from: {tensor_metadata_path}")
    print(f"Loading HDF5 from: {h5_path}")

    # Load tensor dataset (with shuffle=False to preserve order)
    dataset = SpConvDataset(tensor_metadata_path, max_chunks_in_memory=2)
    loader = get_dataloader(dataset, batch_size=64, num_workers=0,
                           shuffle=False, device="cpu")

    # Load HDF5 data
    with h5py.File(h5_path, "r") as f:
        h5_labels = f["jets"]["truth_label"][:]
        # h5_masses = f["jets"]["particle_m"][:]
        print(f"HDF5 has {len(h5_labels)} events")

    # Collect tensor data in order
    tensor_labels = []
    tensor_masses = []

    for batch_data in loader:
        _, labels, masses = batch_data
        tensor_labels.extend(labels.cpu().numpy())
        tensor_masses.extend(masses.cpu().numpy())

        if len(tensor_labels) >= n_check:
            break

    tensor_labels = np.array(tensor_labels[:n_check])
    tensor_masses = np.array(tensor_masses[:n_check])
    h5_labels_subset = h5_labels[:n_check]
    # h5_masses_subset = h5_masses[:n_check]

    print(f"\nChecking first {n_check} events...")

    # Check label matching
    labels_match = np.array_equal(tensor_labels, h5_labels_subset)
    label_mismatch_count = np.sum(tensor_labels != h5_labels_subset)

    # Check mass matching (with tolerance for floating point)
    # masses_match = np.allclose(tensor_masses, h5_masses_subset, atol=1e-4)
    # mass_mismatch_count = np.sum(~np.isclose(tensor_masses, h5_masses_subset, atol=1e-4))

    print(f"\nRESULTS:")
    print(f"  Labels match: {labels_match} ({label_mismatch_count} mismatches)")
    # print(f"  Masses match: {masses_match} ({mass_mismatch_count} mismatches)")

    if not labels_match:
        # Show first few mismatches
        mismatches = np.where(tensor_labels != h5_labels_subset)[0][:5]
        print(f"\nFirst label mismatches at indices: {mismatches}")
        for idx in mismatches:
            print(f"  idx {idx}: tensor={tensor_labels[idx]}, h5={h5_labels_subset[idx]}")

    # if not masses_match:
    #     mismatches = np.where(~np.isclose(tensor_masses, h5_masses_subset, atol=1e-4))[0][:5]
    #     print(f"\nFirst mass mismatches at indices: {mismatches}")
    #     for idx in mismatches:
    #         print(f"  idx {idx}: tensor={tensor_masses[idx]:.6f}, h5={h5_masses_subset[idx]:.6f}")

    if labels_match :
        print(f"\n✅ SUCCESS: Sequential matching verified!")
        print(f"   Tensor index i corresponds to HDF5 event i")
        print(f"   You can use add_cnn_scores.py directly")
        return True
    else:
        print(f"\n❌ FAILURE: Sequential matching does not work")
        print(f"   You need to use add_cnn_scores_direct.py with correct preprocessing params")
        return False


def main():
    parser = argparse.ArgumentParser(description="Verify event order matching")
    parser.add_argument("--tensor-metadata", required=True,
                       help="Path to tensor metadata JSON")
    parser.add_argument("--h5-file", required=True,
                       help="Path to original HDF5 file")
    parser.add_argument("--n-check", type=int, default=1000,
                       help="Number of events to check")

    args = parser.parse_args()

    verify_sequential_matching(args.tensor_metadata, args.h5_file, args.n_check)


if __name__ == "__main__":
    main()
