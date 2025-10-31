#!/usr/bin/env python3
"""
Quick verification that ROC score is preserved in labeled HDF5
"""

import h5py
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import argparse


def verify_roc(h5_path, score_field="cnn_score"):
    """Calculate ROC AUC from CNN scores in HDF5 file."""

    print(f"Loading data from: {h5_path}")

    with h5py.File(h5_path, "r") as f:
        # Load labels and CNN scores
        labels = f["jets"]["truth_label"][:]

        if score_field not in f["jets"].dtype.names:
            print(f"❌ ERROR: Field '{score_field}' not found in HDF5 file")
            print(f"Available fields: {f['jets'].dtype.names}")
            return None

        cnn_scores = f["jets"][score_field][:]

    print(f"\nDataset info:")
    print(f"  Total events: {len(labels)}")
    print(f"  Signal (label=1): {np.sum(labels == 1)}")
    print(f"  Background (label=0): {np.sum(labels == 0)}")
    print(f"  CNN score range: [{cnn_scores.min():.6f}, {cnn_scores.max():.6f}]")

    # Calculate ROC AUC
    roc_auc = roc_auc_score(labels, cnn_scores)

    print(f"\n{'='*60}")
    print(f"ROC AUC Score: {roc_auc:.6f}")
    print(f"{'='*60}")

    if roc_auc >= 0.94:
        print(f"✅ SUCCESS: ROC score preserved (>= 0.94)")
    elif roc_auc >= 0.90:
        print(f"⚠️  WARNING: ROC score slightly degraded but acceptable")
    else:
        print(f"❌ ERROR: ROC score significantly degraded")

    return roc_auc


def main():
    parser = argparse.ArgumentParser(description="Verify ROC score in labeled HDF5")
    parser.add_argument("--input-h5", required=True, help="Path to HDF5 file with CNN scores")
    parser.add_argument("--score-field", default="cnn_score", help="Name of CNN score field")

    args = parser.parse_args()

    verify_roc(args.input_h5, args.score_field)


if __name__ == "__main__":
    main()
