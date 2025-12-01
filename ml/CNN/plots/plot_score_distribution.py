#!/usr/bin/env python3
"""Plot CNN score distribution by truth label."""

import h5py
import matplotlib.pyplot as plt
import numpy as np

# Load data
h5_path = '/eos/user/a/azamer/data/h5/CNNlabelled.h5'

print(f"Loading data from {h5_path}...")
with h5py.File(h5_path, 'r') as f:
    print(f"Available top-level keys: {list(f.keys())}")

    # Check if jets is a dataset with structured fields
    jets_data = f['jets']
    if hasattr(jets_data, 'dtype') and jets_data.dtype.names:
        print(f"Fields in 'jets': {jets_data.dtype.names}")

    # Load truth_label and cnn_score from jets dataset
    truth_labels = f['jets']['truth_label']
    cnn_scores = f['jets']['cnn_score']

print(f"Loaded {len(truth_labels)} events")

# Separate scores by truth label
photon_scores = cnn_scores[truth_labels == 0]
alp_scores = cnn_scores[truth_labels == 1]

print(f"Photons (label=0): {len(photon_scores)} events")
print(f"ALPs (label=1): {len(alp_scores)} events")

# Create plot with appealing color palette
plt.figure(figsize=(10, 6))

# More appealing colors: deep teal for photons, coral/orange for ALPs
photon_color = '#2E86AB'  # Deep teal/blue
alp_color = '#F77F00'     # Vibrant orange/coral

# Plot histograms with 75% opacity and normalized counts
plt.hist(photon_scores, bins=50, color=photon_color, alpha=0.75,
         label=f'Photons (n={len(photon_scores)})', density=False, weights=np.ones(len(photon_scores)) / len(photon_scores))
plt.hist(alp_scores, bins=50, color=alp_color, alpha=0.75,
         label=f'ALPs (n={len(alp_scores)})', density=False, weights=np.ones(len(alp_scores)) / len(alp_scores))

plt.xlabel('CNN Score', fontsize=12)
plt.ylabel('Normalized Fraction', fontsize=12)
plt.title('CNN Score Distribution by Truth Label', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)

# Save plot
output_path = '/eos/home-a/azamer/calo-ml/ml/CNN/score_distribution.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\nPlot saved to: {output_path}")

# Print statistics
print("\nStatistics:")
print(f"Photons - Mean: {np.mean(photon_scores):.4f}, Std: {np.std(photon_scores):.4f}")
print(f"ALPs    - Mean: {np.mean(alp_scores):.4f}, Std: {np.std(alp_scores):.4f}")

plt.show()
