#!/usr/bin/env python
"""
Create 1D eta and phi ROC plots showing CNN performance across detector coordinates.
Bins the data by eta and phi separately, computes AUC in each bin, and creates two line plots.
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import argparse
from pathlib import Path

def compute_bin_auc(y_true, y_score, min_samples=10):
    """
    Compute AUC for a bin, returning NaN if insufficient data or single class.

    Args:
        y_true: True labels
        y_score: Predicted scores
        min_samples: Minimum number of samples required

    Returns:
        AUC score or NaN
    """
    if len(y_true) < min_samples:
        return np.nan

    # Need both classes present
    if len(np.unique(y_true)) < 2:
        return np.nan

    try:
        return roc_auc_score(y_true, y_score)
    except ValueError:
        return np.nan

def create_eta_phi_roc_1d(h5_path, n_bins_eta=400, n_bins_phi=400, min_samples=20, dpi=300):
    """
    Create 1D eta and phi ROC plots side by side.

    Args:
        h5_path: Path to CNNlabelled.h5 file
        n_bins_eta: Number of bins in eta direction
        n_bins_phi: Number of bins in phi direction
        min_samples: Minimum samples per bin to compute AUC
        dpi: DPI for the figure

    Returns:
        fig, axes, eta_results, phi_results
    """
    print(f"Loading data from {h5_path}...")
    with h5py.File(h5_path, 'r') as f:
        jets = f['jets'][:]

        eta = jets['ph_eta']
        phi = jets['ph_phi']
        truth_label = jets['truth_label']
        cnn_score = jets['cnn_score']

    print(f"Loaded {len(eta)} events")
    print(f"Eta range: [{eta.min():.3f}, {eta.max():.3f}]")
    print(f"Phi range: [{phi.min():.3f}, {phi.max():.3f}]")
    print(f"Label distribution: {np.bincount(truth_label.astype(int))}")
    print(f"CNN score range: [{cnn_score.min():.4f}, {cnn_score.max():.4f}]")

    # Define bins using quantiles for uniform sample distribution
    eta_bins = np.quantile(eta, np.linspace(0, 1, n_bins_eta + 1))
    phi_bins = np.quantile(phi, np.linspace(0, 1, n_bins_phi + 1))

    # Ensure unique bin edges (can have duplicates with quantiles)
    eta_bins = np.unique(eta_bins)
    phi_bins = np.unique(phi_bins)

    n_bins_eta = len(eta_bins) - 1
    n_bins_phi = len(phi_bins) - 1

    print(f"Using {n_bins_eta} eta bins and {n_bins_phi} phi bins (after ensuring uniqueness)")

    # Initialize arrays for AUC and sample counts
    eta_auc = np.full(n_bins_eta, np.nan)
    eta_counts = np.zeros(n_bins_eta, dtype=int)
    phi_auc = np.full(n_bins_phi, np.nan)
    phi_counts = np.zeros(n_bins_phi, dtype=int)

    print(f"\nComputing AUC vs eta ({n_bins_eta} bins)...")
    # Compute AUC for each eta bin
    for i in range(n_bins_eta):
        eta_mask = (eta >= eta_bins[i]) & (eta < eta_bins[i+1])
        n_samples = eta_mask.sum()
        eta_counts[i] = n_samples

        if n_samples >= min_samples:
            y_true = truth_label[eta_mask]
            y_score = cnn_score[eta_mask]
            eta_auc[i] = compute_bin_auc(y_true, y_score, min_samples)

    print(f"Computing AUC vs phi ({n_bins_phi} bins)...")
    # Compute AUC for each phi bin
    for i in range(n_bins_phi):
        phi_mask = (phi >= phi_bins[i]) & (phi < phi_bins[i+1])
        n_samples = phi_mask.sum()
        phi_counts[i] = n_samples

        if n_samples >= min_samples:
            y_true = truth_label[phi_mask]
            y_score = cnn_score[phi_mask]
            phi_auc[i] = compute_bin_auc(y_true, y_score, min_samples)

    # Print statistics
    valid_eta_aucs = eta_auc[~np.isnan(eta_auc)]
    valid_phi_aucs = phi_auc[~np.isnan(phi_auc)]

    print(f"\nEta Results:")
    print(f"  Bins with sufficient data: {len(valid_eta_aucs)}/{n_bins_eta}")
    print(f"  AUC range: [{valid_eta_aucs.min():.4f}, {valid_eta_aucs.max():.4f}]")
    print(f"  Mean AUC: {valid_eta_aucs.mean():.4f} ± {valid_eta_aucs.std():.4f}")
    print(f"  Sample count per bin: min={eta_counts[eta_counts>0].min()}, max={eta_counts.max()}")

    print(f"\nPhi Results:")
    print(f"  Bins with sufficient data: {len(valid_phi_aucs)}/{n_bins_phi}")
    print(f"  AUC range: [{valid_phi_aucs.min():.4f}, {valid_phi_aucs.max():.4f}]")
    print(f"  Mean AUC: {valid_phi_aucs.mean():.4f} ± {valid_phi_aucs.std():.4f}")
    print(f"  Sample count per bin: min={phi_counts[phi_counts>0].min()}, max={phi_counts.max()}")

    # Create figure with two subplots side by side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=dpi)

    # Determine common y-axis limits based on data range
    all_valid_aucs = np.concatenate([valid_eta_aucs, valid_phi_aucs])
    y_min = max(0.5, all_valid_aucs.min() - 0.05)
    y_max = min(1.0, all_valid_aucs.max() + 0.02)

    # Calculate median sample counts for title
    eta_median_samples = int(np.median(eta_counts[eta_counts > 0]))
    phi_median_samples = int(np.median(phi_counts[phi_counts > 0]))

    # Plot 1: AUC vs eta
    eta_centers = (eta_bins[:-1] + eta_bins[1:]) / 2
    # Filter out NaN values to create continuous line
    valid_eta_mask = ~np.isnan(eta_auc)
    ax1.plot(eta_centers[valid_eta_mask], eta_auc[valid_eta_mask], 'o-', linewidth=2, markersize=4, color='#2E86AB', markerfacecolor='#2E86AB')
    ax1.set_xlabel('η', fontsize=16, fontweight='bold')
    ax1.set_ylabel('AUC', fontsize=16, fontweight='bold')
    ax1.set_title(f'CNN Performance vs η (median {eta_median_samples} samples/bin)', fontsize=18, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax1.tick_params(labelsize=13)
    ax1.set_ylim([y_min, y_max])

    # Set x-axis ticks in terms of π for eta
    ax1.set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
    ax1.set_xticklabels(['-π', '-π/2', '0', 'π/2', 'π'])

    # Add mean line for eta
    if len(valid_eta_aucs) > 0:
        mean_auc = valid_eta_aucs.mean()
        ax1.axhline(y=mean_auc, color='green', linestyle=':', linewidth=1.5, alpha=0.7,
                   label=f'Mean AUC={mean_auc:.3f}')
        ax1.legend(fontsize=12)

    # Plot 2: AUC vs phi
    phi_centers = (phi_bins[:-1] + phi_bins[1:]) / 2
    # Filter out NaN values to create continuous line
    valid_phi_mask = ~np.isnan(phi_auc)
    ax2.plot(phi_centers[valid_phi_mask], phi_auc[valid_phi_mask], 'o-', linewidth=2, markersize=4, color='#A23B72', markerfacecolor='#A23B72')
    ax2.set_xlabel('φ', fontsize=16, fontweight='bold')
    ax2.set_ylabel('AUC', fontsize=16, fontweight='bold')
    ax2.set_title(f'CNN Performance vs φ (median {phi_median_samples} samples/bin)', fontsize=18, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax2.tick_params(labelsize=13)
    ax2.set_ylim([y_min, y_max])

    # Set x-axis ticks in terms of π
    ax2.set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
    ax2.set_xticklabels(['-π', '-π/2', '0', 'π/2', 'π'])

    # Add mean line for phi
    if len(valid_phi_aucs) > 0:
        mean_auc = valid_phi_aucs.mean()
        ax2.axhline(y=mean_auc, color='green', linestyle=':', linewidth=1.5, alpha=0.7,
                   label=f'Mean AUC={mean_auc:.3f}')
        ax2.legend(fontsize=12)

    plt.tight_layout()

    return fig, (ax1, ax2), (eta_auc, eta_counts, eta_bins), (phi_auc, phi_counts, phi_bins)

def main():
    parser = argparse.ArgumentParser(description='Create 1D eta and phi ROC plots')
    parser.add_argument('--input', type=str,
                        default='/eos/user/a/azamer/data/h5/CNNlabelled.h5',
                        help='Path to CNNlabelled.h5 file')
    parser.add_argument('--eta-bins', type=int, default=None,
                        help='Number of bins in eta direction (quantile-based)')
    parser.add_argument('--phi-bins', type=int, default=None,
                        help='Number of bins in phi direction (quantile-based)')
    parser.add_argument('--samples-per-bin', type=int, default=100,
                        help='Target number of samples per bin (used if --eta-bins/--phi-bins not specified)')
    parser.add_argument('--min-samples', type=int, default=20,
                        help='Minimum samples per bin to compute AUC')
    parser.add_argument('--output', type=str, default='eta_phi_roc_1d.png',
                        help='Output filename')
    parser.add_argument('--dpi', type=int, default=300,
                        help='DPI for output image')

    args = parser.parse_args()

    # Calculate bins from samples-per-bin if not explicitly specified
    if args.eta_bins is None or args.phi_bins is None:
        # Quick count to determine number of events
        with h5py.File(args.input, 'r') as f:
            n_events = len(f['jets'])

        if args.eta_bins is None:
            args.eta_bins = n_events // args.samples_per_bin
        if args.phi_bins is None:
            args.phi_bins = n_events // args.samples_per_bin

        print(f"Calculated bins for {n_events} events with target {args.samples_per_bin} samples/bin:")
        print(f"  eta_bins = {args.eta_bins}")
        print(f"  phi_bins = {args.phi_bins}\n")

    # Create the plot
    fig, axes, eta_results, phi_results = create_eta_phi_roc_1d(
        args.input,
        n_bins_eta=args.eta_bins,
        n_bins_phi=args.phi_bins,
        min_samples=args.min_samples,
        dpi=args.dpi
    )

    # Save figure
    output_path = Path(args.output)
    fig.savefig(output_path, dpi=args.dpi, bbox_inches='tight')
    print(f"\nSaved plot to {output_path}")

    # Save data
    eta_auc, eta_counts, eta_bins = eta_results
    phi_auc, phi_counts, phi_bins = phi_results
    data_path = output_path.with_suffix('.npz')
    np.savez(data_path,
             eta_auc=eta_auc, eta_counts=eta_counts, eta_bins=eta_bins,
             phi_auc=phi_auc, phi_counts=phi_counts, phi_bins=phi_bins)
    print(f"Saved data to {data_path}")

    plt.show()

if __name__ == '__main__':
    main()
