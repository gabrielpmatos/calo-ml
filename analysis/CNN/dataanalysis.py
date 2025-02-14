import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns
from typing import Dict, List


class CalorimeterDataAnalyzer:
    """Analyzer for calorimeter data distributions and characteristics"""

    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        """
        Initialize analyzer with dataset

        Args:
            X: Tensor of shape (n_events, n_layers, height, width)
            y: Tensor of shape (n_events,) with binary labels
        """
        self.X = X
        self.y = y
        self.n_layers = X.shape[1]

    def analyze_class_balance(self) -> Dict[str, float]:
        """Analyze class distribution"""
        class_counts = torch.bincount(self.y.long())
        class_fractions = class_counts / len(self.y)

        return {"class_counts": class_counts.tolist(), "class_fractions": class_fractions.tolist()}

    def analyze_layer_statistics(self) -> Dict[str, Dict[str, List[float]]]:
        """Compute per-layer statistics"""
        stats = {"photon": {}, "non_photon": {}}

        for label, label_name in [(0, "photon"), (1, "non_photon")]:
            mask = self.y == label
            X_class = self.X[mask]

            # Per-layer statistics
            layer_energies = X_class.sum(dim=(2, 3))  # Sum over spatial dimensions

            stats[label_name] = {
                "mean_energy": layer_energies.mean(dim=0).tolist(),
                "std_energy": layer_energies.std(dim=0).tolist(),
                "sparsity": [(X_class[:, i] == 0).float().mean().item() for i in range(self.n_layers)],
                "max_energy": layer_energies.max(dim=0)[0].tolist(),
            }

        return stats

    def analyze_shower_shapes(self) -> Dict[str, Dict[str, List[float]]]:
        """Analyze shower shape characteristics"""
        shapes = {"photon": {}, "non_photon": {}}

        for label, label_name in [(0, "photon"), (1, "non_photon")]:
            mask = self.y == label
            X_class = self.X[mask]

            # Calculate shower width (energy-weighted standard deviation)
            x_coords = torch.arange(self.X.shape[2]).float()
            y_coords = torch.arange(self.X.shape[3]).float()

            # Energy weighted positions
            x_mean = torch.sum(X_class * x_coords.view(1, 1, -1, 1), dim=(2, 3))
            x_mean = x_mean / (torch.sum(X_class, dim=(2, 3)) + 1e-8)

            y_mean = torch.sum(X_class * y_coords.view(1, 1, 1, -1), dim=(2, 3))
            y_mean = y_mean / (torch.sum(X_class, dim=(2, 3)) + 1e-8)

            shapes[label_name] = {
                "x_width_mean": x_mean.mean(dim=0).tolist(),
                "y_width_mean": y_mean.mean(dim=0).tolist(),
                "x_width_std": x_mean.std(dim=0).tolist(),
                "y_width_std": y_mean.std(dim=0).tolist(),
            }

        return shapes

    def analyze_correlations(self) -> Dict[str, List[float]]:
        """Analyze layer-to-layer correlations"""
        layer_energies = self.X.sum(dim=(2, 3))  # Shape: (n_events, n_layers)
        corr_matrix = torch.corrcoef(layer_energies.T)

        return {"correlation_matrix": corr_matrix.tolist()}

    def generate_report(self) -> Dict:
        """Generate comprehensive analysis report"""
        report = {
            "class_distribution": self.analyze_class_balance(),
            "layer_statistics": self.analyze_layer_statistics(),
            "shower_shapes": self.analyze_shower_shapes(),
            "layer_correlations": self.analyze_correlations(),
        }

        # Add basic dataset statistics
        report["dataset_info"] = {
            "n_samples": len(self.X),
            "n_layers": self.n_layers,
            "spatial_dims": (self.X.shape[2], self.X.shape[3]),
        }

        return report


def plot_analysis_results(report: Dict, save_dir: Path):
    """Create visualization plots from analysis results"""
    save_dir.mkdir(exist_ok=True)

    # 1. Class Distribution
    plt.figure(figsize=(8, 6))
    plt.bar(["Photon", "Non-Photon"], report["class_distribution"]["class_fractions"])
    plt.title("Class Distribution")
    plt.ylabel("Fraction of Events")
    plt.savefig(save_dir / "class_distribution.png")
    plt.close()

    # 2. Layer Energy Distributions
    plt.figure(figsize=(12, 6))
    x = np.arange(report["dataset_info"]["n_layers"])
    width = 0.35

    stats = report["layer_statistics"]
    plt.bar(x - width / 2, stats["photon"]["mean_energy"], width, label="Photon")
    plt.bar(x + width / 2, stats["non_photon"]["mean_energy"], width, label="Non-Photon")

    plt.xlabel("Layer")
    plt.ylabel("Mean Energy")
    plt.title("Mean Energy Distribution by Layer")
    plt.legend()
    plt.savefig(save_dir / "layer_energies.png")
    plt.close()

    # 3. Layer Correlations Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(report["layer_correlations"]["correlation_matrix"], annot=True, cmap="coolwarm", center=0)
    plt.title("Layer-to-Layer Energy Correlations")
    plt.savefig(save_dir / "layer_correlations.png")
    plt.close()

    # 4. Shower Shape Comparison
    shapes = report["shower_shapes"]
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(shapes["photon"]["x_width_mean"], label="Photon")
    plt.plot(shapes["non_photon"]["x_width_mean"], label="Non-Photon")
    plt.title("X-Width Distribution")
    plt.xlabel("Layer")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(shapes["photon"]["y_width_mean"], label="Photon")
    plt.plot(shapes["non_photon"]["y_width_mean"], label="Non-Photon")
    plt.title("Y-Width Distribution")
    plt.xlabel("Layer")
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_dir / "shower_shapes.png")
    plt.close()


class EnhancedCalorimeterAnalyzer:
    """Analyzes calorimeter data with focus on shower characteristics"""

    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        """
        Initialize analyzer with dataset

        Args:
            X: Tensor of shape (n_events, 6, height, width)
            y: Binary labels tensor
        """
        self.X = X.float()
        self.y = y.float()
        self.n_layers = X.shape[1]
        self.spatial_dims = (X.shape[2], X.shape[3])

    def analyze_sparsity_patterns(self) -> Dict[str, Dict[str, List[float]]]:
        """Analyze sparsity and energy patterns per layer"""
        patterns = {"photon": {}, "pi0": {}}

        for label, name in [(0.0, "photon"), (1.0, "pi0")]:
            mask = self.y == label
            X_class = self.X[mask]

            # Layer-wise analysis
            layer_stats = {"sparsity": [], "mean_energy": [], "max_energy": [], "active_cells": []}

            for layer in range(self.n_layers):
                layer_data = X_class[:, layer]

                # Sparsity calculation
                nonzero_mask = layer_data != 0
                sparsity = 1.0 - nonzero_mask.float().mean().item()
                layer_stats["sparsity"].append(sparsity)

                # Energy statistics
                if nonzero_mask.any():
                    layer_stats["mean_energy"].append(layer_data[nonzero_mask].mean().item())
                    layer_stats["max_energy"].append(layer_data.max().item())
                    layer_stats["active_cells"].append(nonzero_mask.sum().item() / len(mask))
                else:
                    layer_stats["mean_energy"].append(0.0)
                    layer_stats["max_energy"].append(0.0)
                    layer_stats["active_cells"].append(0.0)

            patterns[name] = layer_stats
            patterns[name]["total_events"] = int(mask.sum().item())

        return patterns

    def analyze_energy_profiles(self) -> Dict[str, Dict[str, List[float]]]:
        """Analyze longitudinal and transverse energy profiles"""
        profiles = {"photon": {}, "pi0": {}}

        for label, name in [(0.0, "photon"), (1.0, "pi0")]:
            mask = self.y == label
            X_class = self.X[mask]

            # Longitudinal profile (energy per layer)
            longitudinal = []
            transverse_spread = []

            for layer in range(self.n_layers):
                layer_data = X_class[:, layer]

                # Total energy per layer
                layer_energy = layer_data.sum(dim=(1, 2))
                longitudinal.append({"mean": layer_energy.mean().item(), "std": layer_energy.std().item()})

                # Transverse spread (RMS of energy distribution)
                if layer_data.sum() > 0:
                    # Create coordinate grids
                    h, w = self.spatial_dims
                    y_coords = torch.arange(h).float() - h / 2
                    x_coords = torch.arange(w).float() - w / 2

                    # Calculate energy-weighted RMS
                    energy_sum = layer_data.sum(dim=(1, 2), keepdim=True)
                    mask = energy_sum.squeeze() > 0

                    if mask.any():
                        weighted_data = layer_data[mask]
                        energy_sum = energy_sum[mask]

                        # X spread
                        weighted_x = (weighted_data * x_coords.view(1, 1, -1)).sum(dim=2)
                        x_mean = weighted_x.sum(dim=1) / energy_sum.squeeze()
                        x_rms = (
                            torch.sqrt(
                                (
                                    (weighted_data * (x_coords.view(1, 1, -1) - x_mean.view(-1, 1, 1)) ** 2).sum(
                                        dim=(1, 2)
                                    )
                                    / energy_sum.squeeze()
                                )
                            )
                            .mean()
                            .item()
                        )

                        # Y spread
                        weighted_y = (weighted_data * y_coords.view(1, -1, 1)).sum(dim=1)
                        y_mean = weighted_y.sum(dim=1) / energy_sum.squeeze()
                        y_rms = (
                            torch.sqrt(
                                (
                                    (weighted_data * (y_coords.view(1, -1, 1) - y_mean.view(-1, 1, 1)) ** 2).sum(
                                        dim=(1, 2)
                                    )
                                    / energy_sum.squeeze()
                                )
                            )
                            .mean()
                            .item()
                        )

                        transverse_spread.append({"x_rms": x_rms, "y_rms": y_rms})
                    else:
                        transverse_spread.append({"x_rms": 0.0, "y_rms": 0.0})
                else:
                    transverse_spread.append({"x_rms": 0.0, "y_rms": 0.0})

            profiles[name] = {"longitudinal": longitudinal, "transverse": transverse_spread}

        return profiles


def run_analysis(X: torch.Tensor, y: torch.Tensor, save_dir: Path) -> Dict:
    """Run comprehensive analysis and save visualizations"""
    analyzer = EnhancedCalorimeterAnalyzer(X, y)
    save_dir.mkdir(exist_ok=True)

    # Run analyses
    sparsity = analyzer.analyze_sparsity_patterns()
    profiles = analyzer.analyze_energy_profiles()

    # Visualization
    layers = range(analyzer.n_layers)

    # Sparsity and energy patterns
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Sparsity plot
    for name in ["photon", "pi0"]:
        axes[0, 0].plot(layers, sparsity[name]["sparsity"], marker="o", label=f"{name.capitalize()}")
    axes[0, 0].set_xlabel("Layer")
    axes[0, 0].set_ylabel("Sparsity Ratio")
    axes[0, 0].set_title("Layer Sparsity Patterns")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Mean energy plot
    for name in ["photon", "pi0"]:
        axes[0, 1].plot(layers, sparsity[name]["mean_energy"], marker="s", label=f"{name.capitalize()}")
    axes[0, 1].set_xlabel("Layer")
    axes[0, 1].set_ylabel("Mean Energy (Active Cells)")
    axes[0, 1].set_title("Layer Energy Distribution")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Longitudinal profile
    for name in ["photon", "pi0"]:
        mean_energy = [layer["mean"] for layer in profiles[name]["longitudinal"]]
        std_energy = [layer["std"] for layer in profiles[name]["longitudinal"]]
        axes[1, 0].errorbar(layers, mean_energy, yerr=std_energy, marker="o", label=f"{name.capitalize()}")
    axes[1, 0].set_xlabel("Layer")
    axes[1, 0].set_ylabel("Total Layer Energy")
    axes[1, 0].set_title("Longitudinal Shower Profile")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Transverse spread
    for name in ["photon", "pi0"]:
        x_rms = [layer["x_rms"] for layer in profiles[name]["transverse"]]
        y_rms = [layer["y_rms"] for layer in profiles[name]["transverse"]]
        axes[1, 1].plot(layers, x_rms, marker="o", label=f"{name.capitalize()} (X)")
        axes[1, 1].plot(layers, y_rms, marker="s", label=f"{name.capitalize()} (Y)")
    axes[1, 1].set_xlabel("Layer")
    axes[1, 1].set_ylabel("RMS Spread")
    axes[1, 1].set_title("Transverse Shower Spread")
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(save_dir / "shower_analysis.png")
    plt.close()

    return {"sparsity": sparsity, "profiles": profiles}
