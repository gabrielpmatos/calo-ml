#!/usr/bin/env python3
"""
Calorimeter Dataset Analysis Script

This script analyzes HDF5 data from a calorimeter dataset to inform 
CNN architecture decisions for particle classification.
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm
import pandas as pd
from tqdm import tqdm
import torch
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc
import os
import argparse
import time
import json
from pathlib import Path
import gc

def setup_output_dir(output_dir):
    """Create output directory and subdirectories for plots and data"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Create subdirectories
    for subdir in ['plots', 'data', 'plots/events', 'plots/distributions', 'plots/layers']:
        os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)
        
    return output_dir

def save_plot(fig, output_dir, filename, close=True):
    """Save a matplotlib figure to the plots directory"""
    plot_path = os.path.join(output_dir, 'plots', filename)
    fig.savefig(plot_path, bbox_inches='tight', dpi=150)
    print(f"Saved plot: {plot_path}")
    
    if close:
        plt.close(fig)

def save_csv(df, output_dir, filename):
    """Save a pandas DataFrame to the data directory"""
    data_path = os.path.join(output_dir, 'data', filename)
    df.to_csv(data_path, index=False)
    print(f"Saved data: {data_path}")

def explore_hdf5_structure(file_path, output_dir):
    """
    Explore the structure of an HDF5 file and save its hierarchy
    """
    print(f"Exploring HDF5 file: {file_path}")
    structure = {"groups": {}, "datasets": {}}
    
    def collect_structure(name, obj):
        if isinstance(obj, h5py.Dataset):
            structure["datasets"][name] = {
                "shape": obj.shape,
                "dtype": str(obj.dtype),
                "attributes": {k: str(v) for k, v in obj.attrs.items()}
            }
        elif isinstance(obj, h5py.Group):
            structure["groups"][name] = {
                "attributes": {k: str(v) for k, v in obj.attrs.items()}
            }
    
    with h5py.File(file_path, 'r') as f:
        f.visititems(collect_structure)
    
    # Save structure to JSON file
    with open(os.path.join(output_dir, 'data', 'hdf5_structure.json'), 'w') as f:
        json.dump(structure, f, indent=2)
    
    # Also save a more readable text version
    with open(os.path.join(output_dir, 'data', 'hdf5_structure.txt'), 'w') as f:
        f.write(f"Structure of {file_path}:\n\n")
        f.write("Groups:\n")
        for name, info in structure["groups"].items():
            f.write(f"  {name}\n")
            if info["attributes"]:
                f.write("    Attributes:\n")
                for k, v in info["attributes"].items():
                    f.write(f"      {k}: {v}\n")
        
        f.write("\nDatasets:\n")
        for name, info in structure["datasets"].items():
            f.write(f"  {name}: Shape {info['shape']}, Type: {info['dtype']}\n")
            if info["attributes"]:
                f.write("    Attributes:\n")
                for k, v in info["attributes"].items():
                    f.write(f"      {k}: {v}\n")
    
    print(f"Saved HDF5 structure to {os.path.join(output_dir, 'data')}")

def get_sample_event(file_path, event_idx=0):
    """
    Get a sample event from the HDF5 file for detailed examination
    """
    with h5py.File(file_path, 'r') as f:
        event = {}
        
        # Get 'jets' data
        if 'jets' in f:
            jets = {}
            for key in f['jets'].dtype.names:
                jets[key] = f['jets'][key][event_idx]
            event['jets'] = jets
            
        # Get 'consts' data
        if 'consts' in f:
            consts = {}
            for key in f['consts'].dtype.names:
                consts[key] = f['consts'][key][event_idx]
            event['consts'] = consts
            
    return event

def visualize_calorimeter_event(event, output_dir, event_idx, energy_key='cell_e', log_scale=True):
    """
    Visualize a single calorimeter event across all layers and save the plot
    """
    consts = event['consts']
    x = consts['cell_x']
    y = consts['cell_y']
    e = consts[energy_key]
    layers = consts['cell_l']
    
    # Get truth label
    truth_label = event['jets']['truth_label']
    
    # Create a 2x3 grid for the 6 calorimeter layers
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharex=True, sharey=True)
    axes = axes.flatten()
    
    # Determine common scale for all plots
    vmin = max(1e-6, np.min(e[e > 0])) if log_scale else 0
    vmax = np.max(e)
    
    # Plot each layer
    for layer in range(1, 7):  # Layers are 1-indexed
        ax = axes[layer-1]
        mask = layers == layer
        
        if np.sum(mask) > 0:
            scatter = ax.scatter(
                x[mask], y[mask], c=e[mask], 
                s=5 + 20 * (e[mask] / max(1e-6, np.max(e[mask]))),
                cmap='viridis', 
                norm=LogNorm(vmin=vmin, vmax=vmax) if log_scale else None,
                alpha=0.7
            )
        
        ax.set_title(f"Layer {layer}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(alpha=0.3)
    
    # Add colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(scatter, cax=cbar_ax)
    cbar.set_label(f"Energy ({energy_key})")
    
    energy_type = 'log' if log_scale else 'linear'
    title = f"Event {event_idx} - Class {int(truth_label)} - Energy ({energy_key}, {energy_type} scale)"
    plt.suptitle(title, fontsize=16)
    plt.tight_layout(rect=[0, 0, 0.9, 0.95])
    
    # Save the figure
    save_plot(fig, output_dir, f"events/event_{event_idx}_{energy_key}_{energy_type}.png")
    
    return fig

def analyze_class_distribution(file_path, output_dir, max_events=None):
    """
    Analyze the class distribution in the dataset
    """
    print(f"Analyzing class distribution in {os.path.basename(file_path)}...")
    
    with h5py.File(file_path, 'r') as f:
        truth_labels = f['jets']['truth_label']
        
        if max_events is not None:
            truth_labels = truth_labels[:max_events]
        
        unique_labels, counts = np.unique(truth_labels, return_counts=True)
        
        # Create a DataFrame for better display
        df = pd.DataFrame({
            'Class': [f"Class {int(label)}" for label in unique_labels],
            'Count': counts,
            'Percentage': 100 * counts / len(truth_labels)
        })
        
        print(f"Class distribution analysis for {os.path.basename(file_path)}:")
        print(df)
        
        # Save DataFrame
        save_csv(df, output_dir, "class_distribution.csv")
        
        # Create a pie chart
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.pie(counts, labels=[f"Class {int(label)}" for label in unique_labels], 
              autopct='%1.1f%%', startangle=90, shadow=True)
        ax.axis('equal')
        ax.set_title('Class Distribution')
        
        save_plot(fig, output_dir, "distributions/class_distribution_pie.png")
        
        # Create a bar chart
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.bar([f"Class {int(label)}" for label in unique_labels], counts)
        ax.set_title('Class Distribution')
        ax.set_ylabel('Count')
        ax.set_xlabel('Class')
        
        for i, count in enumerate(counts):
            ax.text(i, count + 0.01 * max(counts), f"{count} ({counts[i]/sum(counts)*100:.1f}%)", 
                   ha='center', va='bottom')
        
        save_plot(fig, output_dir, "distributions/class_distribution_bar.png")
        
        return df

def analyze_feature_distributions(file_path, output_dir, max_events=1000, class_specific=True):
    """
    Analyze the distributions of key features in the jets data
    """
    print(f"Analyzing feature distributions in {os.path.basename(file_path)}...")
    
    with h5py.File(file_path, 'r') as f:
        # Determine features to analyze
        jets_features = f['jets'].dtype.names
        
        # Skip some features that are not useful for visualization
        exclude_features = ['truth_label']
        features_to_analyze = [feat for feat in jets_features if feat not in exclude_features]
        
        # Extract data
        data = {}
        for feat in features_to_analyze:
            data[feat] = f['jets'][feat][:max_events]
        
        # Get truth labels
        truth_labels = f['jets']['truth_label'][:max_events]
        
        # Create dictionary to hold statistics
        feature_stats = {}
        
        # Create plots
        n_features = len(features_to_analyze)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
        axes = axes.flatten()
        
        for i, feat in enumerate(features_to_analyze):
            ax = axes[i]
            
            # Collect statistics
            feature_stats[feat] = {
                'mean': float(np.mean(data[feat])),
                'std': float(np.std(data[feat])),
                'min': float(np.min(data[feat])),
                'max': float(np.max(data[feat])),
                'median': float(np.median(data[feat]))
            }
            
            # Create class-specific histograms
            if class_specific:
                classes = np.unique(truth_labels)
                for cls in classes:
                    mask = truth_labels == cls
                    
                    # Add class-specific stats
                    feature_stats[feat][f'class_{int(cls)}_mean'] = float(np.mean(data[feat][mask]))
                    feature_stats[feat][f'class_{int(cls)}_std'] = float(np.std(data[feat][mask]))
                    
                    sns.histplot(data[feat][mask], ax=ax, label=f'Class {int(cls)}', 
                                alpha=0.6, kde=True)
                ax.legend()
            else:
                sns.histplot(data[feat], ax=ax, kde=True)
            
            ax.set_title(feat)
            ax.set_xlabel(feat)
            
        # Hide empty subplots
        for j in range(i+1, len(axes)):
            axes[j].axis('off')
            
        plt.tight_layout()
        
        # Save the figure
        save_plot(fig, output_dir, "distributions/feature_distributions.png")
        
        # Save statistics
        with open(os.path.join(output_dir, 'data', 'feature_statistics.json'), 'w') as f:
            json.dump(feature_stats, f, indent=2)
        
        # Generate individual feature plots for better resolution
        for feat in features_to_analyze:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            if class_specific:
                classes = np.unique(truth_labels)
                for cls in classes:
                    mask = truth_labels == cls
                    sns.histplot(data[feat][mask], ax=ax, label=f'Class {int(cls)}', 
                                alpha=0.6, kde=True)
                ax.legend()
            else:
                sns.histplot(data[feat], ax=ax, kde=True)
            
            ax.set_title(f"Distribution of {feat}")
            ax.set_xlabel(feat)
            
            save_plot(fig, output_dir, f"distributions/feature_{feat}.png")
            
        return feature_stats

def analyze_layer_energy_statistics(file_path, output_dir, max_events=1000):
    """
    Analyze energy statistics across layers and classes
    """
    print(f"Analyzing energy statistics in {os.path.basename(file_path)}...")
    
    with h5py.File(file_path, 'r') as f:
        # Get available energy metrics
        energy_metrics = [name for name in f['consts'].dtype.names if 'cell_e' in name]
        
        # Get truth labels
        truth_labels = f['jets']['truth_label'][:max_events]
        unique_classes = np.unique(truth_labels)
        
        # Analyze layer energy fractions
        layer_energy_fractions = []
        
        for event_idx in tqdm(range(min(max_events, len(truth_labels))), desc="Analyzing energy statistics"):
            consts = f['consts'][event_idx]
            truth_label = truth_labels[event_idx]
            
            # Get energy and layer info
            e = consts['cell_e']
            layers = consts['cell_l']
            
            # Compute energy fractions per layer
            layer_energies = np.zeros(6)
            for layer in range(1, 7):
                mask = layers == layer
                layer_energies[layer-1] = np.sum(e[mask])
            
            total_energy = np.sum(layer_energies)
            if total_energy > 0:
                layer_fractions = layer_energies / total_energy
            else:
                layer_fractions = np.zeros(6)
            
            layer_energy_fractions.append({
                'event_idx': event_idx,
                'class': int(truth_label),
                'total_energy': total_energy,
                'layer_1_fraction': layer_fractions[0],
                'layer_2_fraction': layer_fractions[1],
                'layer_3_fraction': layer_fractions[2],
                'layer_4_fraction': layer_fractions[3],
                'layer_5_fraction': layer_fractions[4],
                'layer_6_fraction': layer_fractions[5],
            })
            
        # Create DataFrame
        energy_df = pd.DataFrame(layer_energy_fractions)
        
        # Save raw data
        save_csv(energy_df, output_dir, "layer_energy_fractions.csv")
        
        # Plot layer energy fractions by class
        fig = plt.figure(figsize=(15, 10))
        
        # Plot energy distribution by layer for each class
        for i, cls in enumerate(unique_classes):
            class_data = energy_df[energy_df['class'] == cls]
            means = [class_data[f'layer_{i+1}_fraction'].mean() for i in range(6)]
            stds = [class_data[f'layer_{i+1}_fraction'].std() for i in range(6)]
            
            plt.subplot(len(unique_classes), 1, i+1)
            plt.bar(range(1, 7), means, yerr=stds, alpha=0.7,
                   label=f'Class {int(cls)}')
            plt.xlabel('Calorimeter Layer')
            plt.ylabel('Energy Fraction')
            plt.title(f'Energy Distribution by Layer for Class {int(cls)}')
            plt.xticks(range(1, 7))
            plt.legend()
            
        plt.tight_layout()
        
        # Save the figure
        save_plot(fig, output_dir, "layers/energy_distribution_by_layer.png")
        
        # Create a heatmap version
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Prepare data for heatmap
        heatmap_data = np.zeros((len(unique_classes), 6))
        for i, cls in enumerate(unique_classes):
            class_data = energy_df[energy_df['class'] == cls]
            for j in range(6):
                heatmap_data[i, j] = class_data[f'layer_{j+1}_fraction'].mean()
        
        # Create heatmap
        sns.heatmap(heatmap_data, annot=True, fmt=".3f", cmap="YlGnBu",
                   xticklabels=[f"Layer {i+1}" for i in range(6)],
                   yticklabels=[f"Class {int(cls)}" for cls in unique_classes],
                   cbar_kws={'label': 'Average Energy Fraction'})
        
        plt.title('Average Energy Fraction by Layer and Class')
        
        # Save the figure
        save_plot(fig, output_dir, "layers/energy_heatmap_by_layer.png")
        
        # Return the DataFrame for further analysis
        return energy_df

def analyze_sparsity(file_path, output_dir, max_events=1000, grid_size=32):
    """
    Analyze sparsity in each calorimeter layer
    """
    print(f"Analyzing sparsity in {os.path.basename(file_path)}...")
    
    with h5py.File(file_path, 'r') as f:
        n_events = min(max_events, len(f['jets']))
        truth_labels = f['jets']['truth_label'][:n_events]
        unique_classes = np.unique(truth_labels)
        
        # First, determine coordinate ranges from a subset of events
        print("Calculating coordinate ranges...")
        sample_events = min(100, n_events)
        
        consts_data = f['consts'][:sample_events]
        
        x_all = np.concatenate([event['cell_x'] for event in consts_data])
        y_all = np.concatenate([event['cell_y'] for event in consts_data])
        e_all = np.concatenate([event['cell_e'] for event in consts_data])
        
        # Filter by non-zero energy
        mask = e_all > 0
        x_min, x_max = np.min(x_all[mask]), np.max(x_all[mask])
        y_min, y_max = np.min(y_all[mask]), np.max(y_all[mask])
        
        print(f"Coordinate ranges: x=[{x_min:.2f}, {x_max:.2f}], y=[{y_min:.2f}, {y_max:.2f}]")
        
        # Create bins
        x_bins = np.linspace(x_min, x_max, grid_size + 1)
        y_bins = np.linspace(y_min, y_max, grid_size + 1)
        
        # Track sparsity by layer and class
        sparsity_data = []
        
        for event_idx in tqdm(range(n_events), desc="Analyzing sparsity"):
            consts = f['consts'][event_idx]
            cls = int(truth_labels[event_idx])
            
            x = consts['cell_x']
            y = consts['cell_y']
            e = consts['cell_e']
            l = consts['cell_l']
            
            # Create grid
            grid = np.zeros((6, grid_size, grid_size), dtype=np.float32)
            
            # Filter cells with non-zero energy
            valid = e > 0
            x_valid = x[valid]
            y_valid = y[valid]
            e_valid = e[valid]
            l_valid = l[valid].astype(int)
            
            if len(e_valid) > 0:
                # Digitize coordinates
                x_idx = np.clip(np.digitize(x_valid, x_bins) - 1, 0, grid_size - 1)
                y_idx = np.clip(np.digitize(y_valid, y_bins) - 1, 0, grid_size - 1)
                l_idx = np.clip(l_valid - 1, 0, 5)  # 0-5 for 6 layers
                
                # Add energies to grid
                for i in range(len(e_valid)):
                    grid[l_idx[i], x_idx[i], y_idx[i]] += e_valid[i]
            
            # Calculate sparsity for each layer
            for layer in range(6):
                layer_grid = grid[layer]
                non_zero = np.count_nonzero(layer_grid)
                total_cells = grid_size * grid_size
                sparsity = 1.0 - (non_zero / total_cells)
                
                sparsity_data.append({
                    'event_idx': event_idx,
                    'class': cls,
                    'layer': layer + 1,
                    'sparsity': sparsity,
                    'non_zero_cells': non_zero,
                    'total_cells': total_cells
                })
    
    # Create DataFrame
    sparsity_df = pd.DataFrame(sparsity_data)
    
    # Save raw data
    save_csv(sparsity_df, output_dir, "sparsity_analysis.csv")
    
    # Plot average sparsity by layer and class
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for cls in unique_classes:
        class_data = sparsity_df[sparsity_df['class'] == cls]
        layer_avg_sparsity = class_data.groupby('layer')['sparsity'].mean()
        
        ax.plot(layer_avg_sparsity.index, layer_avg_sparsity.values, 
                marker='o', label=f'Class {cls}')
    
    ax.set_title('Average Grid Sparsity by Layer and Class')
    ax.set_xlabel('Calorimeter Layer')
    ax.set_ylabel('Sparsity (% of empty cells)')
    ax.set_xticks(range(1, 7))
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.set_yticklabels([f'{int(x*100)}%' for x in np.arange(0, 1.1, 0.1)])
    ax.legend()
    ax.grid(alpha=0.3)
    
    # Save the figure
    save_plot(fig, output_dir, "layers/sparsity_by_layer.png")
    
    # Plot sparsity distributions by layer
    fig = plt.figure(figsize=(15, 10))
    for layer in range(1, 7):
        plt.subplot(2, 3, layer)
        layer_data = sparsity_df[sparsity_df['layer'] == layer]
        
        for cls in unique_classes:
            class_layer_data = layer_data[layer_data['class'] == cls]
            sns.histplot(class_layer_data['sparsity'], kde=True, 
                        label=f'Class {cls}', alpha=0.6)
        
        plt.title(f'Layer {layer} Sparsity Distribution')
        plt.xlabel('Sparsity')
        plt.legend()
    
    plt.tight_layout()
    
    # Save the figure
    save_plot(fig, output_dir, "layers/sparsity_distribution_by_layer.png")
    
    # Create a heatmap with average sparsity
    sparsity_pivot = sparsity_df.pivot_table(
        index='class', 
        columns='layer', 
        values='sparsity', 
        aggfunc='mean'
    )
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(sparsity_pivot, annot=True, fmt=".3%", cmap="YlGnBu",
               cbar_kws={'label': 'Average Sparsity'})
    
    ax.set_title('Average Sparsity by Layer and Class')
    ax.set_xlabel('Calorimeter Layer')
    ax.set_ylabel('Class')
    
    # Save the figure
    save_plot(fig, output_dir, "layers/sparsity_heatmap.png")
    
    return sparsity_df

def analyze_spatial_distribution(file_path, output_dir, max_events=1000):
    """
    Analyze the spatial distribution of energy deposits in each layer
    """
    print(f"Analyzing spatial distribution in {os.path.basename(file_path)}...")
    
    with h5py.File(file_path, 'r') as f:
        n_events = min(max_events, len(f['jets']))
        truth_labels = f['jets']['truth_label'][:n_events]
        unique_classes = np.unique(truth_labels)
        
        # Data for spread analysis
        spread_data = []
        
        for event_idx in tqdm(range(n_events), desc="Analyzing spatial distribution"):
            consts = f['consts'][event_idx]
            cls = int(truth_labels[event_idx])
            
            x = consts['cell_x']
            y = consts['cell_y']
            e = consts['cell_e']
            l = consts['cell_l']
            
            # Analyze each layer
            for layer in range(1, 7):
                mask = l == layer
                
                if np.sum(mask) > 0 and np.sum(e[mask]) > 0:
                    # Calculate energy-weighted statistics
                    e_layer = e[mask]
                    x_layer = x[mask]
                    y_layer = y[mask]
                    
                    # Energy-weighted mean position
                    x_mean = np.sum(x_layer * e_layer) / np.sum(e_layer)
                    y_mean = np.sum(y_layer * e_layer) / np.sum(e_layer)
                    
                    # Energy-weighted standard deviation (spread)
                    x_spread = np.sqrt(np.sum(e_layer * (x_layer - x_mean)**2) / np.sum(e_layer))
                    y_spread = np.sqrt(np.sum(e_layer * (y_layer - y_mean)**2) / np.sum(e_layer))
                    
                    # Maximum distance from center
                    max_distance = np.max(np.sqrt((x_layer - x_mean)**2 + (y_layer - y_mean)**2))
                    
                    spread_data.append({
                        'event_idx': event_idx,
                        'class': cls,
                        'layer': layer,
                        'x_mean': x_mean,
                        'y_mean': y_mean,
                        'x_spread': x_spread,
                        'y_spread': y_spread,
                        'max_distance': max_distance,
                        'num_cells': np.sum(mask),
                        'total_energy': np.sum(e_layer)
                    })
    
    # Create DataFrame
    spread_df = pd.DataFrame(spread_data)
    
    # Save raw data
    save_csv(spread_df, output_dir, "spatial_distribution.csv")
    
    # Plot average spread by layer and class
    fig = plt.figure(figsize=(15, 10))
    
    # X spread
    plt.subplot(2, 1, 1)
    for cls in unique_classes:
        class_data = spread_df[spread_df['class'] == cls]
        layer_avg_spread = class_data.groupby('layer')['x_spread'].mean()
        
        plt.plot(layer_avg_spread.index, layer_avg_spread.values, 
                marker='o', label=f'Class {cls}')
    
    plt.title('Average X Spread by Layer and Class')
    plt.xlabel('Calorimeter Layer')
    plt.ylabel('X Spread')
    plt.xticks(range(1, 7))
    plt.legend()
    plt.grid(alpha=0.3)
    
    # Y spread
    plt.subplot(2, 1, 2)
    for cls in unique_classes:
        class_data = spread_df[spread_df['class'] == cls]
        layer_avg_spread = class_data.groupby('layer')['y_spread'].mean()
        
        plt.plot(layer_avg_spread.index, layer_avg_spread.values, 
                marker='o', label=f'Class {cls}')
    
    plt.title('Average Y Spread by Layer and Class')
    plt.xlabel('Calorimeter Layer')
    plt.ylabel('Y Spread')
    plt.xticks(range(1, 7))
    plt.legend()
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    
    # Save the figure
    save_plot(fig, output_dir, "layers/spatial_spread_by_layer.png")
    
    # Create scatter plots to show spread distributions
    fig = plt.figure(figsize=(15, 15))
    
    for i, layer in enumerate(range(1, 7)):
        plt.subplot(3, 2, i+1)
        layer_data = spread_df[spread_df['layer'] == layer]
        
        for cls in unique_classes:
            class_layer_data = layer_data[layer_data['class'] == cls]
            plt.scatter(class_layer_data['x_spread'], class_layer_data['y_spread'], 
                       alpha=0.6, label=f'Class {cls}')
        
        plt.title(f'Layer {layer} Spread Distribution')
        plt.xlabel('X Spread')
        plt.ylabel('Y Spread')
        plt.legend()
        plt.grid(alpha=0.3)
    
    plt.tight_layout()
    
    # Save the figure
    save_plot(fig, output_dir, "layers/spread_scatter_by_layer.png")
    
    # Plot kernel size implications
    # This helps inform what kernel sizes might be appropriate
    kernel_sizes = [3, 5, 7, 9]
    percentiles = {}
    
    for kernel in kernel_sizes:
        kernel_radius = kernel // 2
        percentiles[kernel] = []
        
        for layer in range(1, 7):
            layer_data = spread_df[spread_df['layer'] == layer]
            if len(layer_data) > 0:
                # Calculate what percentage of energy would be captured by this kernel size
                # using the max_distance metric
                covered = layer_data[layer_data['max_distance'] <= kernel_radius * 10]  # Assuming 10 units per grid cell
                if len(layer_data) > 0:
                    pct = len(covered) / len(layer_data) * 100
                else:
                    pct = 0
                percentiles[kernel].append(pct)
            else:
                percentiles[kernel].append(0)
    
    # Plot kernel coverage
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for kernel in kernel_sizes:
        ax.plot(range(1, 7), percentiles[kernel], marker='o', label=f'{kernel}x{kernel} Kernel')
    
    ax.set_title('Estimated Energy Capture by Kernel Size')
    ax.set_xlabel('Calorimeter Layer')
    ax.set_ylabel('Percentage of Events Fully Captured (%)')
    ax.set_xticks(range(1, 7))
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(alpha=0.3)
    
    # Save the figure
    save_plot(fig, output_dir, "layers/kernel_size_implications.png")
    
    return spread_df

def analyze_layer_correlations(file_path, output_dir, max_events=1000):
    """
    Analyze correlations between energy deposits in different layers
    """
    print(f"Analyzing layer correlations in {os.path.basename(file_path)}...")
    
    with h5py.File(file_path, 'r') as f:
        n_events = min(max_events, len(f['jets']))
        truth_labels = f['jets']['truth_label'][:n_events]
        unique_classes = np.unique(truth_labels)
        
        # Create arrays to store layer energies
        layer_energies = np.zeros((n_events, 6))
        
        for event_idx in tqdm(range(n_events), desc="Calculating layer energies"):
            consts = f['consts'][event_idx]
            e = consts['cell_e']
            l = consts['cell_l']
            
            for layer in range(1, 7):
                mask = l == layer
                layer_energies[event_idx, layer-1] = np.sum(e[mask])
        
        # Calculate correlation matrix for all events
        corr_matrix = np.corrcoef(layer_energies.T)
        
        # Calculate correlation matrices per class
        class_corr_matrices = {}
        for cls in unique_classes:
            mask = truth_labels == cls
            if np.sum(mask) > 1:  # Need at least 2 events for correlation
                class_corr_matrices[int(cls)] = np.corrcoef(layer_energies[mask].T)
    
    # Create DataFrame for correlation matrix
    corr_df = pd.DataFrame(
        corr_matrix, 
        index=[f'Layer {i+1}' for i in range(6)],
        columns=[f'Layer {i+1}' for i in range(6)]
    )
    
    # Save correlation data
    corr_df.to_csv(os.path.join(output_dir, 'data', 'layer_correlations.csv'))
    
    # Plot correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_df, annot=True, cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title('Correlation Between Layer Energies (All Classes)')
    
    # Save the figure
    save_plot(fig, output_dir, "layers/layer_correlations_all.png")
    
    # Plot correlation heatmaps per class
    if len(unique_classes) > 1:
        fig = plt.figure(figsize=(15, 5 * len(unique_classes)))
        
        for i, cls in enumerate(unique_classes):
            if int(cls) in class_corr_matrices:
                ax = plt.subplot(len(unique_classes), 1, i+1)
                
                class_corr_df = pd.DataFrame(
                    class_corr_matrices[int(cls)], 
                    index=[f'Layer {i+1}' for i in range(6)],
                    columns=[f'Layer {i+1}' for i in range(6)]
                )
                
                sns.heatmap(class_corr_df, annot=True, cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
                ax.set_title(f'Correlation Between Layer Energies (Class {int(cls)})')
        
        plt.tight_layout()
        
        # Save the figure
        save_plot(fig, output_dir, "layers/layer_correlations_by_class.png")
    
    # Return correlation data
    return corr_df, class_corr_matrices

def analyze_feature_importance(file_path, output_dir, max_events=1000):
    """
    Analyze feature importance for classification using a Random Forest model
    """
    print(f"Analyzing feature importance in {os.path.basename(file_path)}...")
    
    with h5py.File(file_path, 'r') as f:
        # Check available features in jets
        jets_features = f['jets'].dtype.names
        
        # Skip some features that shouldn't be used for classification
        exclude_features = ['truth_label']
        features_to_use = [feat for feat in jets_features if feat not in exclude_features]
        
        # Extract features and labels
        n_events = min(max_events, len(f['jets']))
        
        X = np.zeros((n_events, len(features_to_use)))
        for i, feat in enumerate(features_to_use):
            X[:, i] = f['jets'][feat][:n_events]
        
        y = f['jets']['truth_label'][:n_events]
    
    # Train a Random Forest classifier
    print("Training Random Forest classifier for feature importance...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    # Get feature importances
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Create a DataFrame for feature importances
    importance_df = pd.DataFrame({
        'Feature': [features_to_use[i] for i in indices],
        'Importance': importances[indices]
    })
    
    # Save feature importance data
    save_csv(importance_df, output_dir, "feature_importance.csv")
    
    # Plot feature importances
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.bar(range(len(importances)), importances[indices], align='center')
    ax.set_xticks(range(len(importances)))
    ax.set_xticklabels([features_to_use[i] for i in indices], rotation=90)
    ax.set_title('Feature Importance from Random Forest')
    ax.set_ylabel('Importance')
    plt.tight_layout()
    
    # Save the figure
    save_plot(fig, output_dir, "distributions/feature_importance.png")
    
    # Calculate ROC curve
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_curve, auc
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    y_score = rf.predict_proba(X_test)
    
    # For binary classification
    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y_test, y_score[:, 1])
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.plot(fpr, tpr, lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        ax.plot([0, 1], [0, 1], 'k--', lw=2)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve for Random Forest Classifier')
        ax.legend(loc="lower right")
        
        # Save the figure
        save_plot(fig, output_dir, "distributions/roc_curve.png")
    
    return importance_df

def summarize_findings(output_dir):
    """
    Create a summary of key findings to inform model architecture decisions
    """
    print("Summarizing findings...")
    
    summary = {
        "sparsity": {},
        "layer_correlations": {},
        "spatial_distribution": {},
        "feature_importance": {},
        "class_distribution": {},
        "recommendations": {}
    }
    
    # Load data if available
    sparsity_file = os.path.join(output_dir, 'data', 'sparsity_analysis.csv')
    if os.path.exists(sparsity_file):
        sparsity_df = pd.read_csv(sparsity_file)
        avg_sparsity = sparsity_df['sparsity'].mean()
        summary["sparsity"]["average"] = float(avg_sparsity)
        summary["sparsity"]["by_layer"] = {
            f"layer_{layer}": float(sparsity_df[sparsity_df['layer'] == layer]['sparsity'].mean())
            for layer in range(1, 7)
        }
    
    # Load layer correlations if available
    corr_file = os.path.join(output_dir, 'data', 'layer_correlations.csv')
    if os.path.exists(corr_file):
        corr_df = pd.read_csv(corr_file, index_col=0)
        # Extract strongest correlations
        strong_corrs = []
        for i in range(len(corr_df)):
            for j in range(i+1, len(corr_df)):
                if abs(corr_df.iloc[i, j]) > 0.3:  # Arbitrary threshold
                    strong_corrs.append({
                        "layer1": i+1,
                        "layer2": j+1,
                        "correlation": float(corr_df.iloc[i, j])
                    })
        
        summary["layer_correlations"]["strong_correlations"] = strong_corrs
    
    # Load spatial distribution if available
    spatial_file = os.path.join(output_dir, 'data', 'spatial_distribution.csv')
    if os.path.exists(spatial_file):
        spatial_df = pd.read_csv(spatial_file)
        avg_spread = {
            "x_spread": float(spatial_df['x_spread'].mean()),
            "y_spread": float(spatial_df['y_spread'].mean()),
            "by_layer": {
                f"layer_{layer}": {
                    "x_spread": float(spatial_df[spatial_df['layer'] == layer]['x_spread'].mean()),
                    "y_spread": float(spatial_df[spatial_df['layer'] == layer]['y_spread'].mean()),
                }
                for layer in range(1, 7) if len(spatial_df[spatial_df['layer'] == layer]) > 0
            }
        }
        summary["spatial_distribution"] = avg_spread
    
    # Load feature importance if available
    importance_file = os.path.join(output_dir, 'data', 'feature_importance.csv')
    if os.path.exists(importance_file):
        importance_df = pd.read_csv(importance_file)
        top_features = importance_df.head(5).to_dict(orient='records')
        summary["feature_importance"]["top_features"] = top_features
    
    # Load class distribution if available
    class_file = os.path.join(output_dir, 'data', 'class_distribution.csv')
    if os.path.exists(class_file):
        class_df = pd.read_csv(class_file)
        summary["class_distribution"] = class_df.to_dict(orient='records')
    
    # Generate recommendations based on findings
    recommendations = []
    
    # Sparsity recommendations
    if "sparsity" in summary and "average" in summary["sparsity"]:
        avg_sparsity = summary["sparsity"]["average"]
        if avg_sparsity > 0.99:
            recommendations.append({
                "aspect": "sparsity",
                "finding": f"Data is extremely sparse (average {avg_sparsity:.2%} empty cells)",
                "recommendation": "Consider using sparse convolutions or smaller grid size with focused ROIs"
            })
    
    # Layer correlation recommendations
    if "layer_correlations" in summary and "strong_correlations" in summary["layer_correlations"]:
        strong_corrs = summary["layer_correlations"]["strong_correlations"]
        if strong_corrs:
            corr_layers = set()
            for corr in strong_corrs:
                corr_layers.add(corr["layer1"])
                corr_layers.add(corr["layer2"])
            
            recommendations.append({
                "aspect": "layer_correlations",
                "finding": f"Strong correlations between layers {', '.join(map(str, sorted(corr_layers)))}",
                "recommendation": "Consider adding cross-layer connections or 3D convolutions to capture these relationships"
            })
    
    # Spatial distribution recommendations
    if "spatial_distribution" in summary and "by_layer" in summary["spatial_distribution"]:
        layer_spreads = summary["spatial_distribution"]["by_layer"]
        varied_spread = False
        for layer, spreads in layer_spreads.items():
            if "x_spread" in spreads and spreads["x_spread"] > 20:  # Arbitrary threshold
                varied_spread = True
                break
        
        if varied_spread:
            recommendations.append({
                "aspect": "spatial_distribution",
                "finding": "Significant variation in spatial spread across layers",
                "recommendation": "Consider using different kernel sizes for different layers or multi-scale approaches"
            })
    
    # Feature importance recommendations
    if "feature_importance" in summary and "top_features" in summary["feature_importance"]:
        top_features = summary["feature_importance"]["top_features"]
        if top_features:
            recommendations.append({
                "aspect": "feature_importance",
                "finding": f"Top features: {', '.join([f['Feature'] for f in top_features[:3]])}",
                "recommendation": "Consider adding these features as additional inputs to the final classification layers"
            })
    
    # Class distribution recommendations
    if "class_distribution" in summary:
        class_dist = summary["class_distribution"]
        if len(class_dist) > 1:
            max_class = max(class_dist, key=lambda x: x["Percentage"])
            min_class = min(class_dist, key=lambda x: x["Percentage"])
            ratio = max_class["Percentage"] / min_class["Percentage"]
            
            if ratio > 1.5:  # Arbitrary threshold
                recommendations.append({
                    "aspect": "class_balance",
                    "finding": f"Class imbalance detected (ratio of {ratio:.2f} between largest and smallest class)",
                    "recommendation": "Consider using weighted loss function or focal loss"
                })
    
    summary["recommendations"] = recommendations
    
    # Save summary to JSON
    with open(os.path.join(output_dir, 'data', 'findings_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Also create a text version for easy reading
    with open(os.path.join(output_dir, 'data', 'findings_summary.txt'), 'w') as f:
        f.write("CALORIMETER DATA ANALYSIS SUMMARY\n")
        f.write("================================\n\n")
        
        # Sparsity
        if "sparsity" in summary and "average" in summary["sparsity"]:
            f.write("SPARSITY ANALYSIS:\n")
            f.write(f"Average sparsity: {summary['sparsity']['average']:.2%}\n")
            f.write("By layer:\n")
            for layer, value in summary["sparsity"]["by_layer"].items():
                f.write(f"  {layer}: {value:.2%}\n")
            f.write("\n")
        
        # Layer correlations
        if "layer_correlations" in summary and "strong_correlations" in summary["layer_correlations"]:
            f.write("LAYER CORRELATIONS:\n")
            for corr in summary["layer_correlations"]["strong_correlations"]:
                f.write(f"  Layer {corr['layer1']} and Layer {corr['layer2']}: {corr['correlation']:.3f}\n")
            f.write("\n")
        
        # Spatial distribution
        if "spatial_distribution" in summary:
            f.write("SPATIAL DISTRIBUTION:\n")
            f.write(f"Average X spread: {summary['spatial_distribution']['x_spread']:.2f}\n")
            f.write(f"Average Y spread: {summary['spatial_distribution']['y_spread']:.2f}\n")
            f.write("By layer:\n")
            for layer, values in summary["spatial_distribution"]["by_layer"].items():
                f.write(f"  {layer}: X={values['x_spread']:.2f}, Y={values['y_spread']:.2f}\n")
            f.write("\n")
        
        # Feature importance
        if "feature_importance" in summary and "top_features" in summary["feature_importance"]:
            f.write("FEATURE IMPORTANCE:\n")
            for feat in summary["feature_importance"]["top_features"]:
                f.write(f"  {feat['Feature']}: {feat['Importance']:.4f}\n")
            f.write("\n")
        
        # Class distribution
        if "class_distribution" in summary:
            f.write("CLASS DISTRIBUTION:\n")
            for cls in summary["class_distribution"]:
                f.write(f"  {cls['Class']}: {cls['Count']} ({cls['Percentage']:.1f}%)\n")
            f.write("\n")
        
        # Recommendations
        if "recommendations" in summary:
            f.write("RECOMMENDATIONS FOR MODEL ARCHITECTURE:\n")
            for i, rec in enumerate(summary["recommendations"], 1):
                f.write(f"{i}. {rec['aspect'].upper()}\n")
                f.write(f"   Finding: {rec['finding']}\n")
                f.write(f"   Recommendation: {rec['recommendation']}\n\n")
    
    print(f"Summary saved to {os.path.join(output_dir, 'data', 'findings_summary.txt')}")
    
    return summary

def analyze_model_outputs(model_path, file_path, output_dir, max_events=100):
    """
    Analyze outputs from a pre-trained model to understand its behavior
    """
    print(f"Loading model from {model_path}...")
    
    # Simple attempt to load model - this is limited without knowing model architecture
    try:
        weights = torch.load(model_path, map_location=torch.device('cpu'))
        print(f"Successfully loaded model weights")
        
        # Print some basic information about the model
        if isinstance(weights, dict):
            print(f"Model state_dict has {len(weights)} layers")
            print("Layer names:")
            for i, (name, param) in enumerate(weights.items()):
                if i < 10:  # Show only first 10 to avoid clutter
                    print(f"  {name}: {param.shape}")
                if i == 10:
                    print("  ...")
        else:
            print("Model format not recognized")
        
        # More detailed analysis would require reconstructing the model architecture
        
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Skipping model analysis")
        return None
    
    print("Complete model analysis would require the original model architecture definition.")
    print("This is a placeholder for future model analysis capabilities.")
    
    return None

def main():
    """Main function to run calorimeter data analysis"""
    parser = argparse.ArgumentParser(description='Analyze calorimeter HDF5 data')
    parser.add_argument('--train', dest='train_path', 
                        default='/data/azamer/ALP_HDF5/single_photon_alp_gnn_TRAIN.h5',
                        help='Path to training HDF5 file')
    parser.add_argument('--test', dest='test_path', 
                        default='/data/azamer/ALP_HDF5/single_photon_alp_gnn_TEST.h5',
                        help='Path to test HDF5 file')
    parser.add_argument('--val', dest='val_path', 
                        default='/data/azamer/ALP_HDF5/single_photon_alp_gnn_VAL.h5',
                        help='Path to validation HDF5 file')
    parser.add_argument('--max-events', dest='max_events', type=int, default=1000,
                        help='Maximum number of events to analyze')
    parser.add_argument('--model', dest='model_path', 
                        default="/code/azamer/calo-ml/analysis/CNN/hdf5Model/output/best_model.pth",
                        help='Path to trained model (optional)')
    parser.add_argument('--output-dir', dest='output_dir', 
                        default="/code/azamer/calo-ml/analysis/CNN/hdf5Model/output/analysis",
                        help='Output directory for analysis results')
    
    # Parse arguments directly in this example
    # args = parser.parse_args()
    MAIN_PATH = "/data/azamer/ALP_HDF5/"
    TRAIN_PATH = MAIN_PATH + "single_photon_alp_gnn_TRAIN.h5"
    TEST_PATH = MAIN_PATH + "single_photon_alp_gnn_TEST.h5"
    VAL_PATH = MAIN_PATH + "single_photon_alp_gnn_VAL.h5"
    max_events = 1000
    model_path = "/code/azamer/calo-ml/analysis/CNN/hdf5Model/output/best_model.pth"
    output_dir = "/code/azamer/calo-ml/analysis/CNN/hdf5Model/output/analysis"
    
    # Setup output directory
    output_dir = setup_output_dir(output_dir)
    
    print(f"Starting calorimeter data analysis with max_events={max_events}")
    print(f"Results will be saved to {output_dir}")
    
    # Start with test data for most analyses (smaller dataset)
    h5_file = TEST_PATH
    
    # Explore HDF5 structure
    explore_hdf5_structure(h5_file, output_dir)
    
    # Analyze class distribution
    class_df = analyze_class_distribution(h5_file, output_dir, max_events)
    
    # Visualize sample events
    for event_idx in range(5):
        event = get_sample_event(h5_file, event_idx)
        
        # Get truth label
        truth_label = event['jets']['truth_label']
        
        # Visualize with raw energy
        visualize_calorimeter_event(
            event, output_dir, event_idx,
            energy_key='cell_e', log_scale=True
        )
        
        # Visualize with normalized energy (by cluster)
        visualize_calorimeter_event(
            event, output_dir, event_idx,
            energy_key='cell_e_div_cluster_e', log_scale=True
        )
    
    # Analyze layer energy statistics
    energy_df = analyze_layer_energy_statistics(h5_file, output_dir, max_events)
    
    # Analyze feature distributions
    feature_stats = analyze_feature_distributions(h5_file, output_dir, max_events)
    
    # Analyze sparsity
    sparsity_df = analyze_sparsity(h5_file, output_dir, max_events)
    
    # Analyze spatial distribution
    spread_df = analyze_spatial_distribution(h5_file, output_dir, max_events)
    
    # Analyze layer correlations
    corr_df, class_corr_matrices = analyze_layer_correlations(h5_file, output_dir, max_events)
    
    # Analyze feature importance
    importance_df = analyze_feature_importance(h5_file, output_dir, max_events)
    
    # Analyze model outputs if model path provided
    if model_path:
        model_analysis = analyze_model_outputs(model_path, h5_file, output_dir, max_events=100)
    
    # Summarize findings
    summary = summarize_findings(output_dir)
    
    print("\nAnalysis complete! Results saved to:", output_dir)
    
    # Print key recommendations
    print("\nKEY RECOMMENDATIONS FOR MODEL ARCHITECTURE:")
    for i, rec in enumerate(summary["recommendations"], 1):
        print(f"{i}. {rec['recommendation']}")

if __name__ == "__main__":
    start_time = time.time()
    main()
    duration = time.time() - start_time
    print(f"Analysis completed in {duration:.2f} seconds.")