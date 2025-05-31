# ## 3. Direct HDF5 Dataset Implementation

import numpy as np
import torch
import h5py
import time
import json
import os
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import pandas as pd
from typing import Dict, List, Tuple
import gc
class DirectHDF5Dataset(Dataset):
    """Direct reading from HDF5 without preprocessing"""
    
    def __init__(self, h5_path, grid_size=64, normalization='cluster'):
        self.h5_path = h5_path
        self.grid_size = grid_size
        self.normalization = normalization
        
        # Get dataset size
        with h5py.File(h5_path, 'r') as f:
            self.n_events = len(f['jets'])
            
        # Calculate coordinate ranges once
        print("Calculating coordinate ranges...")
        self._calculate_ranges()
        
    def _calculate_ranges(self):
        """Calculate global coordinate ranges"""
        with h5py.File(self.h5_path, 'r') as f:
            # Sample first 10000 events for range calculation
            n_sample = min(10000, self.n_events)
            
            x_min, x_max = float('inf'), float('-inf')
            y_min, y_max = float('inf'), float('-inf')
            
            for i in range(0, n_sample, 100):
                const = f['consts'][i]
                
                # Get coordinates
                x = const['cell_x_sub_barycenter']
                y = const['cell_y_sub_barycenter']
                
                # Get energy values
                if self.normalization == 'cluster':
                    e = const['cell_e_div_cluster_e']
                else:
                    e = const['cell_e']
                
                # Only consider cells with energy
                mask = e > 0
                if np.any(mask):
                    x_min = min(x_min, np.min(x[mask]))
                    x_max = max(x_max, np.max(x[mask]))
                    y_min = min(y_min, np.min(y[mask]))
                    y_max = max(y_max, np.max(y[mask]))
            
            # Add small margin
            margin = 0.1 * max(x_max - x_min, y_max - y_min)
            self.x_bins = np.linspace(x_min - margin, x_max + margin, self.grid_size + 1)
            self.y_bins = np.linspace(y_min - margin, y_max + margin, self.grid_size + 1)
            
    def __len__(self):
        return self.n_events
    
    def __getitem__(self, idx):
        with h5py.File(self.h5_path, 'r') as f:
            const = f['consts'][idx]
            label = f['jets']['truth_label'][idx]
            
            # Create grid
            grid = self._create_grid(const)
            
        return grid, torch.tensor(label, dtype=torch.float32)
    
    def _create_grid(self, const):
        """Create grid from constituent data"""
        x = const['cell_x_sub_barycenter']
        y = const['cell_y_sub_barycenter']
        layer = const['cell_l']
        
        if self.normalization == 'cluster':
            e = const['cell_e_div_cluster_e']
        else:
            e = const['cell_e']
        
        # Create empty grid
        grid = np.zeros((6, self.grid_size, self.grid_size), dtype=np.float32)
        
        # Fill grid using vectorized operations
        valid = e > 0
        if np.any(valid):
            x_valid = x[valid]
            y_valid = y[valid]
            e_valid = e[valid]
            l_valid = layer[valid].astype(int)
            
            # Digitize coordinates
            x_idx = np.clip(np.digitize(x_valid, self.x_bins) - 1, 0, self.grid_size - 1)
            y_idx = np.clip(np.digitize(y_valid, self.y_bins) - 1, 0, self.grid_size - 1)
            l_idx = np.clip(l_valid - 1, 0, 5)
            
            # Fill grid
            for i in range(len(e_valid)):
                grid[l_idx[i], x_idx[i], y_idx[i]] += e_valid[i]
        
        return torch.from_numpy(grid)

