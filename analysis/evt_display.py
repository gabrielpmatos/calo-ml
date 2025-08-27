import h5py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle

PLOT_DIR = 'plots'

def select_events_by_mass(jets_data, n_events=16, mass_range=(0.1, 2.5)):
    """
    Select events with masses linearly spaced across the given range.
    
    Parameters:
    -----------
    jets_data : numpy array
        Jets dataset from HDF5 file
    n_events : int
        Number of events to select
    mass_range : tuple
        (min_mass, max_mass) in GeV
        
    Returns:
    --------
    selected_events : dict
        Dictionary containing:
        - 'jets': jets data for selected events
        - 'indices': original indices in the dataset
        - 'masses': particle masses of selected events
    """
    
    # Get particle masses
    masses = jets_data['particle_m']
    
    # Filter events within mass range
    mass_mask = (masses >= mass_range[0]) & (masses <= mass_range[1])
    valid_indices = np.where(mass_mask)[0]
    valid_masses = masses[valid_indices]
    
    print(f"Events in mass range {mass_range[0]:.1f}-{mass_range[1]:.1f} GeV: {len(valid_indices)}")
    
    if len(valid_indices) < n_events:
        print(f"WARNING: Only {len(valid_indices)} events available, selecting all")
        selected_indices = valid_indices
        selected_masses = valid_masses
        selected_jets = jets_data[valid_indices]
    else:
        # Create target masses linearly spaced
        target_masses = np.linspace(mass_range[0], mass_range[1], n_events)
        
        # For each target mass, find the closest actual mass
        selected_indices = []
        selected_masses = []
        
        for target_mass in target_masses:
            # Find closest mass
            mass_diff = np.abs(valid_masses - target_mass)
            closest_idx = np.argmin(mass_diff)
            actual_idx = valid_indices[closest_idx]
            actual_mass = valid_masses[closest_idx]
            
            selected_indices.append(actual_idx)
            selected_masses.append(actual_mass)
            
            print(f"Target: {target_mass:.2f} GeV -> Selected: {actual_mass:.2f} GeV (index {actual_idx})")
        
        selected_indices = np.array(selected_indices)
        selected_masses = np.array(selected_masses)
        selected_jets = jets_data[selected_indices]
    
    # Create the return dictionary
    selected_events = {
        'jets': selected_jets,
        'indices': selected_indices, 
        'masses': selected_masses
    }
    
    print(f"\nSelected events summary:")
    print(f"  Number of events: {len(selected_indices)}")
    print(f"  Jets data shape: {selected_jets.shape}")
    print(f"  Jets fields: {len(selected_jets.dtype.names)}")
    print(f"  Mass range: {np.min(selected_masses):.2f} - {np.max(selected_masses):.2f} GeV")
    
    return selected_jets

def truth_match_events(selected_jets, large_jets, large_consts, tolerance=1e-6):
    """
    Truth match selected events from small dataset to large dataset.
    Uses iterative filtering through each matching field.
    """
    
    # Matching fields to use (in order of filtering)
    matching_fields = ['particle_m', 'Cal_e', 'R_had1', 'R_had', 'f3', 'R_eta', 'w_eta2', 'R_phi', 'w_stot', 'w_s3', 'f_side', 'dE_s', 'E_ratio', 'f1']
    
    print(f"Using fields in order: {matching_fields}")
    print(f"Large dataset size: {len(large_jets)} events")
    print(f"Tolerance: {tolerance}")
    
    merged_data = []
    
    for i, event in enumerate(selected_jets):
        match_mask = np.ones(len(large_jets), dtype=bool)
        for field in matching_fields:
            field_values = large_jets[field]
            match_mask &= np.isclose(field_values, event[field], atol=1e-6)
        if len(large_jets[match_mask]) == 1:
            print(f"Matched event {i}: {event['particle_m']} GeV")
            merged_data.append({"mass": event['particle_m'], "jets": large_jets[match_mask], "consts": large_consts[match_mask]})
        else:
            print(f"WARNING: Couldn't match {i}, found {len(large_jets[match_mask])} candidates")
    return merged_data

def plot_event_all_layers(event_data, event_idx, figsize=(10, 10)):
    """
    Create a 2x2 plot showing all 4 layers for a single event.
    
    Parameters:
    -----------
    event_data : dict
        Single event data with 'mass', 'jets', and 'consts'
    event_idx : int
        Event index for labeling
    figsize : tuple
        Figure size for the 2x2 plot
    """
    
    mass = event_data['mass']
    x_vals = event_data['consts']['cell_x']
    y_vals = event_data['consts']['cell_y'] 
    e_vals = event_data['consts']['cell_e']
    l_vals = event_data['consts']['cell_l']
    
    # Create 2x2 subplot
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()
    
    # Plot each layer
    for layer in range(1, 5):
        ax = axes[layer - 1]
        
        # Filter data for this layer
        layer_mask = (l_vals == layer) & ~np.isnan(e_vals)
        
        # Extract valid data
        x_plot = x_vals[layer_mask]
        y_plot = y_vals[layer_mask]
        e_plot = e_vals[layer_mask]
        
        if len(x_plot) > 0:
            # Build 2D grid
            x_bins = x_plot
            y_bins = y_plot
            
            grid = np.full((len(y_bins), len(x_bins)), np.nan)
            for x, y, e in zip(x_plot, y_plot, e_plot):
                ix = np.where(x_bins == x)[0][0]
                iy = np.where(y_bins == y)[0][0]
                grid[iy, ix] = e
            
            # Count non-zero cells
            num_nonzero_cells = np.sum(e_plot > 0)
            
            # Show heatmap
            im = ax.imshow(
                grid, 
                cmap="viridis", 
                origin="lower", 
                extent=[x_bins.min(), x_bins.max(), y_bins.min(), y_bins.max()]
            )
            
            ax.set_title(f"Layer {layer} ({num_nonzero_cells} cells)")
            ax.set_xlabel("Cell X")
            ax.set_ylabel("Cell Y")
            
            # Add colorbar
            plt.colorbar(im, ax=ax, label="Energy", shrink=0.8)
            
            print(f"Event {event_idx}, Layer {layer}: {num_nonzero_cells}/{len(e_plot)} non-zero cells")
            print(f"    x range: {x_bins.min()} - {x_bins.max()}")
            print(f"    y range: {y_bins.min()} - {y_bins.max()}")
        
        else:
            ax.text(0.5, 0.5, f"Layer {layer}\nNo data", 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f"Layer {layer} (no data)")
        
        # Equal aspect ratio
        ax.set_aspect('equal', adjustable='box')
    
    # Overall title
    plt.suptitle(f'Event {event_idx}: Mass = {mass:.2f} GeV', fontsize=14, y=0.98)
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    
    # Save individual plot
    plt.savefig(f'{PLOT_DIR}/event_{event_idx:02d}_mass_{mass:.2f}GeV_all_layers.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_all_events_individual(matched_dataset, figsize=(10, 10)):
    """
    Create individual 2x2 plots for each event showing all 4 layers.
    
    Parameters:
    -----------
    matched_dataset : list
        List of matched events from truth_match_events
    figsize : tuple
        Figure size for each individual 2x2 plot
    """
    
    n_events = len(matched_dataset)
    print(f"Creating {n_events} individual plots (2x2 layers each)...")
    
    for i, event_data in enumerate(matched_dataset):
        print(f"\nProcessing event {i}...")
        plot_event_all_layers(event_data, i, figsize=figsize)
        print(f"Saved: event_{i:02d}_mass_{event_data['mass']:.2f}GeV_all_layers.png")

def main():
    """
    Main function to run the complete workflow
    """
    use_pickle = True
    # File paths
    small_file = "/nevis/katya01/data/users/mbressan/share/photon_jets_gnn_optimal/ckpts/epoch=093-val_loss=0.14392__test_TEST.h5"
    large_file = "/nevis/katya01/data/users/mbressan/calo-ml/samples/hdf5/calo_ml_LATEST.h5"
    
    print("="*60)
    print("CALORIMETER VISUALIZATION WORKFLOW")
    print("="*60)
    
    # Create plots directory
    Path(PLOT_DIR).mkdir(exist_ok=True)
    
    if not use_pickle:
        # Step 1: Load small dataset and select events by mass
        print("Step 1: Loading small dataset and selecting events by mass...")
        with h5py.File(small_file, 'r') as f:
            small_jets = f['jets'][:]
        
        selected_jets = select_events_by_mass(small_jets, n_events=16, mass_range=(0.1, 2.5))
        
        # Step 2: Load large dataset
        print(f"\nStep 2: Loading large dataset...")
        with h5py.File(large_file, 'r') as f:
            large_jets = f['jets'][:]
            large_consts = f['consts'][:]
            
        print(f"Large file: {len(large_jets)} jets, {large_consts.shape} consts")
        
        # Step 3: Truth match events and get complete dataset
        print(f"\nStep 3: Truth matching events and creating dataset...")
        matched_dataset = truth_match_events(selected_jets, large_jets, large_consts)
        
        pickle.dump(matched_dataset, open('matched_dataset.pkl', 'wb'))
    else:
        matched_dataset = pickle.load(open('matched_dataset.pkl', 'rb'))
    
    # Step 4: Create individual plots for each event
    print(f"\nStep 4: Creating individual visualizations for each event...")
    plot_all_events_individual(matched_dataset, figsize=(12, 12))
    
    print(f"\nCompleted! Generated {len(matched_dataset)} individual plots in '{PLOT_DIR}/' directory")
    print("Each plot shows all 4 calorimeter layers (2x2 grid) for one event")

# Run the workflow
if __name__ == "__main__":
    main()