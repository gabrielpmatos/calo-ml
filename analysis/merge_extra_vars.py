import h5py
import numpy as np
from pathlib import Path

def add_daughter_fields_to_hdf5(input_file_path, output_file_path, daughter_fields, daughter_source_file=None):
    """
    Add daughter particle fields to an existing HDF5 file.
    For ALP events (truth_label==1): Fill with actual daughter info if available
    For photon events (truth_label==0): Fill with NaN
    """
    print("="*60)
    print("ADDING DAUGHTER FIELDS TO HDF5 FILE")
    print("="*60)
    
    # Read the existing file
    with h5py.File(input_file_path, 'r') as f_in:
        # Get the jets dataset
        jets_data = f_in['jets'][:]
        consts_data = f_in['consts'][:] if 'consts' in f_in else None
        
        print(f"Original jets shape: {jets_data.shape}")
        print(f"Original jets fields: {list(jets_data.dtype.names)}")
        
        if consts_data is not None:
            print(f"Original consts shape: {consts_data.shape}")
        else:
            print("No consts data found in input file")
        
        # Count ALP vs photon events
        truth_labels = jets_data['truth_label']
        n_alp = np.sum(truth_labels == 1)
        n_photon = np.sum(truth_labels == 0)
        print(f"ALP events (truth_label==1): {n_alp}")
        print(f"Photon events (truth_label==0): {n_photon}")
        print(f"Total events: {len(truth_labels)}")

    # Create new dtype with daughter fields for jets
    original_dtype = jets_data.dtype
    new_fields = []
    
    # Copy existing fields
    for name in original_dtype.names:
        new_fields.append((name, original_dtype.fields[name][0]))
    
    # Add daughter fields as float32
    for field in daughter_fields:
        new_fields.append((field, np.float32))
    
    new_dtype = np.dtype(new_fields)
    print(f"\nNew jets dtype will have {len(new_fields)} fields (added {len(daughter_fields)} daughter fields)")
    
    # Create new array with expanded dtype
    new_jets_data = np.empty(jets_data.shape[0], dtype=new_dtype)
    
    # Copy existing data
    for field in original_dtype.names:
        new_jets_data[field] = jets_data[field]
    
    # Initialize daughter fields with NaN
    for field in daughter_fields:
        new_jets_data[field] = np.nan
    
    print(f"\nInitialized all daughter fields with NaN")
    
    # If we have a source file with actual daughter data, use it for ALP events
    if daughter_source_file and Path(daughter_source_file).exists():
        print(f"\nLoading daughter data from: {daughter_source_file}")
        
        with h5py.File(daughter_source_file, 'r') as f_source:
            source_jets = f_source['jets'][:]
            source_truth_labels = source_jets['truth_label']
            
            print(f"Source jets shape: {source_jets.shape}")
            
            # Check which daughter fields are available in source
            available_daughter_fields = [f for f in daughter_fields if f in source_jets.dtype.names]
            missing_daughter_fields = [f for f in daughter_fields if f not in source_jets.dtype.names]
            
            print(f"\nAVAILABLE DAUGHTER FIELDS:")
            print(f"Available: {available_daughter_fields}")
            if missing_daughter_fields:
                print(f"Missing: {missing_daughter_fields}")
            
            # Find ALP events in source file
            source_alp_mask = source_truth_labels == 1
            n_source_alp = np.sum(source_alp_mask)
            print(f"ALP events in source file: {n_source_alp}")
            
            if n_source_alp > 0 and available_daughter_fields:
                # For now, we'll fill the first N ALP events in our target file
                # with daughter data from the first N ALP events in source file
                target_alp_mask = new_jets_data['truth_label'] == 1
                target_alp_indices = np.where(target_alp_mask)[0]
                source_alp_indices = np.where(source_alp_mask)[0]
                
                # Take the minimum to avoid index errors
                n_to_fill = min(len(target_alp_indices), len(source_alp_indices))
                print(f"Will fill daughter data for {n_to_fill} ALP events")
                
                # Fill daughter data for ALP events
                for field in available_daughter_fields:
                    source_values = source_jets[field][source_alp_indices[:n_to_fill]]
                    new_jets_data[field][target_alp_indices[:n_to_fill]] = source_values
                    
                    # Show some statistics
                    valid_values = source_values[~np.isnan(source_values)]
                    if len(valid_values) > 0:
                        print(f"  {field}: filled {len(valid_values)} values, range [{np.min(valid_values):.3f}, {np.max(valid_values):.3f}]")
                    else:
                        print(f"  {field}: all values were NaN in source")
    
    else:
        print(f"\nNo daughter source file provided or file doesn't exist.")
        print(f"All daughter fields will remain NaN (appropriate for photon events)")
    
    # Summary of final data
    print(f"\nFINAL DATA SUMMARY:")
    print(f"Jets dataset: {new_jets_data.shape}")
    for field in daughter_fields:
        values = new_jets_data[field]
        n_valid = np.sum(~np.isnan(values))
        n_nan = np.sum(np.isnan(values))
        print(f"  {field}: {n_valid} valid values, {n_nan} NaN values")
        
        if n_valid > 0:
            valid_vals = values[~np.isnan(values)]
            print(f"    Range: [{np.min(valid_vals):.3f}, {np.max(valid_vals):.3f}]")
    
    # Write the new file
    print(f"\nWriting enhanced file to: {output_file_path}")
    with h5py.File(output_file_path, 'w') as f_out:
        # Write enhanced jets dataset
        f_out.create_dataset('jets', data=new_jets_data, compression='gzip', compression_opts=6)
        print(f"Created enhanced jets dataset: {new_jets_data.shape}")
        
        # Copy original consts dataset unchanged (if it exists)
        if consts_data is not None:
            f_out.create_dataset('consts', data=consts_data, compression='gzip', compression_opts=6)
            print(f"Copied original consts dataset unchanged: {consts_data.shape}")
        else:
            print("No consts data to copy")
    
    print(f"\n🎉 SUCCESS! Enhanced file created: {output_file_path}")
    print(f"   Original jets fields: {len(original_dtype.names)}")
    print(f"   New jets fields: {len(new_dtype.names)} (+{len(daughter_fields)} daughter fields)")
    print(f"   Consts data: {'✓ Copied unchanged' if consts_data is not None else '✗ None'}")
    
    return True

def verify_daughter_fields(file_path, daughter_fields):
    """
    Verify the daughter fields were added correctly
    """
    print("\n" + "="*60)
    print("VERIFICATION OF DAUGHTER FIELDS")
    print("="*60)
    
    with h5py.File(file_path, 'r') as f:
        jets = f['jets'][:]
        consts = f['consts'][:] if 'consts' in f else None
        
        print(f"JETS DATASET:")
        print(f"  Shape: {jets.shape}")
        print(f"  Fields: {len(jets.dtype.names)}")
        
        truth_labels = jets['truth_label']
        
        print(f"  Total events: {len(jets)}")
        print(f"  ALP events (truth_label==1): {np.sum(truth_labels == 1)}")
        print(f"  Photon events (truth_label==0): {np.sum(truth_labels == 0)}")
        
        print(f"\nDAUGHTER FIELDS:")
        for field in daughter_fields:
            if field in jets.dtype.names:
                values = jets[field]
                
                # Overall statistics
                n_valid = np.sum(~np.isnan(values))
                n_nan = np.sum(np.isnan(values))
                print(f"  {field}: {n_valid} valid, {n_nan} NaN")
                
                # Statistics by truth label
                alp_mask = truth_labels == 1
                photon_mask = truth_labels == 0
                
                alp_values = values[alp_mask]
                photon_values = values[photon_mask]
                
                alp_valid = np.sum(~np.isnan(alp_values))
                alp_nan = np.sum(np.isnan(alp_values))
                
                photon_valid = np.sum(~np.isnan(photon_values))
                photon_nan = np.sum(np.isnan(photon_values))
                
                print(f"    ALP: {alp_valid} valid, {alp_nan} NaN")
                print(f"    Photon: {photon_valid} valid, {photon_nan} NaN")
                
                if alp_valid > 0:
                    valid_alp = alp_values[~np.isnan(alp_values)]
                    print(f"    ALP range: [{np.min(valid_alp):.3f}, {np.max(valid_alp):.3f}]")
            else:
                print(f"  {field}: NOT FOUND!")
        
        print(f"\nCONSTS DATASET:")
        if consts is not None:
            print(f"  Shape: {consts.shape}")
            print(f"  Fields: {list(consts.dtype.names)}")
        else:
            print("  No consts data found")

# Example usage
if __name__ == "__main__":
    # File paths - update these to match your files
    input_file = "/nevis/katya01/data/users/mbressan/share/photon_jets_gnn_optimal/ckpts/epoch=093-val_loss=0.14392__test_TEST.h5"
    output_file = "/nevis/katya01/data/users/mbressan/calo-ml/samples/hdf5/calo_ml_LATEST_TEST.h5"
    daughter_source = "/nevis/katya01/data/users/mbressan/calo-ml/samples/hdf5/calo_ml_LATEST.h5"
    
    daughter_fields = [f'daughter_{num}_{var}' for num in [1, 2] for var in ['px', 'py', 'x', 'y', 'pz', 'e']]

    print("🔄 Adding daughter fields...")
    success = add_daughter_fields_to_hdf5(input_file, output_file, daughter_fields, daughter_source)
    
    if success:
        # Verify the result
        verify_daughter_fields(output_file, daughter_fields)
        
        print(f"\n✨ Done! Your enhanced file is ready: {output_file}")
        print("\nThe file now contains:")
        print("  • All your original jets data (GNN predictions, physics variables, etc.)")
        print("  • New daughter fields: daughter_1_px, daughter_1_py, daughter_2_px, daughter_2_py, etc.")
        print("  • Daughter fields are NaN for photon events (truth_label==0)")
        print("  • Daughter fields filled from source for ALP events (if source provided)")
        print("  • Original consts data copied unchanged")
    else:
        print("\n❌ Failed to add daughter fields!")