import argparse
import h5py
import numpy as np
import awkward as ak
import yaml
import preprocess
import utils

from constants import shower_shapes
from pathlib import Path

# Attributes to save to file
max_e_cell_attrs = ["e", "x", "y"]
barycenter_attrs = ["x", "y"]
cell_attrs = ["e", "x", "y", "l"]
particle_attrs = ["e", "m", "pz"]

# Function to append data to an HDF5 file
def append_to_hdf5(file_path, dataset_name, new_data):
    """
    Append new data to a dataset in an HDF5 file.
    
    Parameters:
    - file_path: Path to the HDF5 file.
    - dataset_name: Name of the dataset to append to.
    - new_data: The new data to append (numpy array).

    Thanks ChatGPT
    """
    with h5py.File(file_path, "a") as f:
        if dataset_name in f:
            # Dataset exists; resize it and append new data
            dset = f[dataset_name]
            current_size = dset.shape[0]
            new_size = current_size + new_data.shape[0]
            dset.resize((new_size, *dset.shape[1:]))
            dset[current_size:new_size] = new_data
        else:
            # Dataset doesn't exist; create it with an unlimited max size
            max_shape = (None,) + new_data.shape[1:]  # Unlimited along the first axis
            f.create_dataset(dataset_name, data=new_data, maxshape=max_shape, chunks=True)

def h5_process(infile: Path, class_num: int, n_cells_max: int = 200):
    """
    Create HDF5 from input ROOT file with cells.
    """
    cells, particles, daughters, calo = preprocess._zip_events(infile, "physics")
    clusters = preprocess._make_cluster(cells, calo)
    
    out_jets = {}
    out_consts = {}

    # Labels and total cluster energy
    out_jets["event_number"] = np.arange(0, len(clusters), 1, dtype=np.int64)
    out_jets["truth_label"] = np.full(len(clusters), class_num, dtype=np.int64)
    out_jets["Cal_e"] = np.asarray(ak.fill_none(clusters.Cal_e, np.nan))

    # Get all shower shape variables
    for shower_shape in shower_shapes:
        values = getattr(clusters, shower_shape)()
        out_jets[shower_shape] = np.asarray(ak.fill_none(values, np.nan))

    # Get E_{cell}^{max} attributes
    max_e_cell = clusters.max_e_cell
    for attr in max_e_cell_attrs:
        values = getattr(max_e_cell, attr)
        out_jets[f"max_e_cell_{attr}"] = np.asarray(ak.fill_none(values, np.nan))

    # Get barycenter attributes
    x_s, y_s = clusters.barycenter()
    for values, attr in zip([x_s, y_s], barycenter_attrs):
        out_jets[f"barycenter_{attr}"] = np.asarray(ak.fill_none(values, np.nan))

    # Get particle attributes
    for attr in particle_attrs:
        values = ak.flatten(getattr(particles, attr)) # NOTE: could have many particles, but only one here so flatten
        out_jets[f"particle_{attr}"] = np.asarray(ak.fill_none(values, np.nan))    

    # Get cell attributes
    argsorted = ak.argsort(clusters.cells.e, axis=1, ascending=False)
    cellsorted = clusters.cells[argsorted][:, : n_cells_max]
    for attr in cell_attrs:
        values = getattr(cellsorted, attr)
        out_consts[f"cell_{attr}"] = np.asarray(preprocess.zero_pad_ak_array(values, n_cells_max, pad_value=np.nan))

    # Get special cell attributes
    out_consts["cell_e_div_cluster_e"] = (out_consts["cell_e"].T / out_jets["Cal_e"]).T
    out_consts["cell_e_div_max_e_cell_e"] = (out_consts["cell_e"].T / out_jets["max_e_cell_e"]).T
    out_consts["cell_x_sub_barycenter"] = (out_consts["cell_x"].T - out_jets["barycenter_x"]).T
    out_consts["cell_y_sub_barycenter"] = (out_consts["cell_y"].T - out_jets["barycenter_y"]).T

    out_jet_types = [(name, values.dtype) for name, values in out_jets.items()]
    out_const_types = [(name, values.dtype) for name, values in out_consts.items()]

    jets = np.rec.fromarrays(out_jets.values(), dtype=out_jet_types)
    consts = np.rec.fromarrays(out_consts.values(), dtype=out_const_types)

    return jets, consts

def write_to_hdf5(infiles: list[Path], outfile: Path, class_nums: list[int], n_cells_max: int = 200):
    """
    Loop through input files and dump to HDF5
    """
    for class_num, infile in zip(class_nums, infiles):
        print(f"Processing class number {class_num}: {infile}")
        jets, consts = h5_process(infile, class_num, n_cells_max)
        append_to_hdf5(outfile, "jets", jets)
        append_to_hdf5(outfile, "consts", consts) 

if __name__ == "__main__":
    infiles = [Path("/data/gpmatos/calo_sim/calo-ml/condor/alp_50_300_GeV_slice.root"),
               Path("/data/gpmatos/calo_sim/calo-ml/condor/gamma_50_300_GeV_slice.root")]
    #infiles = [Path("/data/gpmatos/calo_sim/calo-ml/condor/output/pi0/smear_50_100/pi0_50_100_GeV_slice.root")]
    class_nums = [1, 0]
    write_to_hdf5(infiles, Path("alp_gamma_50_300_GeV_slice_PROCESSED.h5"), class_nums)
