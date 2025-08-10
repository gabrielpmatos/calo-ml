import argparse
import h5py
import numpy as np
import awkward as ak

from preprocess import utils
from analysis.constants import shower_shapes
from analysis.calo_cluster import cluster
from pathlib import Path

# Attributes to save to file
max_e_cell_attrs = ["e", "x", "y"]
barycenter_attrs = ["x", "y"]
cell_attrs = ["e", "x", "y", "l"]
particle_attrs = ["e", "m", "pz", "x", "y"]


def h5_process(infile: Path, class_num: int, mass_range: list[float], n_cells_max: int = 200, nentries=None):
    """
    Create HDF5 from input ROOT file with cells.
    """
    if class_num==1:
        cells, particles, daughters, calo = utils.zip_events(infile, "physics", mass_cut_branch="particle_m", mass_range=mass_range, nentries=nentries)
    else:
        cells, particles, daughters, calo = utils.zip_events(infile, "physics", nentries=nentries)
    clusters = cluster.make_cluster(cells, calo)
    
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
        out_consts[f"cell_{attr}"] = np.asarray(utils.zero_pad_ak_array(values, n_cells_max, pad_value=np.nan))

    # Get special cell attributes
    out_consts["cell_e_div_cluster_e"] = (out_consts["cell_e"].T / out_jets["Cal_e"]).T
    out_consts["cell_e_div_max_e_cell_e"] = (out_consts["cell_e"].T / out_jets["max_e_cell_e"]).T
    out_consts["cell_x_sub_barycenter"] = (out_consts["cell_x"].T - out_jets["barycenter_x"]).T
    out_consts["cell_y_sub_barycenter"] = (out_consts["cell_y"].T - out_jets["barycenter_y"]).T

    out_jet_types = [(name, values.dtype) for name, values in out_jets.items()]
    out_const_types = [(name, values.dtype) for name, values in out_consts.items()]

    jets = np.rec.fromarrays(out_jets.values(), dtype=out_jet_types)
    consts = np.rec.fromarrays(out_consts.values(), dtype=out_const_types)

    # Pick only valid events without NaNs
    valid_mask = np.argwhere(
        (~(jets != jets)) & np.all(~(consts != consts), axis=1)
    )

    valid_jets = jets[valid_mask]      
    valid_consts = consts[valid_mask]

    # Conversion from ak makes array shape weird, so need to flatten
    valid_jets = valid_jets.reshape((valid_jets.shape[0],))
    valid_consts = valid_consts.reshape((valid_consts.shape[0], valid_consts.shape[-1]))

    return valid_jets, valid_consts

def write_to_hdf5(infiles: list[Path], outfile: Path, class_nums: list[int], mass_range: list[float], n_cells_max: int = 200):
    """
    Loop through input files and dump to HDF5
    """

    entries = 0

    for class_num, infile in zip(class_nums, infiles):
        print(f"Processing class number {class_num}: {infile}")
        if class_num == 1:
            jets, consts = h5_process(infile, class_num, mass_range, n_cells_max)
            entries = jets.shape[0]
        else: # Match number of background to number of signal
            jets, consts = h5_process(infile, class_num, mass_range, n_cells_max, nentries=entries)
        
        utils.append_to_hdf5(outfile, "jets", jets)
        utils.append_to_hdf5(outfile, "consts", consts) 

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process ROOT files and save to HDF5.")
    # for katya: /data/users/gpm2117/calo_sim/calo-ml/samples/cell-level alp_50_300_GeV_slice.root, gamma_50_300_GeV_slice.root 
    parser.add_argument("--infile_s", "-s", type=str, help="Input signal (alp) ROOT file")
    parser.add_argument("--infile_b", "-b", type=str, help="Input background (gamma) ROOT file")
    parser.add_argument("--outfile", "-o", type=str, help="Output HDF5 file")
    parser.add_argument("--mass_range_lo", "-mlo", type=float, help="Alp mass range in GeV: [lo, hi]", default=0.)
    parser.add_argument("--mass_range_hi", "-mhi", type=float, help="Alp mass range in GeV: [lo, hi]", default=0.)

    args = parser.parse_args()
    infile_s = Path(args.infile_s)
    infile_b = Path(args.infile_b)
    outfile = Path(args.outfile)
    mass_range = [args.mass_range_lo, args.mass_range_hi]

    infiles = [infile_s, infile_b]
    class_nums = [1, 0]
    
    write_to_hdf5(infiles, outfile, class_nums, mass_range)
