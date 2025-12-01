# Make typer interface linking to BDT/CNN code
# as well as to the pre-processing functions

import argparse
import uproot
import numpy as np
import awkward as ak
import preprocess
import utils
import re

from constants import shower_shapes
from pathlib import Path

def calculate_save_shower_shapes(infile: Path, outfile: Path):
    cells, particles, daughters, calo = preprocess._zip_events(infile, "physics")
    clusters = preprocess._make_cluster(cells, calo)
    
    out_tree = {}
    for shower_shape in shower_shapes:
        values = getattr(clusters, shower_shape)()
        out_tree[shower_shape] = np.asarray(ak.fill_none(values, np.nan))

    out_tree["particle_e"] = np.asarray(ak.flatten(particles.e))
    out_tree["particle_mass"] = out_tree["particle_e"] - 60.0

    # FIXME: this doesn't really work
    if len(daughters) == 0:
        out_tree["daughter_dR"] = -9999*np.ones(len(particles))
    else:
        out_tree["daughter_dR"] = np.asarray(ak.flatten(utils.delta_R(daughters)))

    with uproot.recreate(outfile) as f:
        f["shower_shapes"] = out_tree

def calculate_save_processed_cells(infile: Path, outfile: Path, n_cells_max: int):
    # FIXME: should just initialize these in main
    cells, particles, daughters, calo = preprocess._zip_events(infile, "physics")
    clusters = preprocess._make_cluster(cells, calo)
    
    out_tree = {}

    num_layers = 6 + 1 # One more layer for zero-padded outputs
    #bary_x, bary_y = clusters.barycenter()

    if n_cells_max == -1:
        n_cells_max = max(ak.count(clusters.cells, axis=1))

    # Sort cells by energy
    argsorted = ak.argsort(clusters.cells.e, axis=1, ascending=False)
    cellsorted = clusters.cells[argsorted][:, : n_cells_max]

    out_tree["cell_e"] = np.asarray(preprocess.zero_pad_ak_array(cellsorted.e / calo.Cal_e, n_cells_max))
    out_tree["cell_x"] = np.asarray(preprocess.zero_pad_ak_array(cellsorted.x, n_cells_max))
    out_tree["cell_y"] = np.asarray(preprocess.zero_pad_ak_array(cellsorted.y, n_cells_max))
    out_tree["cell_l"] = np.asarray(preprocess.zero_pad_ak_array(cellsorted.l, n_cells_max))

    # FIXME: One-hot encoded may not be the way to go here...
    #cells_l = np.asarray(preprocess.zero_pad_ak_array(cellsorted.l, n_cells_max))
    #one_hot = np.eye(num_layers)[cells_l]

    # Save all ECAL and HCAL1 layer information
    #for i in range(1, 5):
    #    out_tree[f"cell_l{i}"] = one_hot[:, :, i]
    
    with uproot.recreate(outfile, compression=uproot.ZLIB(4)) as f:
        f["cells"] = out_tree

def main():
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--infile", type=str, help="Input ROOT file with cell information.")
    parser.add_argument("-o", "--outfile", type=str, default="out.root", help="Output file to save processed data.")
    parser.add_argument("-p", "--processing_type", type=str, default="ssv", help="Processing type to do on the cell-level data. Options are ['ssv', 'cells'].")
    parser.add_argument("-n", "--n_cells_max", type=int, default=-1, help="Max number of cells to include in output file.")

    options = parser.parse_args()

    if options.infile is None:
        raise ValueError("You must provide an input file.")

    # Convert to Path objects
    infile = Path(options.infile)
    outfile = Path(options.outfile)

    if options.processing_type == "cells":
        calculate_save_processed_cells(infile, outfile, options.n_cells_max)
    else:
        calculate_save_shower_shapes(infile, outfile)

if __name__ == "__main__":
    main()
