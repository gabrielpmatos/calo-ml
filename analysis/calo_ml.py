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

def main():
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--infile", type=str, help="Input ROOT file with cell information.")
    parser.add_argument("-o", "--outfile", type=str, default="out.root", help="Output file to save shower shapes.")

    options = parser.parse_args()

    if options.infile is None:
        raise ValueError("You must provide an input file.")

    # Convert to Path objects
    infile = Path(options.infile)
    outfile = Path(options.outfile)

    calculate_save_shower_shapes(infile, outfile)

if __name__ == "__main__":
    main()
