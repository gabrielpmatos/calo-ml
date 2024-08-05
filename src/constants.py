import numpy as np


"""
Calorimeter configuration variables.

NOTE: the segmentation and max phi/eta should go into a config file.
"""
# Segmentation of calorimeter per layer.
ECAL_ETA_SEGMENTATION = [256, 256, 128]
ECAL_PHI_SEGMENTATION = [256, 256, 128]

# Min/max eta and phi ranges of the calorimeter.
ETA_MAX = 3.0
PHI_MAX = np.pi

"""
FIXME: @Lauren, my idea to calculate the shower shapes that require a fixed size
window was to find out what the delta eta and delta phi are between two cells
in each layer, and then use this step size to calculate a selection for the window.

For example, if you have cells

[][x][x][x][][]
[][x][*][x][][]  ^
[][x][x][x][][]  |
eta ->          phi

where [*] is the max E cell (see the function in the SuperCluster class), then
to get the window, all you had to do is

max_E_cell.eta - (1 * step) <= cell.eta <= max_E_cell.eta + (1 * step)
max_E_cell.phi - (1 * step) <= cell.phi <= max_E_cell.phi + (1 * step)

So in principle we don't have to do any indexing *at all*, just apply
square cuts on the cells to calculate the window, then find the energy in
the window, and then get the shower shape.

This all sounds great but the problem is that the step size in phi, because
it's being calculate from an irrational number (i.e. pi) is subject to rounding
errors and is not the same between cells. Which is really. f*ing. annoying.

So eta is all fine and good and the ECAL_DETA_STEP variable below should work
to do what I said above. But for ECAL_DPHI_STEP I'm not sure what to do. I
thought about rounding which is what I have below, but maybe at this point
it would be easiest just to store a file that has all of the eta, phi coords
of the calorimeter and index from that.

Sorry for the essay but I'm about to go on a 16 mile hike tomorrow and want
you to be in the loop with all the mess below!
"""


# Distance between the cell centers in eta and phi per layer.
ECAL_DETA_STEP = [2 * ETA_MAX / (segmentation) for segmentation in ECAL_ETA_SEGMENTATION]


# Because in phi we need to divide pi which is irrational, there are rounding errors
# between what COCOA outputs and what python calculates. To prevent this, we can
# *cautiously* round up, and as long as we are looking at small enough windows
# this shouldn't be a problem. Ideally, we would have the calorimeter mapped in
# eta, phi
def ceil(x, n):
    return np.ceil(x * 10 ** (n)) / 10 ** (n)


ECAL_DPHI_STEP = [ceil(2 * PHI_MAX / (segmentation), 6) for segmentation in ECAL_PHI_SEGMENTATION]


"""
Branch variables for I/O.
"""
SUPERCLUSTER_TOPO_IDXS = [
    "supercluster_topos",
]

SUPERCLUSTER_VARS = [
    "pdgid",
    "N",
    "e",
    "eta",
    "phi",
    "track_phi",
    "track_eta",
    "track_pt",
    "track",
]

TRACK_VARS = [
    "parent_idx",
    "pdgid",
    "d0",
    "z0",
    "theta",
    "phi",
]

# NOTE: Not doing anything with these at the moment.
TOPOCLUSTER_VARS = [
    "idx",
    "bary_eta",
    "bary_phi",
    "bary_rho",
    "bary_sigma_eta",
    "bary_sigma_phi",
    "e",
]

CELL_VARS = [
    "layer",
    "eta",
    "phi",
    "e",
    "topo_idx",
    "parent_idx",
    #    "parent_list",   # NOTE: These are not broadcastable...
    #    "parent_energy",
]
