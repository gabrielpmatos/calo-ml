# Include here constants such as the full layout of the calorimeter
# in eta, phi coordinates + layers

# Other things such as calo end, etc.

ECAL_ETAS = {0: [], 1: [], 2: []}

ECAL_PHIS = {0: [], 1: [], 2: []}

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
