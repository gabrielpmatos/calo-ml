import numpy as np
import awkward as ak
import uproot

from pathlib import Path
from constants import SUPERCLUSTER_TOPO_IDXS, \
                      SUPERCLUSTER_VARS, \
                      TRACK_VARS, \
                      CELL_VARS

# Includes all pre-processing functions
# Applying any fiducial selection cuts
# Ordering data to feed into supercluster class
# Data format -> list of superclusters with each having event number

# ---
def _apply_cell_mask(arr: ak.Array) -> ak.Array:
    """
    Only keeps cells in the ECAL.
    """
    return arr[arr.layer < 3]

# ---
def _apply_supercluster_mask(arr: ak.Array, *args) -> tuple[ak.Array, ...]:
    """
    Only keep superclusters with e+/e- matched track

    This applies this selection on both arr and any arrays passed to
    args. This is because we need to apply it to both the superclusters
    AND the supercluster_topo_idxs
    """
    mask = (arr.pdgid == 11) | (arr.pdgid == -11)
    return (arr[mask], *[arg[mask] for arg in args]) 


# ---
def _make_supercluster(supercluster_topo_idxs: ak.Array, superclusters: ak.Array, tracks: ak.Array, cells: ak.Array):
    # Need to define supercluster object that contains every cell in the supercluster
    # with their associated cell level variables, as well as global supercluster variables
    # such as the energy of the cluster, which event number it corresponds to (or an array of
    # superclusters per event), and the shower shapes for the supercluster.
    # We should also include track level variables, i.e. which is the seed track,
    # a list of all tracks within a given deltaR of the supercluster, etc.
    # Also include the cell idx for each cell as a tuple (i, j, layer)
    ...

    utils.get_cells_in_superclusters(supercluster_topo_idx, cells)
    

# ---
def _zip_events(data_dir: Path, tree_name: str) -> tuple[ak.Array, ...]:
    """
    Reads in COCOA file and returns array of topocluster indices, superclusters,
    tracks, and cells per event
    """
    events = uproot.open(data_dir).get(tree_name)
    branches_to_read = (
        [var for var in SUPERCLUSTER_TOPO_IDXS] +
        [f"supercluster_{var}" for var in SUPERCLUSTER_VARS] + 
        [f"track_{var}" for var in TRACK_VARS] +
        [f"cell_{var}" for var in CELL_VARS]
    )

    arr: ak.Array = events.arrays(filter_name=branches_to_read)

    #supercluster_topo_idxs = arr.supercluster_topos + 1 # Because they use two indexing conventions >:(

    superclusters, supercluster_topo_idxs = _apply_supercluster_mask(
        ak.zip({var : arr[f"supercluster_{var}"] for var in SUPERCLUSTER_VARS}),
        arr.supercluster_topos + 1,  # Because they use two indexing conventions >:(
    )
    tracks = ak.zip({var : arr[f"track_{var}"] for var in TRACK_VARS})
    cells = _apply_cell_mask(
            ak.zip({var : arr[f"cell_{var}"] for var in CELL_VARS})
    )

    return (
        supercluster_topo_idxs, 
        superclusters, 
        tracks, 
        cells,
    )
 
