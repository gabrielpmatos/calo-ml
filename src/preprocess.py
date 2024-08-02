import awkward as ak
import uproot

from pathlib import Path
from constants import SUPERCLUSTER_TOPO_IDXS, SUPERCLUSTER_VARS, TRACK_VARS, CELL_VARS
import utils
from supercluster import SuperCluster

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

    NOTE: Check how track PDGID is determined.

    """
    mask = (arr.pdgid == 11) | (arr.pdgid == -11)
    return (arr[mask], *[arg[mask] for arg in args])


# ---
def _make_superclusters(supercluster_topo_idx: ak.Array, superclusters: ak.Array, tracks: ak.Array, cells: ak.Array):
    """
    Defines supercluster object that contains every cell in the supercluster as an
    array field. You can access the cells from the object returned from this function
    by `superclusters.cells`. This also uses the SuperCluster class to give additional
    behaviors to the supercluster object. For example, you can calculate the shower shapes
    for the clusters by running (using f3 as an example), `superclusters.f3()`.

    Currently, this object is still organized as events instead of being flattened into
    just the superclusters.

    We should include track level variables, i.e. which is the seed track,
    a list of all tracks within a given deltaR of the supercluster, etc.

    NOTE: We still need to figure out how to efficiently index the cells.
    """
    cells_in_superclusters = utils.get_cells_in_superclusters(supercluster_topo_idx, cells)

    superclusters_with_cells = ak.zip(
        {var: superclusters[var] for var in superclusters.fields} | {"cells": cells_in_superclusters},
        depth_limit=1,
        with_name="supercluster",
    )
    ak.behavior["*", "supercluster"] = SuperCluster

    return superclusters_with_cells


# ---
def _zip_events(data_dir: Path, tree_name: str) -> tuple[ak.Array, ...]:
    """
    Reads in COCOA file and returns array of topocluster indices, superclusters,
    tracks, and cells per event
    """
    events = uproot.open(data_dir).get(tree_name)
    branches_to_read = (
        [var for var in SUPERCLUSTER_TOPO_IDXS]
        + [f"supercluster_{var}" for var in SUPERCLUSTER_VARS]
        + [f"track_{var}" for var in TRACK_VARS]
        + [f"cell_{var}" for var in CELL_VARS]
    )

    arr: ak.Array = events.arrays(filter_name=branches_to_read)

    superclusters, supercluster_topo_idxs = _apply_supercluster_mask(
        ak.zip({var: arr[f"supercluster_{var}"] for var in SUPERCLUSTER_VARS}),
        arr.supercluster_topos + 1,  # Because they use two indexing conventions >:(
    )
    tracks = ak.zip({var: arr[f"track_{var}"] for var in TRACK_VARS})
    cells = _apply_cell_mask(ak.zip({var: arr[f"cell_{var}"] for var in CELL_VARS}))

    return (
        supercluster_topo_idxs,
        superclusters,
        tracks,
        cells,
    )
