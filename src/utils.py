import awkward as ak
import numba as nb


# ---
def get_cells_in_superclusters(supercluster_topo_idx: ak.Array, cells: ak.Array) -> ak.Array:
    """
    Gets the cells present in the superclusters.

    Because the supercluster array is of shape (events, superclusters, topo_idxs) and we want
    to use it to index the cells array which is of shape (events, cells), this problem boils
    down to indexing an N dimensional array with an N+1 dimensional array. How to do this is
    described below in these two references:

         - https://stackoverflow.com/a/75226802 (thanks Jim Pivarski!)
         - https://github.com/scikit-hep/awkward/discussions/3147

    Below we use the approach described in the awkward github discussion thread.
    """

    # First we need to get the index of every cell in the cells array present in each of the superclusters
    supercluster_cells_idx = ak.Array(_get_supercluster_cells_idx(supercluster_topo_idx, cells.topo_idx))

    # Drop the final dimension so index array is of same shape as the cells array
    idx_dim_dropped = ak.flatten(supercluster_cells_idx, axis=-1)

    # Use flattened indices to get all cells in event that are part of the superclusters
    flattened_cells_in_supeclusters = cells[idx_dim_dropped]

    # Get the size of each array in axis = 2 (i.e., how many cells are in each supercluster per event)
    n_cells_in_superclusters = ak.ravel(ak.num(supercluster_cells_idx, axis=-1))

    # Unflatten to get final result
    return ak.unflatten(flattened_cells_in_supeclusters, n_cells_in_superclusters, axis=-1)


# ---
@nb.jit(nopython=True, parallel=True, boundscheck=True)
def _get_supercluster_cells_idx(supercluster_topo_idx: ak.Array, cell_topo_idx: ak.Array):
    """
    Function to get the index of every cell present in a supercluster.
    This uses pre-compiled jitted functions and numba's OMP implicit parallelization.

    Notes:
    -----
    - `boundscheck` flag: https://stackoverflow.com/a/72736747
    - Need for pre-allocation of arrays because appending is not thread-safe: https://github.com/numba/numba/issues/2408
    - Implicit parallelization: https://numba.pydata.org/numba-doc/latest/user/parallel.html

    """

    nevents = len(supercluster_topo_idx)
    events = [[[0]]] * nevents  # Pre-allocates list of type list[list[list[int]]]

    for i in nb.prange(nevents):
        superclusters = []
        ctidxs = cell_topo_idx[i]  # cell topo idx

        for stidxs in supercluster_topo_idx[i]:
            cells_in_supercluster = []

            for stidx in stidxs:
                for j, ctidx in enumerate(ctidxs):
                    if ctidx == stidx:
                        cells_in_supercluster.append(j)

            superclusters.append(cells_in_supercluster)

        events[i] = superclusters

    return events
