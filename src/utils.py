import numpy as np
import awkward as ak
import numba as nb


# ---
# Jim Pivarski is a saint: https://stackoverflow.com/a/75226802
# Though this is more useful https://github.com/scikit-hep/awkward/discussions/3147
def get_cells_in_superclusters(supercluster_topo_idx: ak.Array, cells: ak.Array) -> ak.Array:
    return ak.Array(_get_cells_in_superclusters_idx(supercluster_topo_idx, cells))

    
# ---
@nb.jit(nopython = True, parallel = True, boundscheck = True)
def _get_cells_in_superclusters_idx(supercluster_topo_idx: ak.Array, cell_topo_idx: ak.Array):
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
    events = [[[0]]] * nevents # Pre-allocates list of type list[list[list[int]]]

    for i in nb.prange(nevents):
        superclusters = []
        ctidxs = cell_topo_idx[i] # cell topo idx

        for stidxs in supercluster_topo_idx[i]:
            cells_in_supercluster = []

            for stidx in stidxs:
                
                for j, ctidx in enumerate(ctidxs):
                    if ctidx == stidx: cells_in_supercluster.append(j)
        
            superclusters.append(cells_in_supercluster)

        events[i] = superclusters

    return events
