import awkward as ak
import numba as nb
import numpy as np

from analysis.constants import ECAL_DX, ECAL_DY

# ---
def max_e_cell(cells) -> ak.Array:
    """
    Returns cell object with highest energy in the given cell array.
    """
    return cells[ak.argmax(cells.e, axis=-1, keepdims=True)][:, 0]  # Flatten array w/out removing Nones


# ---
def second_local_max_e_cell(cells) -> ak.Array:
    """
    Returns cell object with the second highest energy in the given cell array.
    This is a local max used in the shower shapes of ECAL1, so it ensures that:

    1) The cell is not the max energy strip cell
    2) The adjacent left and right cells of the second max have lower energy than the second max
    3) The second max strip is at least one strip away from the max energy strip cell
    """
    max_cell = max_e_cell(cells)

    # Sort cells in eta to make getting adjacent cells easier
    sorted_cells = cells[ak.argsort(cells.x, axis=-1)]

    return ak.zip(
        dict(zip(("x", "y", "e"), _second_local_max_e_cell(sorted_cells.x, sorted_cells.y, sorted_cells.e, max_cell.e)))
    )


# ---
def min_e_cell(cells) -> ak.Array:
    """
    Returns cell object with the minimum energy in the given cell array.
    """
    return cells[ak.argmin(cells.e, axis=-1, keepdims=True)][:, 0]


# ---
def cells_in_window(cells, max_cell, layer: int, window: tuple[int, int]):
    """
    Calculates cells in window around max cell in units of the specified layer.
    """
    DX, DY = ECAL_DX[layer - 1], ECAL_DY[layer - 1]
    eta_selection, phi_selection = (cells.e > -9999.0), (cells.e > -9999.0)  # All true selection

    if window[0]:
        NX = window[0] / 2
        eta_selection = ((max_cell.x - NX * DX) <= cells.x) & (cells.x <= (max_cell.x + NX * DX))

    if window[1]:
        NY = window[1] / 2
        phi_selection = ((max_cell.y - NY * DY) <= cells.y) & (cells.y <= (max_cell.y + NY * DY))

    return cells[eta_selection & phi_selection]


# ---
def merge_cells_in_phi(cells):
    return ak.zip(dict(zip(("x", "y", "e"), _merge_cells_in_phi(cells.x, cells.y, cells.e))))


"""
Just-in-time compiled helper functions.
"""


# ---
@nb.jit(nopython=True, parallel=True, boundscheck=True)
def _second_local_max_e_cell(ceta: ak.Array, cphi: ak.Array, ce: ak.Array, max_cell_e: ak.Array):
    """
    Find second local maximum. If a second local maximum doesn't exist, fill eta, phi
    position with -9999 and sets energy to 0.
    """
    nevents = len(ce)
    seceta = [-9999.0] * nevents
    secphi = [-9999.0] * nevents
    sece = [0.0] * nevents

    for i in nb.prange(nevents):
        ncells = len(ce[i])

        for j in range(1, ncells - 1):
            eta = ceta[i][j]
            phi = cphi[i][j]
            e = ce[i][j]

            eleft = ce[i][j - 1]
            eright = ce[i][j + 1]

            # Ensures you are at a local max that's not the maximum energy cell
            if (e > eleft) and (e > eright) and (e < max_cell_e[i]) and (e > sece[i]):
                seceta[i] = eta
                secphi[i] = phi
                sece[i] = e

    return seceta, secphi, sece


# ---
@nb.jit(nopython=True, parallel=True, boundscheck=True)
def _merge_cells_in_phi(ceta: ak.Array, cphi: ak.Array, ce: ak.Array):
    """
    Merge cells in phi direction. Phi values are returned as 0.0.
    """

    # Pre-allocates containers for merged cells of type list[list[int]]
    nevents = len(ce)
    meta = [[0.0]] * nevents
    mphi = [[0.0]] * nevents
    me = [[0.0]] * nevents

    for i in nb.prange(nevents):
        evt_ceta = []
        evt_cphi = []
        evt_ce = []

        ncells = len(ce[i])
        j = 0
        while j < ncells:
            eta, e = ceta[i][j], ce[i][j]

            k = j + 1
            while k < ncells:
                # If cells have the same eta, merge them
                if ceta[i][k] == eta:
                    e += ce[i][k]
                    k += 1
                else:
                    break

            evt_ceta.append(eta)  # Keep same eta
            evt_cphi.append(0.0)  # Set phis to zero
            evt_ce.append(e)  # Combine energies

            j = k

        meta[i] = evt_ceta
        mphi[i] = evt_cphi
        me[i] = evt_ce

    return meta, mphi, me




def eta_from_p(array: ak.Array) -> ak.Array:
    '''
    calculate the opening angle in x from the momentum
    '''
    return np.arctan((array.px/array.pz))

def phi_from_p(array: ak.Array) -> ak.Array:
    '''
    calculate the opening angle in y from the momentum
    '''
    return np.arctan((array.py/array.pz))

def delta_R(daughters: ak.Array) -> ak.Array:
    daughters = daughters[..., :2]      # only take the first two daughters
    daughter_0 = daughters[..., ...,1:] # take the first daughter
    daughter_1 = daughters[..., ...,:1] # take the second daughter

    #note: we add the angle, instead of subtracting like ATLAS becuase of diffrence in calulation of angles
    return np.sqrt((phi_from_p(daughter_0) + phi_from_p(daughter_1))**2 + (eta_from_p(daughter_0) + eta_from_p(daughter_1))**2)
