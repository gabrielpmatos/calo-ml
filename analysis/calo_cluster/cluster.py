import numpy as np
import awkward as ak
from functools import cached_property

from analysis.calo_cluster import cell_utils as utils
from analysis.constants import X_TO_ETA, ECAL_DX, ECAL_DY


class CalorimeterCluster(ak.Array):
    """
    Awkward array class wrapper for cell cluster objects from EM shower.
    See this reference on expanding functionality of awkward arrays with awkward behavior:
    https://awkward-array.org/doc/main/reference/ak.behavior.html

    Shower shapes are defined in table 1 of https://arxiv.org/abs/1908.00005.
    See also in Athena for official implementation:
    https://gitlab.cern.ch/atlas/athena/-/tree/main/Reconstruction/egamma/egammaCaloUtils
    """

    @cached_property
    def max_e_cell(self):
        """
        Return E_{cell}^{max} of the cluster.
        """
        return utils.max_e_cell(self.cells_in_layer(layer=2))

    def cells_in_layer(self, layer):
        """
        Returns the cells in the specified layer.
        """
        return self.cells[self.cells.l == layer]

    @cached_property
    def _merged_strips(self):
        """
        Merge cells in ECAL1 in a window of (40, 2) strips (in cell units).
        The merging is done in the phi direction with a window centered in the cluster E_{cell}^{max}.

        The window size is chosen to match what is done in Athena (though they describe their window
        size in eta in units of cells in the 2nd layer, so we multiply by 8)

        The merging is expensive, but since this is immutable for a cluster array, it's cached.
        """
        cells_in_layer = self.cells_in_layer(layer=1)

        # (5x8)x2 window in (eta (x), phi(y))
        cells_in_window = utils.cells_in_window(cells_in_layer, self.max_e_cell, layer=1, window=(40, 2))

        return utils.merge_cells_in_phi(cells_in_window)

    def barycenter(self, layer=None):
        """
        Returns barycenter in eta-phi (x-y) of cluster per layer if specified, or the entire cluster otherwise.
        The barycenter is the energy weighted position average of the shower:

        x_s = Sum_i E_i * x_i / Sum_i E_i
        y_s = Sum_i E_i * y_i / Sum_i E_i

        where i runs through the cells in the cluster/layer.
        """
        if layer:
            cells_in_layer = self.cells_in_layer(layer=layer)
            e_tot = ak.sum(cells_in_layer.e, axis=-1)
            x_s = ak.sum(cells_in_layer.x * cells_in_layer.e, axis=-1) / e_tot
            y_s = ak.sum(cells_in_layer.y * cells_in_layer.e, axis=-1) / e_tot

        else:
            e_tot = ak.sum(self.cells.e, axis=-1)
            x_s = ak.sum(self.cells.x * self.cells.e, axis=-1) / e_tot
            y_s = ak.sum(self.cells.y * self.cells.e, axis=-1) / e_tot

        return (x_s, y_s)

    def eta_mod_calo1(self) -> ak.Array:
        """
        Returns the value of the cluster barycenter eta in the *first* layer modulo the size of a strip cell.
        This measures how close to the edge of a strip cell the shower is.

        We use the first layer here because it provides the largest granularity for overlapping signatures.
        """
        return self.barycenter(layer=1)[0] % ECAL_DX[0]
    
    def phi_mod_calo1(self) -> ak.Array:
        """
        Returns the value of the cluster barycenter phi in the *first* layer modulo the size of a strip cell.
        This measures how close to the edge of a strip cell the shower is.
        """
        return self.barycenter(layer=1)[1] % ECAL_DY[0]

    def layer_depth_weighted(self) -> ak.Array:
        """
        Returns the value of the cluster layers weighted by their energy, normalized by the total energy.
        The sum of the layers is done from 1 to 4 since the rest of the HCAL has very little contribution.
        """
        return (self.ECAL1_e * 1 + self.ECAL2_e * 2 + self.ECAL3_e * 3 + self.HCAL1_e * 4) / self.Cal_e

    # ------
    # ATLAS SSVs 

    def R_had1(self):
        """
        Hadronic leakage. NOTE: should the denominator here be ECAL_e or Cal_e?

        Ratio of E_T in the first layer of HCAL to E_T of EM cluster.
        """
        return (self.HCAL1_e) / (self.ECAL1_e + self.ECAL2_e + self.ECAL3_e)

    def R_had(self):
        """
        Hadronic leakage.

        Ratio of total E_T in the HCAL to E_T in ECAL.
        """
        return (self.HCAL1_e + self.HCAL2_e + self.HCAL3_e) / (self.ECAL1_e + self.ECAL2_e + self.ECAL3_e)

    def f3(self) -> ak.Array:
        """
        EM third layer.

        Ratio of the energy in the third layer to the total energy in the EM calorimeter
        """
        return self.ECAL3_e / self.Cal_e

    def R_eta(self):
        """
        EM second layer. Middle eta energy ratio.

        Ratio of the sum of energies of cells in 3x7 (eta, phi) rectangle to the sum of energies
        measured in a 7x7 rectangle, both centered around the most energetic cell.
        """
        cells_in_layer = self.cells_in_layer(layer=2)

        # 3x7 window in (eta (x), phi (y))
        cells_in_window = utils.cells_in_window(cells_in_layer, self.max_e_cell, layer=2, window=(3, 7))
        E_3x7 = ak.sum(cells_in_window.e, axis=-1)

        # 7x7 window in (eta (x), phi (y))
        cells_in_window = utils.cells_in_window(cells_in_layer, self.max_e_cell, layer=2, window=(7, 7))
        E_7x7 = ak.sum(cells_in_window.e, axis=-1)

        return E_3x7 / E_7x7

    def w_eta2(self):
        """
        EM second layer. Middle lateral width

        Measures the shower lateral width in the second layer in a window of 3x5 (eta, phi) cells.
        """
        cells_in_layer = self.cells_in_layer(layer=2)

        # 3x5 window in (eta (x), phi (y))
        cells_in_window = utils.cells_in_window(cells_in_layer, self.max_e_cell, layer=2, window=(3, 5))

        # Total energy in 3x5 window (i.e. Sum_i E_i)
        E_3x5 = ak.sum(cells_in_window.e, axis=-1)

        return np.sqrt(
            ak.sum(cells_in_window.e * (cells_in_window.x * X_TO_ETA) ** 2, axis=-1) / E_3x5
            - (ak.sum(cells_in_window.e * (cells_in_window.x * X_TO_ETA), axis=-1) / E_3x5) ** 2
        )

    def R_phi(self):
        """
        EM second layer. Middle phi energy ratio.

        Ratio of the sum of energies of cells in 3x3 (eta, phi) rectangle to the sum of energies
        measured in a 3x7 rectangle, both centered around the most energetic cell.
        """
        cells_in_layer = self.cells_in_layer(layer=2)

        # 3x3 window in (eta (x), phi (y))
        cells_in_window = utils.cells_in_window(cells_in_layer, self.max_e_cell, layer=2, window=(3, 3))
        E_3x3 = ak.sum(cells_in_window.e, axis=-1)

        # 3x7 window in (eta (x), phi (y))
        cells_in_window = utils.cells_in_window(cells_in_layer, self.max_e_cell, layer=2, window=(3, 7))
        E_3x7 = ak.sum(cells_in_window.e, axis=-1)

        return E_3x3 / E_3x7

    def w_stot(self):
        """
        EM first layer. Front lateral width of total shower.

        Measures shower width along eta using ~20 (i.e. in d_eta = 0.0625) strips around the maximum energy strip.
        """
        merged_strips = self._merged_strips
        max_strips = utils.max_e_cell(merged_strips)
        X_TO_IDX = 1 / ECAL_DX[0]

        # Pick 20 strips centered around max
        cells_in_window = utils.cells_in_window(merged_strips, max_strips, layer=1, window=(20, None))

        return np.sqrt(
            ak.sum(cells_in_window.e * ((cells_in_window.x - max_strips.x) * X_TO_IDX) ** 2, axis=-1)
            / ak.sum(cells_in_window.e, axis=-1)
        )

    def w_s3(self):
        """
        EM first layer. Front lateral width of 3 strips.

        Measures shower width along eta using the two strips around the maximum energy strip.
        """
        merged_strips = self._merged_strips
        max_strips = utils.max_e_cell(merged_strips)
        X_TO_IDX = 1 / ECAL_DX[0]

        # Pick 3 strips centered around max
        cells_in_window = utils.cells_in_window(merged_strips, max_strips, layer=1, window=(3, None))

        return np.sqrt(
            ak.sum(cells_in_window.e * ((cells_in_window.x - max_strips.x) * X_TO_IDX) ** 2, axis=-1)
            / ak.sum(cells_in_window.e, axis=-1)
        )

    def f_side(self):
        """
        EM first layer. Front side energy ratio.

        Measures lateral containment of the shower along eta direction by calculating energy fraction
        outside core of three central cells, within seven cells.
        """
        merged_strips = self._merged_strips
        max_strips = utils.max_e_cell(merged_strips)

        # E(+-3)
        cells_in_window = utils.cells_in_window(merged_strips, max_strips, layer=1, window=(7, None))
        Epm3 = ak.sum(cells_in_window.e, axis=-1)

        # E(+-1)
        cells_in_window = utils.cells_in_window(merged_strips, max_strips, layer=1, window=(3, None))
        Epm1 = ak.sum(cells_in_window.e, axis=-1)

        return (Epm3 / Epm1) - 1

    def dE_s(self):
        """
        EM first layer. Front second maximum difference.

        Difference between the energy of the second highest energy strip cell to the minimum energy
        strip cell between the highest and second highest energy strip.

        If there's no second maxima in ECAL1, dE_s = 0.
        """
        merged_strips = self._merged_strips

        # Get max and second max strips
        max_strips = utils.max_e_cell(merged_strips)
        second_max_strips = utils.second_local_max_e_cell(merged_strips)

        # Get cells between max and second max. Events without a second max in the strips are padded with -9999.
        # The mirror selection accounts for if the second max x position is greater than the max x.
        is_valid = second_max_strips.x > -9999.0
        eta_selection = (second_max_strips.x <= merged_strips.x) & (max_strips.x >= merged_strips.x)
        eta_selection_mirror = (max_strips.x <= merged_strips.x) & (second_max_strips.x >= merged_strips.x)
        cells_in_window = ak.mask(merged_strips, (eta_selection | eta_selection_mirror) & is_valid)

        # Get min between max and second max
        min_strips = utils.min_e_cell(cells_in_window)

        # Ak.mask fills events with no second max with None so we can still broadcast operations.
        # Here we replace None with zeros before returning.
        return ak.fill_none(second_max_strips.e - min_strips.e, value=0.0)

    def E_ratio(self):
        """
        EM first layer. Front maxima relative ratio.

        Measures relative difference between the energy of the strip cell with highest energy to the cell
        with the second highest energy.

        If there's no second maxima in ECAL1, E_ratio = 1.
        """
        merged_strips = self._merged_strips

        # Get max and second max strips
        max_strips = utils.max_e_cell(merged_strips)
        second_max_strips = utils.second_local_max_e_cell(merged_strips)

        return (max_strips.e - second_max_strips.e) / (max_strips.e + second_max_strips.e)

    def f1(self) -> ak.Array:
        """
        EM first layer.

        Ratio of the energy in the first layer to the total energy in the EM calorimeter
        """
        return self.ECAL1_e / self.Cal_e

# ---
def make_cluster(cells: ak.Array, calo: ak.Array):
    """
    Creates awkward array with cluster objects.

    This function combines two awkward arrays, `cells` and `calo`, into a single awkward
    array of cluster objects. The resulting array is assigned a custom behavior
    associated with the "cluster" type.

    Parameters
    ----------
    cells : ak.Array
        Awkward array containing cell-level data. Represents individual calorimeter 
        cells and their attributes.
    calo : ak.Array
        Awkward array containing aggregate information from the shower (e.g. energy in
        layer 1, layer 2, total energy, etc.).

    Returns
    -------
    ak.Array
        Awkward array with cluster objects containing all cells & shower shape variables.

    Examples
    --------
    >>> from preprocess.event_processing import zip_events
    >>> from analysis.calo_cluster import make_cluster
    >>> cells, particles, daughters, calo = zip_events(infile, tree_name)
    >>> clusters = make_cluster(cells, calo)
    """

    ak.behavior["*", "cluster"] = CalorimeterCluster

    return ak.zip(
        {"cells": cells} | {var: calo[var] for var in calo.fields},
        depth_limit=1,
        with_name="cluster",
    )
