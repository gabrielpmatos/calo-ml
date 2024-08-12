import awkward as ak

from functools import cached_property

# Supercluster class including functions
# to calculate shower shapes from a supercluster
# array record
# Maybe should make these strongly typed...

# Reference on how to expand functionality of awkward:
# https://awkward-array.org/doc/main/reference/ak.behavior.html


class SuperCluster(ak.Array):
    """
    Awkward array class wrapper for supercluster objects.

    Shower shapes are defined in table 1 of https://arxiv.org/abs/1908.00005
    """

    @cached_property
    def max_E_cell(self) -> ak.Array:
        """
        Returns cell object with maximum energy deposited. This is cached because it's called a lot.
        """
        return self.cells[ak.argsort(self.cells.e, ascending=False, axis=-1)][:,:, 0]

    def R_had(self): ...

    def f3(self) -> ak.Array:
        """
        Ratio of the energy in the third layer to the total energy in the EM calorimeter
        """
        return ak.sum(self.cells.e[self.cells.layer == 2], axis=-1) / ak.sum(self.cells.e, axis=-1)

    def R_eta(self): ...

    def w_eta2(self): ...

    def R_phi(self): ...

    def w_stot(self): ...

    def w_s3(self): ...

    def f_side(self): ...

    def dE_s(self): ...

    def E_ratio(self):
        """
        First Layer: Ratio of the energy difference between the maximum energy deposit and the energy deposit 
        in a secondary maximum in the cluster to the sum of these energies
        """
        first_layer = self.cells[self.cells.layer == 0]               #only use cells in the first layer
        two_cells = first_layer[ak.count(first_layer.e, axis =-1)>=3] #only use clusters with more than 1 cell in the first layer
        max_E = two_cells[ak.argsort(two_cells.e, ascending=False, axis=-1)][:,:, 0]
        max2_E = two_cells[ak.argsort(two_cells.e, ascending=False, axis=-1)][:,:, 1]
        return ((max_E.e - max2_E.e)/(max_E.e + max2_E.e))

    def f1(self) -> ak.Array:
        """
        Ratio of the energy in the first layer to the total energy in the EM calorimeter
        """
        return ak.sum(self.cells.e[self.cells.layer == 0], axis=-1) / ak.sum(self.cells.e, axis=-1)


# NOTE: we can (maybe?) create electron and photon supercluster classes that inherit
# from the above since they have different shower shape variables.
