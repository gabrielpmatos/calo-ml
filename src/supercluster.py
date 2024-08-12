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

    def E_ratio(self): ...

    def f1(self) -> ak.Array:
        """
        Ratio of the energy in the first layer to the total energy in the EM calorimeter
        """
        return ak.sum(self.cells.e[self.cells.layer == 0], axis=-1) / ak.sum(self.cells.e, axis=-1)


# NOTE: we can (maybe?) create electron and photon supercluster classes that inherit
# from the above since they have different shower shape variables.
