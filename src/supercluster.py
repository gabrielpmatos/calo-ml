import awkward as ak

# Supercluster class including functions
# to calculate shower shapes from a supercluster
# array record
# Maybe should make these strongly typed...

# Reference on how to expand functionality of awkward:
# https://awkward-array.org/doc/main/reference/ak.behavior.html


class SuperCluster(ak.Array):
    def showershape(self): ...

    def some_other_function(self): ...

    def deltaR_track(self, track_arr): ...
