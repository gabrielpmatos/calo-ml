import awkward as ak
import uproot

from pathlib import Path
from constants import CELL_VARS, PARTICLE_VARS, DAUGHTER_VARS, CAL_VARS
from cluster import CalorimeterCluster

ak.behavior["*", "cluster"] = CalorimeterCluster

def zero_pad_ak_array(a: ak.Array, n_max: int, pad_value = 0):
    return ak.fill_none(ak.pad_none(a, n_max, clip=True), pad_value) 

# ---
def _make_cluster(cells: ak.Array, calo: ak.Array):
    """
    Make clusters
    """
    return ak.zip(
        {"cells": cells} | {var: calo[var] for var in calo.fields},
        depth_limit=1,
        with_name="cluster",
    )


# ---
def _zip_events(data_dir: Path, tree_name: str) -> tuple[ak.Array, ...]:
    """
    Zip events

    """
    events = uproot.open(data_dir).get(tree_name)
    branches_to_read = [var for var in CELL_VARS + PARTICLE_VARS + DAUGHTER_VARS + CAL_VARS]

    arr: ak.Array = events.arrays(filter_name=branches_to_read)

    cells = ak.zip({var.replace("cell_", ""): arr[var] for var in CELL_VARS})
    particles = ak.zip({var.replace("particle_", ""): arr[var] for var in PARTICLE_VARS})
    daughters = ak.zip({var.replace("daughter_", ""): arr[var] for var in DAUGHTER_VARS})
    calo = ak.zip({var: arr[var] for var in CAL_VARS})

    return (
        cells,
        particles,
        daughters,
        calo,
    )
