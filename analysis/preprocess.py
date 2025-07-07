import awkward as ak
import uproot
import numpy as np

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
def _zip_events(data_dir: Path, tree_name: str, calc_m: bool = False, mass_cut_branch: str = "", mass_range: list[float] = [0.,0.]) -> tuple[ak.Array, ...]:
    """
    Zip events

    """
    events = uproot.open(data_dir).get(tree_name)
    if calc_m:
        PARTICLE_VARS.remove("particle_m")
        branches_to_read = [var for var in CELL_VARS + PARTICLE_VARS + DAUGHTER_VARS + CAL_VARS]
        arr: ak.Array = events.arrays(filter_name=branches_to_read)
        arr["particle_m"] = np.sqrt(arr.particle_e**2 - arr.particle_px**2 - arr.particle_py**2 - arr.particle_pz**2)
        print("Masses: ", list(np.round(np.unique(arr["particle_m"]), decimals=7)))
        PARTICLE_VARS.append("particle_m")
    else:
        branches_to_read = [var for var in CELL_VARS + PARTICLE_VARS + DAUGHTER_VARS + CAL_VARS]
        arr: ak.Array = events.arrays(filter_name=branches_to_read)


    if mass_cut_branch != "" and mass_range != [0.,0.]:
        print(f"Applying mass cut on {mass_cut_branch} with range {mass_range}")
        if len(mass_range) != 2:
            raise ValueError("mass_range must be a list of two floats")
        if mass_range[0] > mass_range[1]:
            raise ValueError("mass_range[0] must be less than mass_range[1]")
        mask_lo = arr[mass_cut_branch] >= mass_range[0]
        mask_hi = arr[mass_cut_branch] <= mass_range[1]
        arr= arr[ak.flatten(mask_lo*mask_hi, axis=1)]
        # print("Masses after mass cut: ", list(np.round(np.unique(arr["particle_m"]), decimals=7)))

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
