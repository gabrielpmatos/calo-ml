import numpy as np

"""
Calorimeter configuration variables.

NOTE: the segmentation and max phi/eta should go into a config file.
"""

# All in mm.
CAL_SIZE = 144 * 16
CAL_START = -1888.12
ECAL_DX = [4.5, 36, 72]
ECAL_DY = [144, 36, 36]
HCAL_DX = [144, 144, 288]
HCAL_DY = [144, 144, 288]

# Conversion factors for x->eta, y->phi
X_TO_ETA = 0.025 / 36
Y_TO_PHI = 0.025 / 36

# Cell edges in ECAL and HCAL.
_ECAL_X = {f"ECAL{i+1}_X": np.arange(-CAL_SIZE / 2, CAL_SIZE / 2, ECAL_DX[i]) for i in range(0, 3)}

_ECAL_Y = {f"ECAL{i+1}_Y": np.arange(-CAL_SIZE / 2, CAL_SIZE / 2, ECAL_DY[i]) for i in range(0, 3)}

_HCAL_X = {f"HCAL{i+1}_X": np.arange(-CAL_SIZE / 2, CAL_SIZE / 2, HCAL_DX[i]) for i in range(0, 3)}

_HCAL_Y = {f"HCAL{i+1}_Y": np.arange(-CAL_SIZE / 2, CAL_SIZE / 2, HCAL_DY[i]) for i in range(0, 3)}

# Combined into one dictionary.
SEGMENTATION = {**_ECAL_X, **_ECAL_Y, **_HCAL_X, **_HCAL_Y}

"""
Shower shape variables
"""

shower_shapes = [

    "R_had1",
    "R_had",
    "f3",
    "R_eta",
    "w_eta2",
    "R_phi",
    "w_stot",
    "w_s3",
    "f_side",
    "dE_s",
    "E_ratio",
    "f1",

    # New SSVs
    "eta_mod_calo1",
    "phi_mod_calo1",
    "layer_depth_weighted",

]


"""
Branch variables for I/O.
"""

CELL_VARS = [  # in MeV
    "cell_e",
    "cell_x",
    "cell_y",
    "cell_l",
]

PARTICLE_VARS = [  # in GeV
    "particle_e",
    "particle_m",
    "particle_x",
    "particle_y",
    "particle_px",
    "particle_py",
    "particle_pz",
    "particle_pdgId",
]

DAUGHTER_VARS = [  # in GeV
    "daughter_x",
    "daughter_y",
    "daughter_z",
    "daughter_e",
    "daughter_px",
    "daughter_py",
    "daughter_pz",
    "daughter_pdgId",
]

CAL_VARS = [  # in GeV
    "ECAL1_e",
    "ECAL2_e",
    "ECAL3_e",
    "HCAL1_e",
    "HCAL2_e",
    "HCAL3_e",
    "Cal_e",
]
