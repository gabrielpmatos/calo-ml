import argparse
import h5py
from pathlib import Path
import numpy as np
import yaml
from sklearn.model_selection import train_test_split

def train_test_val_split(X, Y, split_ratios=[0.8, 0.1, 0.1], random_state=42):
    train_ratio, test_ratio, val_ratio = split_ratios
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=(1-train_ratio), random_state=random_state)
    X_val, X_test, Y_val, Y_test = train_test_split(X_test, Y_test, test_size=test_ratio/(test_ratio + val_ratio), random_state=random_state)
    return X_train, Y_train, X_test, Y_test, X_val, Y_val

def write_to_hdf5(jets, consts, out_prefix, train_test_val_type):
    outpath = f"{out_prefix}_{train_test_val_type}.h5"

    # The shapes are getting messed up after the train/test/val split for some reason...
    jets = jets.reshape((jets.shape[0],))
    consts = consts.reshape((consts.shape[0], consts.shape[-1]))

    with h5py.File(outpath, "w") as outfile:
        jet_dset = outfile.create_dataset("jets", shape=jets.shape, dtype=jets.dtype)
        const_dset = outfile.create_dataset(
            "consts", shape=consts.shape, dtype=consts.dtype
        )
        jet_dset[...] = jets
        const_dset[...] = consts[...]

def write_class_dict(jets, out_prefix):
    # Should make this determine actual weights for the classes...
    with open(f'{out_prefix}_class_dict.yaml', 'w') as outfile:
        yaml.dump({"jets": {"truth_label": [1.0, 1.0] }}, outfile)

def write_norm_dict(jets, consts, out_prefix):
    norm_dict = {"jets": {}, "consts": {}}

    for name in jets.dtype.names:
        if name in ["particle_m", "particle_e", "particle_pz", "daughter_dR", "event_number", "truth_label"]: 
            continue

        norms = {"mean": float(np.mean(jets[name])), "std": float(np.std(jets[name]))}
        norm_dict["jets"][name] = norms

    for name in consts.dtype.names:

        norms = {"mean": float(np.mean(consts[name])), "std": float(np.std(consts[name]))}
        norm_dict["consts"][name] = norms

    with open(f'{out_prefix}_norm_dict.yaml', 'w') as outfile:
        yaml.dump(norm_dict, outfile)

def select_alps(jets, particle_e=(0, np.inf), particle_m=(0, np.inf)):
    # Event pick the right ALP events
    index = np.arange(0, jets.shape[0])

    #alps = jets[jets["truth_label"] == 1]
    alp_mask = (
        ((jets["particle_e"] > particle_e[0]) & (jets["particle_e"] < particle_e[1])) &
        ((jets["particle_m"] > particle_m[0]) & (jets["particle_m"] < particle_m[1])) &
        (jets["truth_label"] == 1)
    ).flatten()

    # Event pick gammas to match ALP statistics
    n_alp_events = np.sum(alp_mask)
    gamma_indices = np.where((jets["particle_e"] > particle_e[0]) & (jets["particle_e"] < particle_e[1]) & (jets["truth_label"] == 0))[0]
    sampled_gamma_indices = np.random.choice(gamma_indices, n_alp_events, replace=False)
    gamma_mask = np.zeros(index.shape, dtype=bool)
    gamma_mask[sampled_gamma_indices] = True

    return (alp_mask | gamma_mask)

def main(infile, out_prefix):

    # Load HDF5 data
    f = h5py.File(infile, "r")
    jets = f.get("jets")[:]
    consts = f.get("consts")[:]

    # Pick only valid events without NaNs
    valid_mask = np.argwhere(
        (~(jets != jets)) & np.all(~(consts != consts), axis=1)
    )

    valid_jets = jets[valid_mask]
    valid_consts = consts[valid_mask]

    #selection_mask = select_alps(valid_jets, particle_e=(0, 150), particle_m=(0, 0.25))
    #valid_jets = valid_jets[selection_mask]
    #valid_consts = valid_consts[selection_mask]

    write_class_dict(valid_jets, out_prefix)
    # This should only normalize to the training set, but shouldn't be a huge deal...
    write_norm_dict(valid_jets, valid_consts, out_prefix)

    jets_train, consts_train, jets_test, consts_test, jets_val, consts_val = train_test_val_split(valid_jets, valid_consts)
    dsets = [(jets_train, consts_train),
             (jets_test, consts_test),
             (jets_val, consts_val)]

    for data, train_test_val_type in zip(dsets, ["TRAIN", "TEST", "VAL"]):
        write_to_hdf5(*data, out_prefix, train_test_val_type)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process ROOT files and save to HDF5.")
    parser.add_argument("--infile", "-i", type=str, help="Input ROOT file")
    parser.add_argument("--out_prefix", "-o", type=str, help="Output prefix for HDF5 files")
    args = parser.parse_args()
    infile = Path(args.infile)
    out_prefix = Path(args.out_prefix)

    main(infile, out_prefix)
