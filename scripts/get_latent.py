import pathlib
import torch
import yaml
import h5py
from lightning.pytorch.trainer.trainer import Trainer
from salt.data.datamodules import SaltDataModule
from salt.modelwrapper import ModelWrapper
from salt.utils.tensor_utils import flatten_tensor_dict, masked_softmax

config_path = "/data/users/gpm2117/calo_sim/calo-ml/analysis/salt/logs/pj_gnn_regr_v3_20250210-T065729/config.yaml"
ckpt_path = "/data/users/gpm2117/calo_sim/calo-ml/analysis/salt/logs/pj_gnn_regr_v3_20250210-T065729/ckpts/epoch=097-val_loss=0.11995.ckpt"
test_file = "/data/users/gpm2117/calo_sim/calo-ml/samples/hdf5/alp_gamma_50_100_GeV_slice_TEST.h5"
outfile = "alp_gamma_50_100_GeV_TEST_LATENT.h5"

# Function to append data to an HDF5 file
def append_to_hdf5(file_path, dataset_name, new_data):
    """
    Append new data to a dataset in an HDF5 file.

    Parameters:
    - file_path: Path to the HDF5 file.
    - dataset_name: Name of the dataset to append to.
    - new_data: The new data to append (numpy array).

    Thanks ChatGPT
    """
    with h5py.File(file_path, "a") as f:
        if dataset_name in f:
            # Dataset exists; resize it and append new data
            dset = f[dataset_name]
            current_size = dset.shape[0]
            new_size = current_size + new_data.shape[0]
            dset.resize((new_size, *dset.shape[1:]))
            dset[current_size:new_size] = new_data
        else:
            # Dataset doesn't exist; create it with an unlimited max size
            max_shape = (None,) + new_data.shape[1:]  # Unlimited along the first axis
            f.create_dataset(dataset_name, data=new_data, maxshape=max_shape, chunks=True)

def get_attention_weights(x, pad_mask, model):
    x_flat = flatten_tensor_dict(x, exclude=["objects"])

    if pad_mask is not None:
        pad_mask = torch.cat(list(pad_mask.values()), dim=1).unsqueeze(-1)

    weights = masked_softmax(model.model.pool_net.gate_nn(x_flat), pad_mask, dim=1)
    return weights, x_flat

def main():
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Load model
    model = ModelWrapper.load_from_checkpoint(ckpt_path)
    model.to("cpu")
    model.eval()
    model.freeze()

    # Data module
    data_module = SaltDataModule(**config["data"])
    trainer = Trainer(logger=False)
    data_module.trainer = trainer
    data_module.test_file = test_file
    data_module.setup(stage="test")
    dataloader = data_module.test_dataloader()

    for batch in dataloader:
        preds, labels, pad_masks, _ = model.shared_step(batch)
        weights, x_flat = get_attention_weights({"embed_xs": preds["embed_xs"]}, pad_mask=pad_masks, model=model)    
        append_to_hdf5(outfile, "jets_classification", preds["jets"]["jets_classification"].numpy())
        append_to_hdf5(outfile, "alp_mass_regression", preds["jets"]["alp_mass_regression"].numpy())
        append_to_hdf5(outfile, "embed_xs", preds["embed_xs"].numpy())
        append_to_hdf5(outfile, "global_rep", preds["global_rep"].numpy())
        append_to_hdf5(outfile, "attention_weights", weights.numpy())
        append_to_hdf5(outfile, "truth_label", labels["jets"]["truth_label"].numpy())
        append_to_hdf5(outfile, "particle_m", labels["jets"]["particle_m"].numpy())

if __name__ == "__main__":
    main()


    
