import argparse
import os
import numpy as np
import utils
from model import DNN
import torch 
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import h5py
import yaml
import typer



def test(config, layers, n_inputs, model_path, device):

    model = DNN(layers=layers, n_inputs=n_inputs, device=device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    return model



def save_predictions(config, Y_pred):
    file_path = config["data"]["test_file"]

    with h5py.File(file_path, "r+") as f:
        # Access (or verify) the 'jets' group
        if "jets" not in f:
            raise KeyError("'jets' group not found in the HDF5 file!")

        jets_group = f["jets"]

        data = jets_group[:]
        if len(data) != len(Y_pred):
            raise ValueError(f"Length mismatch: {len(Y_pred)} vs {len(data)}")

        # Create a new compound dtype with one extra field
        new_dtype = np.dtype(list(data.dtype.descr) + [("DNN_prediction", np.float32)])

        # Copy old data into new structured array
        new_data = np.empty(data.shape, dtype=new_dtype)
        for name in data.dtype.names:
            if name != "DNN_prediction":
                new_data[name] = data[name]
        new_data["DNN_prediction"] = np.asarray(Y_pred, dtype=np.float32)

        # Replace the old dataset
        del f["jets"]
        f.create_dataset("jets", data=new_data, compression="gzip")

        print("Saved predictions under 'jets/prediction'")



def ROC_curve(config, Y_test, Y_pred):
    # Compute ROC curve and ROC area
    fpr, tpr, _ = roc_curve(Y_test, Y_pred)
    roc_auc = auc(fpr, tpr)
    
    # Plot
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    model_name = config["model"]["name"]
    plt.title(f'ROC Curve — {model_name}')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    plt.savefig(f"{config['archive_dir']}/{config['model']['name']}_roc_curve.png")


def main(config_file):
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)

    X_test, Y_test, _, _ = utils.load_data(config, "test")
    
    device = config["trainer"]["accelerator"]
    layers = config["model"]["layers"]
    n_inputs = config["data"]["n_inputs"]
    model_path = f"{config['archive_dir']}/{config['model']['name']}.pth"

    model = test(config, layers, n_inputs, model_path, device)

    Y_pred = model.predict(X_test.copy())
    Y_pred = Y_pred.squeeze()

    save_predictions(config, Y_pred)

    ROC_curve(config, Y_test, Y_pred)
    

if __name__ == "__main__":
    #main("photon_jets_dnn_cc.yaml")
    typer.run(main)