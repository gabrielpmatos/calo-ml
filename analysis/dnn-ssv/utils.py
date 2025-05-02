import uproot
import torch
import numpy as np
import pandas as pd
from sklearn.utils import shuffle
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from joblib import dump, load

def np_to_torch(a: np.ndarray):
    """
    Convert numpy array to torch tensor
    """
    return torch.tensor(a.astype(np.float32))

def apply_scaling(a: np.ndarray, scaler=MinMaxScaler(), do_fit=True):
    if do_fit: 
        scaler.fit(a)  

    a_scaled = scaler.transform(a)
    return a_scaled, scaler

def save_scaler(scaler, arch_dir: str, model_name: str):
    dump(scaler, f"{arch_dir}/{model_name}_scaler.bin", compress=True)

def save_model(model, arch_dir, model_name):
    torch.save(model.state_dict(), f"{arch_dir}/{model_name}.pth")

def save_training_results(epoch, loss, loss_val, arch_dir, model_name):
    np.savez(
        f"{arch_dir}/{model_name}.npz",
        epoch=epoch,
        loss=loss,
        loss_val=loss_val
    )

def load_shower_shapes(signal_path, background_path, exclude_columns=[]):
    """
    Load shower shape variables from ROOT signal and background file and
    one-hot encodes the data
    """
    signal_f = uproot.open(signal_path)
    background_f = uproot.open(background_path)

    dfs = []
    for f, label in zip([signal_f, background_f], [1, 0]):
        df = f.arrays(library="pd")
        df["label"] = label
        dfs.append(df)

    # Consolidated dataframe with dropped columns
    dropped_df = pd.concat(dfs).drop(labels=exclude_columns, axis=1).dropna()
    features = list(dropped_df.columns[:-1])

    # Convert to numpy arrays
    data_arrays = dropped_df.to_numpy()
    X, Y = data_arrays[:, :-1], data_arrays[:, -1]

    return X, Y, features

def train_test_val_split(X, Y, split_ratios=[0.8, 0.1, 0.1], random_state=42):
    train_ratio, test_ratio, val_ratio = split_ratios
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=(1-train_ratio), random_state=random_state)
    X_val, X_test, Y_val, Y_test = train_test_split(X_test, Y_test, test_size=test_ratio/(test_ratio + val_ratio), random_state=random_state)

    return X_train, Y_train, X_test, Y_test, X_val, Y_val

def inputs_to_dataloader(X, Y, batch_size):
    X, Y = np_to_torch(X), np_to_torch(Y)
    dataset = torch.utils.data.TensorDataset(X, Y)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    return dataloader