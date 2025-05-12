import uproot
import torch
import os
import numpy as np
import pandas as pd
import tensorflow as tf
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
    """
    We need to first "flatten" the array and then scale, otherwise the MinMaxScaler
    sees each cell as an individual feature and does the scaling wrong :P
    """
    shape = a.shape
    a = a.reshape(-1, 1)

    if do_fit: 
        scaler.fit(a)  

    a_scaled = scaler.transform(a)
    a_scaled = a_scaled.reshape(shape)

    return a_scaled, scaler

def save_scaler(scaler, arch_dir: str, model_name: str):
    dump(scaler, f"{arch_dir}/{model_name}_scaler.bin", compress=True)

def load_scaler(arch_dir: str, model_name: str):
    """Load a saved scaler from the specified directory."""
    scaler_path = f"{arch_dir}/{model_name}_scaler.bin"
    
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
    
    return load(scaler_path)

def save_model(model, arch_dir, model_name):
    torch.save(model.state_dict(), f"{arch_dir}/{model_name}.pth")

def save_training_results(epoch, loss, loss_val, arch_dir, model_name):
    np.savez(
        f"{arch_dir}/{model_name}.npz",
        epoch=epoch,
        loss=loss,
        loss_val=loss_val
    )

def load_cells(signal_path, background_path):
    signal_f = uproot.open(signal_path)
    background_f = uproot.open(background_path)

    signal_dict = signal_f.arrays(library="np")
    background_dict = background_f.arrays(library="np") 

    signal_arrays = np.stack([arr for arr in signal_dict.values()], axis=-1)
    background_arrays = np.stack([arr for arr in background_dict.values()], axis=-1)

    X = np.concatenate([signal_arrays, background_arrays], axis=0)
    Y = np.concatenate([np.ones(signal_arrays.shape[0]), np.zeros(background_arrays.shape[0])], axis=0)
    features = list(signal_dict.keys())

    return X, Y, features

def load_mass_split_shower_shapes(signal_path, background_path, mass_splitting=0.05, exclude_columns=[]):
    signal_f = uproot.open(signal_path)
    background_f = uproot.open(background_path)

    signal_df = signal_f.arrays(library="pd")
    signal_df["label"] = 1

    background_df = background_f.arrays(library="pd")
    background_df["label"] = 0

    # Masses are in GeV
    low_m_mask = signal_df.particle_mass <= mass_splitting
    high_m_mask = signal_df.particle_mass > mass_splitting

    low_m_df = signal_df[low_m_mask]
    high_m_df = signal_df[high_m_mask]
    
    dropped_low_m_df = pd.concat([low_m_df, background_df[:len(low_m_df)]]).drop(labels=exclude_columns, axis=1).dropna()
    dropped_high_m_df = pd.concat([high_m_df, background_df[len(low_m_df):]]).drop(labels=exclude_columns, axis=1).dropna()
    features = list(dropped_low_m_df.columns[:-1])

    data_arrays_low_m = dropped_low_m_df.to_numpy()
    data_arrays_high_m = dropped_high_m_df.to_numpy()

    X_low, Y_low = data_arrays_low_m[:, :-1], data_arrays_low_m[:, -1]
    X_high, Y_high = data_arrays_high_m[:, :-1], data_arrays_high_m[:, -1]

    return X_low, Y_low, X_high, Y_high, features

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

    # Labels need to be "long" to be integer
    Y = Y.type(torch.LongTensor)

    dataset = torch.utils.data.TensorDataset(X, Y)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    return dataloader

def process_data(signal_path, background_path):
    """
    X, Y, _ = utils.load_shower_shapes(
        signal_path, 
        background_path, 
        exclude_columns=["particle_e", "daughter_dR", "particle_mass"]
    )
    """

    X, Y, _ = load_cells(
        signal_path, 
        background_path, 
    )

    X_train, Y_train, X_test, Y_test, X_val, Y_val = train_test_val_split(X, Y)

    # Perform scaling for the energy and two separate position channels
    X_train[:, :, 0], scaler_e = apply_scaling(X_train[:, :, 0], do_fit=True)
    X_train[:, :, 1], scaler_x = apply_scaling(X_train[:, :, 1], scaler=MinMaxScaler(feature_range=(-1,1)), do_fit=True)
    X_train[:, :, 2], scaler_y = apply_scaling(X_train[:, :, 2], scaler=MinMaxScaler(feature_range=(-1,1)), do_fit=True)

    X_val[:, :, 0], _ = apply_scaling(X_val[:, :, 0], scaler=scaler_e, do_fit=False)
    X_val[:, :, 1], _ = apply_scaling(X_val[:, :, 1], scaler=scaler_x, do_fit=False)
    X_val[:, :, 2], _ = apply_scaling(X_val[:, :, 2], scaler=scaler_y, do_fit=False)

    X_test[:, :, 0], _ = apply_scaling(X_test[:, :, 0], scaler=scaler_e, do_fit=False)
    X_test[:, :, 1], _ = apply_scaling(X_test[:, :, 1], scaler=scaler_x, do_fit=False)
    X_test[:, :, 2], _ = apply_scaling(X_test[:, :, 2], scaler=scaler_y, do_fit=False)

    Y_train = tf.keras.utils.to_categorical(Y_train, num_classes=2)
    Y_val = tf.keras.utils.to_categorical(Y_val, num_classes=2)
    Y_test = tf.keras.utils.to_categorical(Y_test, num_classes=2)

    return X_train[:, :, :], Y_train, X_test[:, :, :], Y_test, X_val[:, :, :], Y_val, scaler_e, scaler_x, scaler_y