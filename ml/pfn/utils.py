import uproot
import torch
import os
import h5py
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils import shuffle
from sklearn.preprocessing import MinMaxScaler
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

def load_cells(file_path, features_to_exclude=None):
    """
    Load individual calorimeter cell data from HDF5 file.
    Uses cell_e, cell_x, cell_y, cell_l as the 4 features per cell.
    """
    if features_to_exclude is None:
        features_to_exclude = []
    
    with h5py.File(file_path, "r") as f:
        consts = f['consts']
        jets = f['jets']  # For truth labels
        
        cell_features = ['cell_e', 'cell_x_sub_barycenter', 'cell_y_sub_barycenter', 'cell_l']
        
        selected_features = [feat for feat in cell_features if feat not in features_to_exclude]
        
        # Get truth labels from jets dataset
        truth_labels = jets['truth_label'][:]
        signal_mask = truth_labels == 1
        background_mask = truth_labels == 0
        
        signal_count = np.sum(signal_mask)
        background_count = np.sum(background_mask)
        total_count = signal_count + background_count
        print(f"Signal count: {signal_count}, Background count: {background_count}, Total count: {total_count}")
        
        signal_indices = np.where(signal_mask)[0]
        background_indices = np.where(background_mask)[0]
        
        # Structure: (events, max_cells, n_features)
        n_events, max_cells = consts['cell_e'].shape
        n_features = len(selected_features)
        
        X = np.zeros((total_count, max_cells, n_features))
        
        for i, feat in enumerate(selected_features):
            X[:signal_count, :, i] = consts[feat][:][signal_indices]
            X[signal_count:, :, i] = consts[feat][:][background_indices]
        
        Y = np.zeros(total_count)
        Y[:signal_count] = 1.0
        
    return X, Y, selected_features

def load_mass(file_path):
    """
    Load mass from HDF5 file.
    """
    with h5py.File(file_path, "r") as f:
        jets = f['jets']  # For truth labels
        consts = f['consts']
        # Get truth labels from jets dataset
        truth_labels = jets['truth_label'][:]
        signal_mask = truth_labels == 1
        background_mask = truth_labels == 0
        
        signal_count = np.sum(signal_mask)
        background_count = np.sum(background_mask)
        total_count = signal_count + background_count
        print(f"Signal count: {signal_count}, Background count: {background_count}, Total count: {total_count}")
        
        signal_indices = np.where(signal_mask)[0]
        background_indices = np.where(background_mask)[0]
        
        m = np.zeros((total_count,))

        m[:signal_count] = jets["particle_m"][signal_indices]
        m[signal_count:] = jets["particle_m"][background_indices]

    return m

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

def inputs_to_dataloader(X, Y, batch_size):
    X, Y = np_to_torch(X), np_to_torch(Y)

    # Labels need to be "long" to be integer
    Y = Y.type(torch.LongTensor)

    dataset = torch.utils.data.TensorDataset(X, Y)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    return dataloader

def process_data(train_path, val_path, test_path):
    """
    X, Y, _ = utils.load_shower_shapes(
        signal_path, 
        background_path, 
        exclude_columns=["particle_e", "daughter_dR", "particle_mass"]
    )
    """

    X_train, Y_train, features = load_cells(train_path)
    X_val, Y_val, _ = load_cells(val_path)
    X_test, Y_test, _ = load_cells(test_path)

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

    return X_train[:, :, :], Y_train, X_val[:, :, :], Y_val, X_test[:, :, :], Y_test, scaler_e, scaler_x, scaler_y
    