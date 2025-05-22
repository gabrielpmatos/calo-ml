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
    Load cell data from an HDF5 file into a 3D array format.
    
    Parameters:
    -----------
    file_path : str
        Path to the HDF5 file
    features_to_exclude : list, optional
        List of feature names to exclude from the data
        
    Returns:
    --------
    X : numpy.ndarray
        3D feature array with shape (samples, cells, channels)
        where channels are [energy, x_position, y_position]
    Y : numpy.ndarray
        Target vector (1 for signal, 0 for background)
    features : list
        List of feature names
    """
    if features_to_exclude is None:
        features_to_exclude = ['event_number', 'truth_label']
    
    with h5py.File(file_path, "r") as f:
        jets = f['jets']
        
        # Identify which fields correspond to energy, x, and y positions
        energy_field = 'particle_e'
        x_position_field = 'barycenter_x'  # or 'barycenter_x'
        y_position_field = 'barycenter_y'  # or 'barycenter_y'
        
        truth_labels = jets['truth_label'][:]
        signal_mask = truth_labels == 1
        background_mask = truth_labels == 0
        
        signal_count = np.sum(signal_mask)
        background_count = np.sum(background_mask)
        total_count = signal_count + background_count
        
        signal_indices = np.where(signal_mask)[0]
        background_indices = np.where(background_mask)[0]
        
        features = [f for f in jets.dtype.names 
                   if f not in features_to_exclude 
                   and f not in [energy_field, x_position_field, y_position_field]]
        
        print(f"features: {features}")
        X = np.zeros((total_count, len(features) + 1, 3))
        
        X[:signal_count, 0, 0] = jets[energy_field][:][signal_indices]
        X[:signal_count, 0, 1] = jets[x_position_field][:][signal_indices]
        X[:signal_count, 0, 2] = jets[y_position_field][:][signal_indices]
        
        X[signal_count:, 0, 0] = jets[energy_field][:][background_indices]
        X[signal_count:, 0, 1] = jets[x_position_field][:][background_indices]
        X[signal_count:, 0, 2] = jets[y_position_field][:][background_indices]
        
        # Fill in the remaining features (if needed)
        for i, feat in enumerate(features, start=1):
            X[:signal_count, i, 0] = jets[feat][:][signal_indices]
            X[signal_count:, i, 0] = jets[feat][:][background_indices]
        
        # Create target labels
        Y = np.zeros(total_count)
        Y[:signal_count] = 1.0
        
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

    X_train, Y_train, _ = load_cells(train_path)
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