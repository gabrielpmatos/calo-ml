import sys
import uproot
import torch
import numpy as np
import pandas as pd
from sklearn.utils import shuffle
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from joblib import dump, load
import awkward as ak
sys.path.insert( 1, '/calo-ml/analysis/')
import sys
import h5py


def np_to_torch(a: np.ndarray):
    """
    Convert numpy array to torch tensor
    """
    return torch.tensor(a.astype(np.float32))

def apply_scaling_jets(a: np.ndarray, scaler=MinMaxScaler(), do_fit=True):
    if do_fit: 
        scaler.fit(a)  

    a_scaled = scaler.transform(a)
    return a_scaled, scaler

def apply_scaling_cells(a: np.ndarray, scaler=MinMaxScaler(), do_fit=True):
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


def save_scaler(config, scaler, var):
    dump(scaler, f"{config['archive_dir']}/{config['model']['name']}_{var}_scaler.bin", compress=True)

def load_scaler(config, var):
    scaler = load(f"{config['archive_dir']}/{config['model']['name']}_{var}_scaler.bin")
    return scaler

def save_model(model, arch_dir, model_name):
    torch.save(model.state_dict(), f"{arch_dir}/{model_name}.pth")
  

def save_training_results(epoch, loss, loss_val, arch_dir, model_name):
    np.savez(
        f"{arch_dir}/{model_name}.npz",
        epoch=epoch,
        loss=loss,
        loss_val=loss_val
    )


def load_data_jets(config, data_split, scaler):

    '''
    Load jet data from the ROOT files
    If there are no jet variables in the config file, the function will return None for X
    '''

    jet_vars = config["data"]["variables"]["jets"]

    if data_split == "train":
        path = config["data"]["train_file"]
    elif data_split == "val":
        path = config["data"]["val_file"]
    elif data_split == "test":
        path = config["data"]["test_file"]

    file = h5py.File(path, 'r')
    jets_data = file["jets"]

    Y = np.array(jets_data[config["data"]["variables"]["label"]])
        
    if jet_vars is not None:
        X_list = []

        for var in jet_vars:
            X_list.append(np.array(jets_data[var]))

        X = np.stack(X_list, axis=-1)
        print(X.shape)
        print(Y.shape)

        if data_split == "train":
            X, scaler = apply_scaling_jets(X, scaler = scaler, do_fit=True)
            save_scaler(config, scaler, "jets")
        else:
            scaler = load_scaler(config, "jets")
            X, scaler = apply_scaling_jets(X, scaler = scaler, do_fit=False)    
        
        

        return X, Y, jet_vars, scaler
    
    else:
        return None, Y, None, scaler
    

def refine_consts(X, Y, config):

    '''
    Refine the cells data by sorting the cells by the cell energy
    and taking the first n_cells
    '''

    ind = np.argsort(X)
    X = X[ind]
    Y = Y[ind]

    X = X[:config["data"]["n_cells"]]
    Y = Y[:config["data"]["n_cells"]]

    return X, Y 

def sort_cells(X):
    '''
    sort the cell energies from highest to lowest energy
    '''
    
    X = np.sort(X, axis=1)[:, ::-1]
    return X


    
    
def load_data_cells(config, data_split, scaler):
    '''
    Load cell data from the ROOT files
    With exception for only jets data, the function will return None for X
    '''

    consts_vars = config["data"]["variables"]["consts"]

    if consts_vars == None:
        return None, None

    elif len(consts_vars)  > 1:
        sys.exit("Maximum of ONE consts variable in the config file")

    else:
        if data_split == "train":
            path = config["data"]["train_file"]
        elif data_split == "val":
            path = config["data"]["val_file"]
        elif data_split == "test":
            path = config["data"]["test_file"]

        file = h5py.File(path, 'r')
        consts_data = file["consts"]
        X = np.array(consts_data[consts_vars[0]])

        X = sort_cells(X)

        if data_split == "train":
            X, scaler = apply_scaling_cells(X, scaler = scaler, do_fit=True)
            save_scaler(config, scaler, "conts")
        else:
            scaler = load_scaler(config, "conts")
            X, scaler = apply_scaling_cells(X, scaler, do_fit=False)
        

        return X, consts_vars, scaler



def load_data(config, data_split, scaler = MinMaxScaler()):

    '''
    Load data from the ROOT files and apply scaling to the data
    Takes into account the combination of jets and cells data
    
    '''

    X_jets, Y, jet_vars, scaler = load_data_jets(config, data_split, scaler)

    X_cells = config["data"]["variables"]["consts"]

    if X_cells is None:
        print("X_cells is None")
        X = X_jets

    else:
        print("X_cells is NOT None")
        X_cells, consts_vars, scaler = load_data_cells(config, data_split, scaler)
        
        n_cells = config["data"]["n_cells"]
        X_cells = X_cells[:, :n_cells]

        #X_cells, Y = refine_consts(X_cells, Y_jets, config)

        if X_jets is None:
            print("X_jets is None")
            X = X_cells

        else:
            print("X_jets is NOT None")
            print("X_jets.shape: ", X_jets.shape)
            print("X_cells.shape: ", X_cells.shape)
            X = np.concatenate((X_jets, X_cells), axis=1)

    print("X: ", X.shape)
    print("Y: ", Y.shape)

    return X, Y, jet_vars, scaler


def inputs_to_dataloader(X, Y, batch_size):
    X, Y = np_to_torch(X), np_to_torch(Y)
    dataset = torch.utils.data.TensorDataset(X, Y)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    return dataloader

