# svj_pfn.py
# svj_antelope.py
# plot_helper.py

import tensorflow as tf
import numpy as np
from tensorflow.keras import layers
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from joblib import dump, load
import json
import argparse
import os
from model_svj import *

import sys
sys.path.insert(1, '/data/users/gpm2117/calo_sim/calo-ml/analysis/dnn-ssv/')

import utils

# Example usage
num_elements = 200
element_size = 4
phi_dim = 16
nepochs= 100
batchsize_pfn=500

model_name = 'pfn_tf_v6'
arch_dir = "./saved_models/"

def process_data(signal_path, background_path):
    """
    X, Y, _ = utils.load_shower_shapes(
        signal_path, 
        background_path, 
        exclude_columns=["particle_e", "daughter_dR", "particle_mass"]
    )
    """

    X, Y, _ = utils.load_cells(
        signal_path, 
        background_path, 
    )

    X_train, Y_train, _, _, X_val, Y_val = utils.train_test_val_split(X, Y)

    # Perform scaling for the two separate position channels
    X_train[:, :, 0], scaler_e = utils.apply_scaling(X_train[:, :, 0], do_fit=True)
    X_train[:, :, 1], scaler_x = utils.apply_scaling(X_train[:, :, 1], scaler=MinMaxScaler(feature_range=(-1,1)), do_fit=True)
    X_train[:, :, 2], scaler_y = utils.apply_scaling(X_train[:, :, 2], scaler=MinMaxScaler(feature_range=(-1,1)), do_fit=True)

    X_val[:, :, 0], _ = utils.apply_scaling(X_val[:, :, 0], scaler=scaler_e, do_fit=False)
    X_val[:, :, 1], _ = utils.apply_scaling(X_val[:, :, 1], scaler=scaler_x, do_fit=False)
    X_val[:, :, 2], _ = utils.apply_scaling(X_val[:, :, 2], scaler=scaler_y, do_fit=False)

    return X_train, Y_train, X_val, Y_val, scaler_e, scaler_x, scaler_y

def train_pfn(X_train, Y_train, X_val, Y_val):
    # Load the model
    pfn, graph_orig = get_full_PFN([num_elements, element_size], phi_dim)

    Y_train = tf.keras.utils.to_categorical(Y_train, num_classes=2)
    Y_val = tf.keras.utils.to_categorical(Y_val, num_classes=2)

    # Train
    h = pfn.fit(X_train, Y_train,
        epochs=nepochs,
        batch_size=batchsize_pfn,
        validation_data=(X_val, Y_val),
        verbose=1)

    # Save the model
    pfn.get_layer('graph').save_weights(arch_dir+model_name+'_graph_weights.h5')
    pfn.get_layer('classifier').save_weights(arch_dir+model_name+'_classifier_weights.h5')
    pfn.get_layer('graph').save(arch_dir+model_name+'_graph_arch')
    pfn.get_layer('classifier').save(arch_dir+model_name+'_classifier_arch')
    with open(arch_dir+model_name+'_history.json', 'w') as f:
        json.dump(h.history, f)
    print("Saved model")

def main():
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--signal", type=str, help="Input signal SSV file in (file_path):(ttree_name) format.")
    parser.add_argument("-b", "--background", type=str, help="Input background SSV file in (file_path):(ttree_name) format.")
    #parser.add_argument("-m", "--model_name", type=str, default="dnn", help="Name of model to save training.")
    #parser.add_argument("-a", "--arch_dir", type=str, default="./", help="Directory to save output.")
 
    options = parser.parse_args()

    signal_path = options.signal
    background_path = options.background
    #model_name = options.model_name
    #arch_dir = options.arch_dir

    X_train, Y_train, X_val, Y_val, scaler_e, scaler_x, scaler_y = process_data(signal_path, background_path) 
    train_pfn(X_train, Y_train, X_val, Y_val)

    if not os.path.exists(arch_dir):
        os.makedirs(arch_dir)

    utils.save_scaler(scaler_e, arch_dir, model_name + "_e")
    utils.save_scaler(scaler_x, arch_dir, model_name + "_x")
    utils.save_scaler(scaler_y, arch_dir, model_name + "_y")
    #utils.save_model(trained_model, arch_dir, model_name)
    #utils.save_training_results(*results, arch_dir, model_name)

if __name__ == "__main__":
    main()
