import argparse
import os
import json
import tensorflow as tf
import datetime as dt
from sklearn.preprocessing import MinMaxScaler
from model_tf import PFN

import sys
sys.path.insert(1, '/data/users/gpm2117/calo_sim/calo-ml/analysis/dnn-ssv/')

import utils

MODEL_DIR = "saved_models"
MODEL_NAME = "pfn_pj_rereprocessed"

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

    # Perform scaling for the energy and two separate position channels
    X_train[:, :, 0], scaler_e = utils.apply_scaling(X_train[:, :, 0], do_fit=True)
    X_train[:, :, 1], scaler_x = utils.apply_scaling(X_train[:, :, 1], scaler=MinMaxScaler(feature_range=(-1,1)), do_fit=True)
    X_train[:, :, 2], scaler_y = utils.apply_scaling(X_train[:, :, 2], scaler=MinMaxScaler(feature_range=(-1,1)), do_fit=True)

    X_val[:, :, 0], _ = utils.apply_scaling(X_val[:, :, 0], scaler=scaler_e, do_fit=False)
    X_val[:, :, 1], _ = utils.apply_scaling(X_val[:, :, 1], scaler=scaler_x, do_fit=False)
    X_val[:, :, 2], _ = utils.apply_scaling(X_val[:, :, 2], scaler=scaler_y, do_fit=False)

    Y_train = tf.keras.utils.to_categorical(Y_train, num_classes=2)
    Y_val = tf.keras.utils.to_categorical(Y_val, num_classes=2)

    return X_train[:, :, :], Y_train, X_val[:, :, :], Y_val, scaler_e, scaler_x, scaler_y

def train_iteration(model, X_train, Y_train,
                    X_val, Y_val,
                    lr, epochs,
                    verbose=True):
    """
    model  - the tensorflow model to train
    data   - tuple of (X_train, X_val, Y_train, Y_val)
    lr     - learning rate (float)
    epochs - number of epochs to train (int)
    
    Returns tf.keras.callbacks.History object
    """    
    print(f"\n=== Training with lr={lr} for {epochs} epochs [{dt.datetime.now()}] ===")
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"]
    )
    fit_history = model.fit(x=X_train,
                            y=Y_train,
                            epochs=epochs,
                            batch_size=512,
                            validation_data=(X_val, Y_val),
                            verbose=verbose)
    
    return fit_history.history

def train_pfn(X_train, Y_train, X_val, Y_val):
    Phi_sizes = (128,) * 4
    F_sizes = (128,) * 4

    _, n_cells, n_features = X_train.shape
    n_outputs = Y_train.shape[1]

    model = PFN(
        n_features=n_features,
        n_particles=n_cells,
        n_outputs=n_outputs,
        Phi_sizes=Phi_sizes,
        F_sizes=F_sizes
    )

    model.summary()

    print("Training model...")
    hist = [
        train_iteration(model, X_train, Y_train, X_val, Y_val, lr=2e-4, epochs=15),
        train_iteration(model, X_train, Y_train, X_val, Y_val, lr=1e-4, epochs=15),
        train_iteration(model, X_train, Y_train, X_val, Y_val, lr=2e-5, epochs=15),
        train_iteration(model, X_train, Y_train, X_val, Y_val, lr=5e-6, epochs=10),
        train_iteration(model, X_train, Y_train, X_val, Y_val, lr=2e-6, epochs=10)
    ]

    return model, hist

def main():

    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--signal", type=str, help="Input signal SSV file in (file_path):(ttree_name) format.")
    parser.add_argument("-b", "--background", type=str, help="Input background SSV file in (file_path):(ttree_name) format.")
 
    options = parser.parse_args()

    signal_path = options.signal
    background_path = options.background

    X_train, Y_train, X_val, Y_val, scaler_e, scaler_x, scaler_y = process_data(signal_path, background_path) 
    model, hist = train_pfn(X_train, Y_train, X_val, Y_val)

    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    utils.save_scaler(scaler_e, MODEL_DIR, MODEL_NAME + "_e")
    utils.save_scaler(scaler_x, MODEL_DIR, MODEL_NAME + "_x")
    utils.save_scaler(scaler_y, MODEL_DIR, MODEL_NAME + "_y")

    full_hist = {}
    for key in ["loss", "val_loss", "accuracy", "val_accuracy"]:
        full_hist[key] = []
        for hist_part in hist:
            full_hist[key].extend(hist_part[key])
    with open(f"{MODEL_DIR}/{MODEL_NAME}_train_history.json", "w") as fout:
        json.dump(full_hist, fout)

    model_save_path = f"{MODEL_DIR}/{MODEL_NAME}"
    print(f"Saving model to {model_save_path}...")
    model.save(model_save_path)


if __name__ == "__main__":
    main()
