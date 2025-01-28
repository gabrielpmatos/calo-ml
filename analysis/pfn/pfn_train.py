import argparse
import os
import json
import tensorflow as tf
import datetime as dt
from sklearn.preprocessing import MinMaxScaler
from model import PFN

import sys
sys.path.insert(1, '../')

import utils

MODEL_DIR = "saved_models"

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

def train_iteration(model, X_train, Y_train, X_val, Y_val,
                    lr, batch_size, RLRpatience, ESpatience, RLRfactor, 
                    epochs=75, verbose=True):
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
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=RLRfactor, patience=RLRpatience, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=ESpatience, restore_best_weights=True, verbose=1)
    ]
    
    fit_history = model.fit(x=X_train,
                            y=Y_train,
                            epochs=epochs,
                            batch_size=batch_size,
                            validation_data=(X_val, Y_val),
                            callbacks=callbacks,
                            verbose=verbose)
    
    return fit_history.history

def train_pfn(X_train, Y_train, X_val, Y_val,
                depth, width, epochs,
                lr, batch_size, RLR_patience, ES_patience, RLR_factor, 
                verbose=True):
    """
    data             - tuple of (X_train, X_val, Y_train, Y_val)
    PFN arch         - defined by depth and width
    epochs           - number of epochs to train
    lr               - learning rate (float)
    batch_size       - batch size (int)
    RLR_patience     - patience parameter for ReduceLROnPlateau callback (int)
    ES_patience      - patience parameter for EarlyStopping callback (int)
    RLR_factor       - Factor to reduce lr for ReduceLROnPlateau (float)
    epochs           - number of epochs to train (int)

    Returns tf.keras.callbacks.History object
    """
    Phi_sizes = (width,) * depth
    F_sizes = (width,) * depth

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

    print(f"\n=== Training with lr={lr} for {epochs} epochs [{dt.datetime.now()}] ===")
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"]
    )
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=RLR_factor, patience=RLR_patience, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=ES_patience, restore_best_weights=True, verbose=1)
    ]
    
    fit_history = model.fit(x=X_train,
                            y=Y_train,
                            epochs=epochs,
                            batch_size=batch_size,
                            validation_data=(X_val, Y_val),
                            callbacks=callbacks,
                            verbose=verbose)
    
    return model, fit_history.history

def main():

    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--signal", type=str, help="Input signal SSV file in (file_path):(ttree_name) format.")
    parser.add_argument("-b", "--background", type=str, help="Input background SSV file in (file_path):(ttree_name) format.")
    parser.add_argument("-depth", "--depth", type=int, help="PFN Depth (default 4)", default=4)
    parser.add_argument("-width", "--width", type=int, help="PFN widths for Phi and F (default 128)", default=128)
    parser.add_argument("-epochs", "--epochs", type=int, help="Number of epochs (default 75)", default=75)
    parser.add_argument("-lr", "--learning_rate", type=float, help="Initial learning rate for PFN (default 2e-4)", default=2e-4)
    parser.add_argument("-bs", "--batch_size", type=int, help="Batch Size (default 512)", default=512)
    parser.add_argument("-RLRpat", "--RLR_patience", type=int, help="Patience parameter for ReduceLROnPlateau callback (default 5)", default=5)
    parser.add_argument("-ESpat", "--ES_patience", type=int, help="Patience parameter for EarlyStopping callback (default 10)", default=10)
    parser.add_argument("-RLRfact", "--RLR_factor", type=float, help="Factor to reduce lr for ReduceLROnPlateau (default 0.5)", default=0.5)
    parser.add_argument("-flag", "--flag", type=str, help="Flag for savefile name", default="")
 
    options = parser.parse_args()

    signal_path = options.signal
    background_path = options.background
    depth = options.depth
    width = options.width
    epochs = options.epochs
    lr = options.learning_rate
    batch_size = options.batch_size
    RLR_patience = options.RLR_patience
    ES_patience = options.ES_patience
    RLR_factor = options.RLR_factor
    flag = options.flag

    X_train, Y_train, X_val, Y_val, scaler_e, scaler_x, scaler_y = process_data(signal_path, background_path) 
    model, hist = train_pfn(X_train, Y_train, X_val, Y_val,
                             depth, width, epochs,
                             lr, batch_size, RLR_patience, ES_patience, RLR_factor)

    MODEL_NAME = f"{flag}_depth{depth}_width{width}_epochs{epochs}_lr{lr}_bs{batch_size}_RLRpat{RLR_patience}_ESpat{ES_patience}_RLRfact{RLR_factor}"
    
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
    if not os.path.exists(f"{MODEL_DIR}/{MODEL_NAME}"):
        os.makedirs(f"{MODEL_DIR}/{MODEL_NAME}")

    utils.save_scaler(scaler_x, f"{MODEL_DIR}/{MODEL_NAME}", "x")
    utils.save_scaler(scaler_e, f"{MODEL_DIR}/{MODEL_NAME}", "e")
    utils.save_scaler(scaler_y, f"{MODEL_DIR}/{MODEL_NAME}", "y")

    full_hist = {}
    for key in ["loss", "val_loss", "accuracy", "val_accuracy"]:
        full_hist[key] = []
        full_hist[key].extend(hist[key])
    with open(f"{MODEL_DIR}/{MODEL_NAME}/train_history.json", "w") as fout:
        json.dump(full_hist, fout)

    model_save_path = f"{MODEL_DIR}/{MODEL_NAME}"
    print(f"Saving model to {model_save_path}...")
    model.save(model_save_path)


if __name__ == "__main__":
    main()
