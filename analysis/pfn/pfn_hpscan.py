import argparse
import os
import json
import tensorflow as tf
import sys
import subprocess
import datetime as dt
from sklearn.preprocessing import MinMaxScaler
from model import PFN
import utils

print("start of pfn_hpscan.py")

MODEL_DIR = "hpscan_saved_models"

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
    parser.add_argument("-flag", "--flag", type=str, help="Flag for savefile name", default="")
 
    options = parser.parse_args()

    signal_path = options.signal
    background_path = options.background
    flag = options.flag
    
    depths = [3,6]
    widths = [64, 128, 256]
    epochss = [75]
    lrs = [2e-4, 1e-3, 2e-3]
    bss = [256, 512,1024]
    RLRpats = [3,5]
    ESpats = [5,10]
    RLRfacts = [0.1,0.5]

    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train, Y_train, X_test, Y_test, X_val, Y_val, scaler_e, scaler_x, scaler_y = utils.process_data(signal_path, background_path) 

    i=0

    for depth in depths:
        for width in widths:
            for epochs in epochss:
                for lr in lrs:
                    for batch_size in bss:
                        for RLR_patience in RLRpats:
                            for ES_patience in ESpats:
                                for RLR_factor in RLRfacts:
                                    
                                    i+=1

                                    MODEL_NAME = f"{flag}_depth{depth}_width{width}_epochs{epochs}_lr{lr}_bs{batch_size}_RLRpat{RLR_patience}_ESpat{ES_patience}_RLRfact{RLR_factor}"
                                    model_save_path = f"{MODEL_DIR}/{MODEL_NAME}"
                                    
                                    if os.path.exists(model_save_path):
                                        print(f"Skipping already trained model: {MODEL_NAME}")
                                        continue
                                    
                                    model, hist = train_pfn(X_train, Y_train, X_val, Y_val,
                                                            depth, width, epochs,
                                                            lr, batch_size, RLR_patience, ES_patience, RLR_factor)
                                    
                                    # Save scalers and model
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

                                    print(f"Saving model to {model_save_path}...")
                                    model.save(model_save_path)
                                    
                                    if i % 10 == 0:  # Exit after every 10 models
                                        print(f"Exiting with code 99 after training {i} models, triggering HTCondor file transfer.")
                                        sys.exit(99)

if __name__ == "__main__":
    main()
