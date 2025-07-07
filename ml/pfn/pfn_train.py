import argparse
import os
import json
import tensorflow as tf
import datetime as dt
from sklearn.preprocessing import MinMaxScaler
from model import PFN
import utils

print("start of pfn_train.py")

MODEL_DIR = "saved_models"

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
    parser.add_argument("--train", type=str, help="Path to input train h5")
    parser.add_argument("--val", type=str, help="Path to input val h5")
    parser.add_argument("-depth", "--depth", type=int, help="PFN Depth (default 4)", default=6)
    parser.add_argument("-width", "--width", type=int, help="PFN widths for Phi and F (default 128)", default=256)
    parser.add_argument("-epochs", "--epochs", type=int, help="Number of epochs (default 75)", default=100)
    parser.add_argument("-lr", "--learning_rate", type=float, help="Initial learning rate for PFN (default 2e-4)", default=2e-4)
    parser.add_argument("-bs", "--batch_size", type=int, help="Batch Size (default 512)", default=256)
    parser.add_argument("-RLRpat", "--RLR_patience", type=int, help="Patience parameter for ReduceLROnPlateau callback (default 5)", default=3)
    parser.add_argument("-ESpat", "--ES_patience", type=int, help="Patience parameter for EarlyStopping callback (default 10)", default=5)
    parser.add_argument("-RLRfact", "--RLR_factor", type=float, help="Factor to reduce lr for ReduceLROnPlateau (default 0.5)", default=0.5)
    parser.add_argument("-flag", "--flag", type=str, help="Flag for savefile name", default="")
 
    options = parser.parse_args()

    train_path = options.train
    val_path = options.val
    depth = options.depth
    width = options.width
    epochs = options.epochs
    lr = options.learning_rate
    batch_size = options.batch_size
    RLR_patience = options.RLR_patience
    ES_patience = options.ES_patience
    RLR_factor = options.RLR_factor
    flag = options.flag
    
    X_train, Y_train, X_val, Y_val, _, _, scaler_e, scaler_x, scaler_y = utils.process_data(train_path, val_path, val_path) 

    print("Finished loading data:")
    print(f"X_train shape: {X_train.shape}")
    print(f"Y_train shape: {Y_train.shape}")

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

    model_save_path = f"{MODEL_DIR}/{MODEL_NAME}/model.keras"
    print(f"Saving model to {model_save_path}...")
    model.save(model_save_path)


if __name__ == "__main__":
    main()
