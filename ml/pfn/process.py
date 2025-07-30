import os 
import tensorflow as tf
import glob
import numpy as np
import keras
import pandas as pd
import itertools
import json
import matplotlib.pyplot as plt
import re
import h5py
from sklearn.metrics import roc_curve, auc, roc_auc_score
import utils

colors = ["blue", "red", "green", "orange", "purple", "brown", "pink", "gray", "olive", "cyan"]
MODEL_DIR = "saved_models"

### Configure GPUs FIRST - before any other TF operations ###
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

# More comprehensive GPU setup
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Restrict TensorFlow to only use the first GPU
        tf.config.set_visible_devices(gpus[0], 'GPU')
        
        # Enable memory growth for all GPUs
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
            
        # Optional: Set memory limit (uncomment if needed)
        # tf.config.experimental.set_memory_limit(gpus[0], 1024 * 6)  # 6GB limit
        
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(f"Physical GPUs: {len(gpus)}, Logical GPUs: {len(logical_gpus)}")
    except RuntimeError as e:
        print(f"GPU setup error: {e}")
else:
    print("No GPUs found, using CPU")

def parse_hyperparameters(s):
    pattern = r"(REPROCESSED|PROCESSED|LATEST)?_?depth(\d+)_width(\d+)_epochs(\d+)_lr([\d\.]+)_bs(\d+)_RLRpat(\d+)_ESpat(\d+)_RLRfact([\d\.]+)"
    match = re.search(pattern, s)
    
    if match:
        return {
            "flag": match.group(1) if match.group(1) else "UNKNOWN",
            "depth": int(match.group(2)),
            "width": int(match.group(3)),
            "epochs": int(match.group(4)),
            "lr": float(match.group(5)),
            "bs": int(match.group(6)),
            "RLRpat": int(match.group(7)),
            "ESpat": int(match.group(8)),
            "RLRfact": float(match.group(9)),
        }
    else:
        return None

def load_training_history(model_path):
    """Loads loss, accuracy, val_loss, and val_accuracy from the model's training history JSON."""
    
    history_path = f"saved_models/{model_path}/train_history.json"
    
    if not os.path.exists(history_path):
        print(f"Warning: {history_path} not found. Skipping history data.")
        return None
    
    with open(history_path, "r") as f:
        history = json.load(f)
    
    return history

def save_to_hdf5(h5_path, group_path, data_dict):
    """Save data to HDF5 file using h5py directly"""
    with h5py.File(h5_path, 'a') as f:
        # Create group if it doesn't exist
        if group_path not in f:
            group = f.create_group(group_path)
        else:
            group = f[group_path]
        
        # Save each key-value pair
        for key, value in data_dict.items():
            if key in group:
                del group[key]  # Delete existing dataset
            
            if isinstance(value, (list, np.ndarray)):
                group.create_dataset(key, data=np.array(value))
            elif isinstance(value, str):
                # Handle string data
                group.create_dataset(key, data=value.encode('utf-8'))
            else:
                group.create_dataset(key, data=value)

def load_from_hdf5(h5_path, dataset_path):
    """Load data from HDF5 file using h5py directly"""
    with h5py.File(h5_path, 'r') as f:
        if dataset_path in f:
            data = f[dataset_path][:]
            # Decode strings if necessary
            if data.dtype.kind in ['S', 'U']:
                return data.astype(str)
            return data
        else:
            raise KeyError(f"Dataset {dataset_path} not found in {h5_path}")

def append_metadata_to_hdf5(h5_path, metadata_row):
    """Append metadata to the metadata table in HDF5"""
    with h5py.File(h5_path, 'a') as f:
        metadata_group = 'metadata'
        
        if metadata_group not in f:
            # Create metadata group for the first time
            group = f.create_group(metadata_group)
            # Create datasets for each column
            for key, value in metadata_row.items():
                if isinstance(value, str):
                    group.create_dataset(key, data=[value.encode('utf-8')], maxshape=(None,), dtype=h5py.string_dtype())
                else:
                    group.create_dataset(key, data=[value], maxshape=(None,))
        else:
            # Append to existing datasets
            group = f[metadata_group]
            for key, value in metadata_row.items():
                if key in group:
                    dataset = group[key]
                    # Resize and append
                    current_size = dataset.shape[0]
                    dataset.resize((current_size + 1,))
                    if isinstance(value, str):
                        dataset[current_size] = value.encode('utf-8')
                    else:
                        dataset[current_size] = value
                else:
                    # Create new dataset if key doesn't exist
                    if isinstance(value, str):
                        group.create_dataset(key, data=[value.encode('utf-8')], maxshape=(None,), dtype=h5py.string_dtype())
                    else:
                        group.create_dataset(key, data=[value], maxshape=(None,))

def load_metadata_from_hdf5(h5_path):
    """Load metadata as a pandas DataFrame"""
    metadata_dict = {}
    
    with h5py.File(h5_path, 'r') as f:
        if 'metadata' not in f:
            return pd.DataFrame()
        
        metadata_group = f['metadata']
        for key in metadata_group.keys():
            data = metadata_group[key][:]
            if data.dtype.kind in ['S', 'U']:
                data = data.astype(str)
            metadata_dict[key] = data
    
    return pd.DataFrame(metadata_dict)

def append_predictions_to_hdf(model_path, samples, h5_path="predictions.h5"):
    """Compute and append model predictions, AUC, and training history to HDF5."""

    print(f"Loading model: {model_path}")
    model = keras.saving.load_model(f"saved_models/{model_path}/model.keras")

    print("Computing predictions...")
    
    # Process predictions in smaller batches to avoid GPU memory issues
    batch_size = 1000  # Adjust based on your GPU memory
    
    def predict_in_batches(X_data, batch_size=batch_size):
        """Predict in batches to manage GPU memory"""
        predictions = []
        n_samples = len(X_data)
        
        for i in range(0, n_samples, batch_size):
            batch_end = min(i + batch_size, n_samples)
            batch_data = X_data[i:batch_end]
            
            # Force GPU memory cleanup
            if i > 0:
                tf.keras.backend.clear_session()
                
            batch_pred = model.predict(batch_data, verbose=0)
            batch_pred = tf.nn.softmax(batch_pred).numpy()[:, 1]
            predictions.extend(batch_pred)
            
            print(f"  Processed {batch_end}/{n_samples} samples")
        
        return np.array(predictions)

    # Compute predictions with memory management
    try:
        preds = {
            "Y_pred_test": predict_in_batches(samples["X_test"]),
            "Y_pred_val": predict_in_batches(samples["X_val"]),
            "Y_pred_train": predict_in_batches(samples["X_train"]),
        }
    except Exception as e:
        print(f"Error during prediction: {e}")
        # Fallback: try with CPU
        print("Attempting CPU fallback...")
        with tf.device('/CPU:0'):
            preds = {
                "Y_pred_test": tf.nn.softmax(model.predict(samples["X_test"])).numpy()[:, 1],
                "Y_pred_val": tf.nn.softmax(model.predict(samples["X_val"])).numpy()[:, 1],
                "Y_pred_train": tf.nn.softmax(model.predict(samples["X_train"])).numpy()[:, 1],
            }

    truths = {
        "Y_true_test": samples["Y_test"][:, 1],
        "Y_true_val": samples["Y_val"][:, 1],
        "Y_true_train": samples["Y_train"][:, 1],
    }

    aucs = {ds: roc_auc_score(truths[f"Y_true_{ds}"], preds[f"Y_pred_{ds}"]) for ds in ["train", "val", "test"]}
    hps = parse_hyperparameters(model_path)
    history = load_training_history(model_path)

    print(f"Saving results to {h5_path}")
    
    for ds in ["train", "val", "test"]:
        # Save metadata
        metadata_row = {
            "model_path": model_path,
            "flag": hps.get("flag", "UNKNOWN"),
            "depth": hps.get("depth"),
            "width": hps.get("width"),
            "epochs": hps.get("epochs"),
            "lr": hps.get("lr"),
            "bs": hps.get("bs"),
            "RLRpat": hps.get("RLRpat"),
            "ESpat": hps.get("ESpat"),
            "RLRfact": float(hps.get("RLRfact", np.nan)),
            "datatype": ds,
            "auc": float(aucs[ds]),
        }
        append_metadata_to_hdf5(h5_path, metadata_row)

        # Save predictions and ground truth
        model_group = f"models/{model_path}/{ds}"
        pred_data = {
            "Y_pred": preds[f"Y_pred_{ds}"],
            "Y_true": truths[f"Y_true_{ds}"]
        }
        save_to_hdf5(h5_path, model_group, pred_data)
        
        # Save training history if available
        if ds in ["train", "val"] and history:
            history_group = f"models/{model_path}/history"
            history_data = {}
            for metric in ["loss", "accuracy", "val_loss", "val_accuracy"]:
                if metric in history:
                    history_data[metric] = history[metric]
            
            if history_data:
                save_to_hdf5(h5_path, history_group, history_data)

    print(f"Model {model_path} predictions, AUC, training history, and dataset saved to {h5_path}")
    
    # Clean up GPU memory
    tf.keras.backend.clear_session()

def process_models(models, train_path, val_path, test_path, h5_path="predictions.h5"):
    print("Loading and processing data...")
    samples = dict(zip(
            ["X_train", "Y_train", "X_test", "Y_test", "X_val", "Y_val", "scaler_e", "scaler_x", "scaler_y"],
            utils.process_data(train_path, val_path, test_path)
        ))

    for model_path in models:
        try:
            append_predictions_to_hdf(model_path, samples, h5_path)
        except Exception as e:
            print(f"Error processing model {model_path}: {e}")
            continue

    print("\nAll models processed and saved to HDF5.")

# Main execution
if __name__ == "__main__":
    train_path = "/nevis/katya01/data/users/mbressan/calo-ml/samples/hdf5/calo_ml_LATEST_TRAIN.h5"
    val_path = "/nevis/katya01/data/users/mbressan/calo-ml/samples/hdf5/calo_ml_LATEST_VAL.h5"
    test_path = "/nevis/katya01/data/users/mbressan/calo-ml/samples/hdf5/calo_ml_LATEST_TEST.h5"

    models = ["LATEST_depth6_width128_epochs100_lr0.0002_bs256_RLRpat3_ESpat5_RLRfact0.5"]

    process_models(models, train_path, val_path, test_path, "models.h5")