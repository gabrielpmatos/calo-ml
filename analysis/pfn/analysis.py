import os 
os.environ["CUDA_VISIBLE_DEVICES"] = "-1" # Force CPU usage
import argparse
import tensorflow as tf
import glob
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
import re
from sklearn.metrics import roc_curve, auc, roc_auc_score
import utils

colors = ["blue", "red", "green", "orange", "purple", "brown", "pink", "gray", "olive", "cyan"]
MODEL_DIR = "saved_models"
signal_path_reprocessed = "/data/mbressan/lepton-jets/calo-ml/samples/cell-level/alp_e_60_GeV_REPROCESSED.root:cells"
background_path_reprocessed = "/data/mbressan/lepton-jets/calo-ml/samples/cell-level/gamma_e_60_GeV_REPROCESSED.root:cells"
signal_path_processed = "/data/mbressan/lepton-jets/calo-ml/samples/cell-level/alp_e_60_GeV_PROCESSED.root:cells"
background_path_processed = "/data/mbressan/lepton-jets/calo-ml/samples/cell-level/gamma_e_60_GeV_PROCESSED.root:cells"

def parse_hyperparameters(s):
    pattern = r"depth(\d+)_width(\d+)_epochs(\d+)_lr([\d\.]+)_bs(\d+)_RLRpat(\d+)_ESpat(\d+)_RLRfact([\d\.]+)"
    match = re.search(pattern, s)
    
    if match:
        return {
            "depth": int(match.group(1)),
            "width": int(match.group(2)),
            "epochs": int(match.group(3)),
            "lr": float(match.group(4)),
            "bs": int(match.group(5)),
            "RLRpat": int(match.group(6)),
            "ESpat": int(match.group(7)),
            "RLRfact": float(match.group(8)),
        }
    else:
        return None 

def process_data(signal_path, background_path):
    """Wrapper for utils.process_data to keep code clean."""
    return utils.process_data(signal_path, background_path)

def load_training_history(model_path):
    """Loads loss, accuracy, val_loss, and val_accuracy from the model's training history JSON."""
    
    history_path = f"{MODEL_DIR}/{model_path}/train_history.json"
    
    if not os.path.exists(history_path):
        print(f"Warning: {history_path} not found. Skipping history data.")
        return None  # Handle missing training history gracefully
    
    with open(history_path, "r") as f:
        history = json.load(f)
    
    return history  # Dictionary containing 'loss', 'val_loss', 'accuracy', 'val_accuracy'

def append_predictions_to_hdf(model_path, samples, h5_path="predictions.h5"):
    """Compute and append model predictions, AUC, and training history to HDF5."""

    # Load model
    model = tf.keras.models.load_model(f"saved_models/{model_path}")

    # Compute softmax predictions
    preds = {
        "Y_pred_test": tf.nn.softmax(model.predict(samples["X_test"])).numpy()[:, 1],
        "Y_pred_val": tf.nn.softmax(model.predict(samples["X_val"])).numpy()[:, 1],
        "Y_pred_train": tf.nn.softmax(model.predict(samples["X_train"])).numpy()[:, 1],
    }

    # Store true labels
    truths = {
        "Y_true_test": samples["Y_test"][:, 1],
        "Y_true_val": samples["Y_val"][:, 1],
        "Y_true_train": samples["Y_train"][:, 1],
    }

    # Compute AUC for each dataset
    aucs = {
        "auc_test": roc_auc_score(truths["Y_true_test"], preds["Y_pred_test"]),
        "auc_val": roc_auc_score(truths["Y_true_val"], preds["Y_pred_val"]),
        "auc_train": roc_auc_score(truths["Y_true_train"], preds["Y_pred_train"]),
    }

    # Parse hyperparameters
    hps = parse_hyperparameters(model_path)

    # Load training history
    history = load_training_history(model_path)
    
    # Extract loss and accuracy if history exists, otherwise set to None
    if history:
        loss_train, loss_val = history["loss"][-1], history["val_loss"][-1]
        acc_train, acc_val = history["accuracy"][-1], history["val_accuracy"][-1]
    else:
        loss_train, loss_val, acc_train, acc_val = None, None, None, None
        print(f"Warning: Training history not found for {model_path}. Skipping loss & accuracy.")

    # Save each dataset type separately
    for ds in ["train", "val", "test"]:
        row = hps.copy()
        row["datatype"] = ds
        row["Y_pred"] = preds[f"Y_pred_{ds}"]
        row["Y_true"] = truths[f"Y_true_{ds}"]
        row["auc"] = aucs[f"auc_{ds}"]
        
        # Add training history only once for 'train' dataset (to avoid duplication)
        if ds == "train":
            row["loss"] = loss_train
            row["accuracy"] = acc_train
        elif ds == "val":
            row["val_loss"] = loss_val
            row["val_accuracy"] = acc_val

        # Convert row to DataFrame and append to HDF5
        df = pd.DataFrame([row])
        df.to_hdf(h5_path, key="predictions", mode="a", format="table", append=True, data_columns=True)

    print(f"Model {model_path} predictions, AUC & training history saved to {h5_path}")

def process_models(models, h5_path="predictions.h5"):
    """Process models incrementally and save predictions, AUC, and training history to HDF5."""
    
    # Preload datasets only once
    datasets = {
        "REPROCESSED": dict(zip(
            ["X_train", "Y_train", "X_test", "Y_test", "X_val", "Y_val", "scaler_e", "scaler_x", "scaler_y"],
            utils.process_data(signal_path_reprocessed, background_path_reprocessed)
        )),
        "PROCESSED": dict(zip(
            ["X_train", "Y_train", "X_test", "Y_test", "X_val", "Y_val", "scaler_e", "scaler_x", "scaler_y"],
            utils.process_data(signal_path_processed, background_path_processed)
        ))
    }

    for model_path in models:
        # Determine dataset type
        if "REPROCESSED" in model_path:
            samples = datasets["REPROCESSED"]
        elif "PROCESSED" in model_path:
            samples = datasets["PROCESSED"]
        else:
            print(f"Invalid model path: {model_path}")
            continue

        # Compute predictions, AUC, and save to HDF5 incrementally
        append_predictions_to_hdf(model_path, samples, h5_path)

    print("\nAll models processed and saved to HDF5.")

def overlay_roc_curves(h5_path, filters, dataset="val"):
    """
    Plots ROC curves for multiple models stored in an HDF5 file, filtered by given conditions.

    Args:
        h5_path (str): Path to the HDF5 file storing predictions and true labels.
        filters (str): Query string to filter the DataFrame (e.g., "epochs==3 & width==64").
        dataset (str): Dataset to use for ROC curve ('train', 'val', or 'test').
    
    Returns:
        None (displays the plot)
    """

    # Load filtered data
    query_str = f"datatype == '{dataset}' & {filters}"
    df_filtered = pd.read_hdf(h5_path, key="predictions", where=query_str)

    if df_filtered.empty:
        print("No matching models found for the given filters.")
        return

    # Plot ROC curves for each matching model
    plt.figure(figsize=(8, 6))
    
    for index, row in df_filtered.iterrows():
        y_true = row["Y_true"]
        y_pred = row["Y_pred"]
        
        # Compute ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        roc_auc = auc(fpr, tpr)

        # Generate label with model details
        label = f"epochs={row['epochs']}, width={row['width']}, AUC={roc_auc:.3f}"

        # Plot ROC curve
        plt.plot(fpr, tpr, label=label)

    # Plot random classifier line
    plt.plot([0, 1], [0, 1], "k--", label="Random (AUC=0.5)")

    # Customize plot
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves ({dataset} set)")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()

def overlay_training_curves(h5_path, filters, metric="loss"):
    """
    Plots training curves (loss, val_loss, accuracy, val_accuracy) for multiple models stored in an HDF5 file.

    Args:
        h5_path (str): Path to the HDF5 file storing training metrics.
        filters (str): Query string to filter the DataFrame (e.g., "epochs==3 & width==64").
        metric (str): Metric to plot ("loss", "val_loss", "accuracy", "val_accuracy").
    
    Returns:
        None (displays the plot)
    """

    # Ensure the metric is valid
    valid_metrics = ["loss", "val_loss", "accuracy", "val_accuracy"]
    if metric not in valid_metrics:
        raise ValueError(f"Invalid metric '{metric}'. Choose from {valid_metrics}.")

    # Load filtered data
    df_filtered = pd.read_hdf(h5_path, key="predictions", where=f"datatype == 'train || datatype == 'val' & {filters}")

    if df_filtered.empty:
        print("No matching models found for the given filters.")
        return

    # Plot training curves for each matching model
    plt.figure(figsize=(8, 6))

    for index, row in df_filtered.iterrows():
        model_label = f"depth={row['depth']}, width={row['width']}, lr={row['lr']}, bs={row['bs']}, RLRpat={row['RLRpat']}, ESpat={row['ESpat']}, RLRfact={row['RLRfact']}"
    
        # Extract metric values
        if metric in row:
            plt.plot(range(len(row[metric])), row[metric], label=f"{model_label} ({metric})")

    # Customize plot
    plt.xlabel("Epochs")
    plt.ylabel(metric.capitalize())
    plt.title(f"Training Curve ({metric})")
    plt.legend(loc="best")
    plt.grid(True)
    plt.show()


#models = glob.glob(f"{MODEL_DIR}/*")
models = ["REPROCESSED_depth3_width64_epochs75_lr0.001_bs256_RLRpat3_ESpat5_RLRfact0.1","REPROCESSED_depth6_width64_epochs75_lr0.001_bs256_RLRpat3_ESpat5_RLRfact0.1"]

process_models(models, "predictions.h5")

#plot_roc_curve(model_dicts,["test","train"])
#df = make_scan_df(model_dicts)
