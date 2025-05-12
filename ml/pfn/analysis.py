import os 
import argparse
import tensorflow as tf
import glob
import numpy as np
import pandas as pd
import itertools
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
    pattern = r"(REPROCESSED|PROCESSED)?_?depth(\d+)_width(\d+)_epochs(\d+)_lr([\d\.]+)_bs(\d+)_RLRpat(\d+)_ESpat(\d+)_RLRfact([\d\.]+)"
    match = re.search(pattern, s)
    
    if match:
        return {
            "flag": match.group(1) if match.group(1) else "UNKNOWN",  # Defaults to "UNKNOWN" if flag is missing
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

def process_data(signal_path, background_path):
    """Wrapper for utils.process_data to keep code clean."""
    return utils.process_data(signal_path, background_path)

def load_training_history(model_path):
    """Loads loss, accuracy, val_loss, and val_accuracy from the model's training history JSON."""
    
    history_path = f"saved_models/{model_path}/train_history.json"
    
    if not os.path.exists(history_path):
        print(f"Warning: {history_path} not found. Skipping history data.")
        return None  # Handle missing training history gracefully
    
    with open(history_path, "r") as f:
        history = json.load(f)
    
    return history  # Dictionary containing 'loss', 'val_loss', 'accuracy', 'val_accuracy'

def append_predictions_to_hdf(model_path, samples, h5_path="predictions.h5"):
    """Compute and append model predictions, AUC, and training history to HDF5."""

    model = tf.keras.models.load_model(f"saved_models/{model_path}")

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

    with pd.HDFStore(h5_path, mode="a", complevel=5, complib="blosc") as store:
        for ds in ["train", "val", "test"]:
            row = {
                "flag": hps.get("flag"),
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

            # Create metadata DataFrame
            df_meta = pd.DataFrame([row])

            # Append metadata to HDF5
            store.append("predictions_metadata", df_meta, format="table", append=True, data_columns=["flag", "depth", "width", "epochs", "lr", "bs", "datatype"])

            # Store training history as separate datasets
            if ds in ["train", "val"] and history:
                for metric in ["loss", "accuracy", "val_loss", "val_accuracy"]:
                    if metric in history:
                        dataset_name = f"{model_path}/{ds}/{metric}"
                        store.put(dataset_name, pd.DataFrame({metric: history[metric]}), format="table", append=False)

            # Store predictions & ground truths
            store.put(f"{model_path}/{ds}/Y_pred", pd.DataFrame({"Y_pred": preds[f"Y_pred_{ds}"]}), format="table", append=False)
            store.put(f"{model_path}/{ds}/Y_true", pd.DataFrame({"Y_true": truths[f"Y_true_{ds}"]}), format="table", append=False)

    print(f"Model {model_path} predictions, AUC, training history, and dataset saved to {h5_path}")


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
        if "REPROCESSED" in model_path or "reprocessed" in model_path:
            samples = datasets["REPROCESSED"]
        elif "PROCESSED" in model_path or "processed" in model_path:
            samples = datasets["PROCESSED"]
        else:
            print(f"Invalid model path: {model_path}")
            continue

        # Compute predictions, AUC, and save to HDF5 incrementally
        append_predictions_to_hdf(model_path, samples, h5_path)

    print("\nAll models processed and saved to HDF5.")

def overlay_roc_curves(h5_path, filters="", dataset="val"):
    """
    Plots ROC curves for multiple models stored in an HDF5 file, filtered by given conditions.

    Args:
        h5_path (str): Path to the HDF5 file storing predictions and true labels.
        filters (str): Query string to filter the metadata DataFrame (e.g., "epochs==3 & width==64").
        dataset (str): Dataset to use for ROC curve ('train', 'val', or 'test').

    Returns:
        None (displays the plot)
    """

    try:
        # Load metadata
        with pd.HDFStore(h5_path, "r") as store:
            metadata_df = store.get("predictions_metadata")

        # Apply filtering if provided
        if filters:
            metadata_df = metadata_df.query(filters)

        if metadata_df.empty:
            print("No matching models found for the given filters.")
            return

    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"Error: {e}")
        return

    plt.figure(figsize=(8, 6))

    i=0
    with pd.HDFStore(h5_path, "r") as store:
        for _, row in metadata_df.iterrows():
            i+=1
            if i%3==0:
                # Construct model path
                model_path = f"REPROCESSED_depth{row['depth']}_width{row['width']}_epochs{row['epochs']}_lr{row['lr']}_bs{row['bs']}_RLRpat{row['RLRpat']}_ESpat{row['ESpat']}_RLRfact{row['RLRfact']}"

                try:
                    # Load predictions and ground truth
                    print(model_path)
                    Y_pred = store.get(f"/{model_path}/{dataset}/Y_pred").values.flatten()
                    Y_true = store.get(f"/{model_path}/{dataset}/Y_true").values.flatten()

                    # Compute ROC curve
                    fpr, tpr, _ = roc_curve(Y_true, Y_pred)
                    roc_auc = auc(fpr, tpr)

                    # Generate label with model details
                    label = f"depth={row['depth']}, width={row['width']}, lr={row['lr']}, AUC={roc_auc:.3f}"

                    # Plot ROC curve
                    plt.plot(fpr, tpr, label=label)

                except KeyError:
                    print(f"Skipping {model_path}: No {dataset} predictions available.")
                    continue

    # Plot random classifier line
    plt.plot([0, 1], [0, 1], "k--", label="Random (AUC=0.5)")

    # Customize plot
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves ({dataset} set)")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig("roc_curve.png")

def overlay_training_curves(h5_path, filters="", metric="loss"):
    """
    Plots training and validation curves (loss or accuracy) for multiple models stored in an HDF5 file.

    Args:
        h5_path (str): Path to the HDF5 file storing training metrics.
        filters (str): Query string to filter the metadata DataFrame (e.g., "epochs==3 & width==64").
        metric (str): Metric to plot ("loss" or "accuracy").

    Returns:
        None (displays the plot)
    """

    # Ensure the metric is valid
    valid_metrics = ["loss", "accuracy"]
    if metric not in valid_metrics:
        raise ValueError(f"Invalid metric '{metric}'. Choose from {valid_metrics}.")

    try:
        # Load metadata and filter for models
        with pd.HDFStore(h5_path, "r") as store:
            metadata_df = store.get("predictions_metadata")

        # Apply filtering if provided
        if filters:
            metadata_df = metadata_df.query(filters)

        if metadata_df.empty:
            print("No matching models found for the given filters.")
            return

    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"Error: {e}")
        return

    # Generate distinct colors for each model
    colors = itertools.cycle(["blue", "red", "green", "orange", "purple", "brown", "pink", "gray", "olive", "cyan"])

    plt.figure(figsize=(8, 6))

    i=0
    with pd.HDFStore(h5_path, "r") as store:
        for _, row in metadata_df.iterrows():
            i+=1
            if i%3==0:
                # Construct model path
                model_path = f"REPROCESSED_depth{row['depth']}_width{row['width']}_epochs{row['epochs']}_lr{row['lr']}_bs{row['bs']}_RLRpat{row['RLRpat']}_ESpat{row['ESpat']}_RLRfact{row['RLRfact']}"
                
                # Assign a unique color to this model
                color = next(colors)

                try:
                    # Load training and validation metrics
                    train_metric_df = store.get(f"/{model_path}/train/{metric}")
                    val_metric_df = store.get(f"/{model_path}/val/val_{metric}")  # Validation metric keys use "val_loss" or "val_accuracy"

                    # Ensure valid data
                    if train_metric_df.empty or metric not in train_metric_df.columns:
                        print(f"Skipping {model_path}: No train {metric} data found.")
                        continue
                    if val_metric_df.empty or f"val_{metric}" not in val_metric_df.columns:
                        print(f"Skipping {model_path}: No val {metric} data found.")
                        continue

                    # Extract metric values
                    train_values = train_metric_df[metric].values
                    val_values = val_metric_df[f"val_{metric}"].values

                    # Generate label with model details
                    label = f"depth={row['depth']}, width={row['width']}, lr={row['lr']}, bs={row['bs']}"

                    # Plot train and validation curves using the same color
                    plt.plot(range(len(train_values)), train_values, label=f"{label} (train)", color=color)
                    plt.plot(range(len(val_values)), val_values, linestyle="dashed", label=f"{label} (val)", color=color)

                except KeyError:
                    print(f"Skipping {model_path}: No {metric} data available.")
                    continue

    # Customize plot
    plt.xlabel("Epochs")
    plt.ylabel(metric.capitalize())
    plt.title(f"Training & Validation Curve ({metric})")
    plt.legend(loc="best")
    plt.grid(True)
    plt.savefig(f"{metric}.png")

models = glob.glob(f"{MODEL_DIR}/*")
for i, model in enumerate(models):
    models[i] = model[13:]

#process_models(models, "df.h5")

overlay_roc_curves("test1.h5","epochs==75", "train")
overlay_training_curves("test1.h5","epochs==75")

