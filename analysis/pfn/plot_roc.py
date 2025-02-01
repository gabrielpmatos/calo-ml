import argparse
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import utils

def plot_roc_curve(Y_true, Y_pred_probs):
    """Plot ROC curve and compute AUC."""
    fpr, tpr, _ = roc_curve(Y_true, Y_pred_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, color="blue", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--")  # Random classifier line
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.show()

    print(f"AUC Score: {roc_auc:.4f}")

def get_auc(Y_true, Y_pred_probs):
    """Plot ROC curve and compute AUC."""
    fpr, tpr, _ = roc_curve(Y_true, Y_pred_probs)
    roc_auc = auc(fpr, tpr)

    return roc_auc


MODEL_DIR = "saved_models"

signal_path = "/data/mbressan/lepton-jets/calo-ml/samples/cell-level/alp_e_60_GeV_REPROCESSED.root:cells"
background_path = "/data/mbressan/lepton-jets/calo-ml/samples/cell-level/gamma_e_60_GeV_REPROCESSED.root:cells"

model_path = "saved_models/REPROCESSED_depth3_width64_epochs75_lr0.001_bs256_RLRpat3_ESpat5_RLRfact0.1"

X_train, Y_train, X_test, Y_test, X_val, Y_val, scaler_e, scaler_x, scaler_y = utils.process_data(signal_path, background_path)

model = tf.keras.models.load_model(model_path)
Y_pred_logits = model.predict(X_test)
Y_pred_probs = tf.nn.softmax(Y_pred_logits).numpy()[:, 1]
Y_true = Y_test[:,1]

# plot_roc_curve(Y_true, Y_pred_probs)
auc = get_auc(Y_true, Y_pred_probs)
print(auc)
