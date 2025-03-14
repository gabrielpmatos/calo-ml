from matplotlib import pyplot as plt

from sklearn.metrics import roc_curve, auc


def plot_training_curves(history, save_path="output/training_curves.png"):
    """
    Plot and save training curves
    """
    plt.figure(figsize=(15, 5))

    # Loss subplot
    plt.subplot(1, 3, 1)
    plt.plot(history["train_loss"], label="Training Loss")
    plt.plot(history["val_loss"], label="Validation Loss")
    plt.title("Loss Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    # Accuracy subplot
    plt.subplot(1, 3, 2)
    plt.plot(history["train_acc"], label="Training Accuracy")
    plt.plot(history["val_acc"], label="Validation Accuracy")
    plt.title("Accuracy Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)

    # Learning rate subplot
    plt.subplot(1, 3, 3)
    plt.plot(history["lr"])
    plt.title("Learning Rate")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.yscale("log")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_roc_curve(all_preds, all_labels, save_path="output/roc_curve.png"):
    """
    Generate and plot ROC curve
    """
    # Flatten arrays
    all_preds = all_preds.flatten()
    all_labels = all_labels.flatten()

    # Calculate ROC curve and ROC area
    fpr, tpr, _ = roc_curve(all_labels, all_preds)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

    return roc_auc
