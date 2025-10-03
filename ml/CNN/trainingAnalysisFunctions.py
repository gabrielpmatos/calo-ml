from matplotlib import pyplot as plt
from sklearn.metrics import roc_curve, auc
import torch
import numpy as np
from torch import nn
import seaborn as sns
from sklearn.metrics import confusion_matrix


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
    if isinstance(all_preds, tuple):
        all_preds = all_preds[0]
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


def evaluate_model(model, test_loader, device="cuda"):
    """
    Evaluate model on test set and generate performance metrics
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model.eval()

    test_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    criterion = nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for batch_data in test_loader:
            # Handle different batch formats (with/without masses)
            if len(batch_data) == 3:  # SpConv with masses: (data, targets, masses)
                data, targets, masses = batch_data
                targets = targets.float().view(-1, 1)
                # SpConv tensors already on device from collate function
            elif len(batch_data) == 2:  # Regular format: (data, targets)
                data, targets = batch_data
                if hasattr(data, 'features'):
                    # SpConv tensor without masses
                    targets = targets.float().view(-1, 1)
                else:
                    # Regular tensor
                    data = data.to(device)
                    targets = targets.to(device).float().view(-1, 1)

            model_outputs = model(data)

            # Handle multitask vs single-task models
            if isinstance(model_outputs, tuple):
                # Multitask model (classification, mass_regression)
                outputs, mass_outputs = model_outputs
                # Only use classification loss for evaluation
                loss = criterion(outputs, targets)
            else:
                # Single-task model
                outputs = model_outputs
                loss = criterion(outputs, targets)

            test_loss += loss.item()

            preds = (outputs > 0.5).float()
            correct += (preds == targets).sum().item()
            total += targets.size(0)

            all_preds.append(torch.sigmoid(outputs).cpu().numpy())
            all_labels.append(targets.cpu().numpy())

            # Free up memory
            del data, targets, outputs
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

    test_loss /= len(test_loader)
    accuracy = 100 * correct / total

    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)

    # Calculate ROC curve and AUC
    fpr, tpr, _ = roc_curve(all_labels.flatten(), all_preds.flatten())
    roc_auc = auc(fpr, tpr)

    # Calculate confusion matrix
    cm = confusion_matrix(all_labels.flatten(), (all_preds > 0.5).flatten())

    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.savefig("output/confusion_matrix.png")
    plt.close()

    # Plot ROC curve
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (Test Set)")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig("output/test_roc_curve.png")
    plt.close()

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"ROC AUC: {roc_auc:.4f}")

    return {
        "test_loss": test_loss,
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr,
    }
