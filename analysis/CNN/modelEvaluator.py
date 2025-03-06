import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc


def evaluate_model(model, test_loader, device):
    """
    Evaluate model performance and generate ROC curve data

    Args:
        model: Trained PyTorch model
        test_loader: DataLoader containing test data
        device: Device to run evaluation on

    Returns:
        dict: Dictionary containing evaluation metrics and ROC curve data
    """
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for data, labels in test_loader:
            data = data.to(device)
            outputs = model(data)
            all_probs.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Calculate ROC curve points
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)

    return {"fpr": fpr, "tpr": tpr, "roc_auc": roc_auc, "predictions": all_probs, "true_labels": all_labels}


def plot_roc_curve(results, save_path=None):
    """
    Plot ROC curve with AUC score

    Args:
        results: Dictionary containing ROC curve data
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(10, 8))

    # Plot ROC curve
    plt.plot(
        results["fpr"], results["tpr"], color="darkorange", lw=2, label=f'ROC curve (AUC = {results["roc_auc"]:.3f})'
    )

    # Plot diagonal reference line
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", alpha=0.5)

    # Customize plot
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)

    # Add custom styling
    sns.set_style("whitegrid")
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_prediction_distribution(results, save_path=None):
    """
    Plot distribution of model predictions for each class

    Args:
        results: Dictionary containing prediction data
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(10, 6))

    # Create separate distributions for each class
    pos_preds = results["predictions"][results["true_labels"] == 1]
    neg_preds = results["predictions"][results["true_labels"] == 0]

    # Plot distributions
    plt.hist(neg_preds, bins=50, alpha=0.5, label="γ (Photon)", density=True)
    plt.hist(pos_preds, bins=50, alpha=0.5, label="π⁰", density=True)

    plt.xlabel("Model Prediction Score")
    plt.ylabel("Density")
    plt.title("Distribution of Model Predictions by Class")
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def evaluate_training_epoch(model, val_loader, device, epoch, save_dir="training_plots"):
    """
    Evaluate model during training and save ROC curves

    Args:
        model: Current model state
        val_loader: Validation data loader
        device: Device to run evaluation on
        epoch: Current epoch number
        save_dir: Directory to save plots
    """
    results = evaluate_model(model, val_loader, device)

    # Save ROC curve for this epoch
    plot_roc_curve(results, save_path=f"{save_dir}/roc_curve_epoch_{epoch}.png")

    return results["roc_auc"]
