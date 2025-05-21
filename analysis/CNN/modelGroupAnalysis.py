import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, roc_curve, auc
import seaborn as sns
import os
import pandas as pd

# Import your model architectures
from CNNs.multiStreamCNN import CalorimeterCNN as MultiStreamCNN
from CNNs.multiS3Layers import CalorimeterCNN as MultiStreamThreeLayers
from CNNs.singleStreams import CalorimeterCNN as SingleStreamCNN
from CNNs.singleStreams import (
    SingleStreamCNN_FirstThreeLayers as SingleStreamThreeLayers,
)

# Import your dataset class
from ChunkedPreprocessedDataset import ChunkedPreprocessedDataset

# Set paths
TEST_PATH = "/data/azamer/ALP_HDF5/preprocessed/test_data_metadata.json"
OUTPUT_DIR = "comparison_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Model definitions
MODEL_PATHS = {
    "MSAL": "/code/azamer/calo-ml/analysis/CNN/MSAL/best_model.pth",
    "MS3L": "/code/azamer/calo-ml/analysis/CNN/MS3L/best_model.pth",
    "SSAL": "/code/azamer/calo-ml/analysis/CNN/SSAL/best_model.pth",
    "SS3L": "/code/azamer/calo-ml/analysis/CNN/SS3L/best_model.pth",
}


def load_model(name):
    """Load the appropriate model architecture and weights"""
    if name == "MSAL":
        model = MultiStreamCNN(input_shape=(6, 32, 32))
    elif name == "MS3L":
        model = MultiStreamThreeLayers(input_shape=(6, 32, 32))
    elif name == "SSAL":
        model = SingleStreamCNN(input_shape=(6, 32, 32))
    elif name == "SS3L":
        model = SingleStreamThreeLayers(input_shape=(6, 32, 32))
    else:
        raise ValueError(f"Unknown model name: {name}")

    model.load_state_dict(torch.load(MODEL_PATHS[name], map_location=device))
    model.to(device)
    model.eval()
    return model


def get_predictions(model, data_loader):
    """Get model predictions and true labels from the data loader"""
    all_preds = []
    all_labels = []
    all_scores = []  # Raw scores before thresholding

    with torch.no_grad():
        for data, labels in data_loader:
            data = data.to(device)
            outputs = model(data)

            # Store raw scores
            all_scores.extend(outputs.cpu().numpy().flatten())

            # Get binary predictions
            preds = (outputs > 0.5).float().cpu().numpy().flatten()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy().flatten())

    return np.array(all_preds), np.array(all_labels), np.array(all_scores)


# 1. Standardized Confusion Matrices
def create_standardized_confusion_matrices():
    """Create standardized confusion matrices for all models"""
    # Load test dataset
    test_dataset = ChunkedPreprocessedDataset(TEST_PATH, max_chunks_in_memory=5)
    test_loader = DataLoader(test_dataset, batch_size=32)

    results = {}

    # Get predictions for each model
    for name in MODEL_PATHS.keys():
        print(f"Processing model: {name}")
        model = load_model(name)
        preds, labels, scores = get_predictions(model, test_loader)

        # Calculate confusion matrix
        cm = confusion_matrix(labels, preds)

        # Normalize confusion matrix
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

        results[name] = {
            "cm": cm,
            "cm_norm": cm_norm,
            "predictions": preds,
            "labels": labels,
            "scores": scores,
        }

    # Plot raw count confusion matrices
    plt.figure(figsize=(15, 12))
    plt.suptitle("Raw Count Confusion Matrices", fontsize=16)

    # Find max value for consistent color scaling
    max_count = max([results[name]["cm"].max() for name in results])

    for i, name in enumerate(results.keys()):
        cm = results[name]["cm"]
        plt.subplot(2, 2, i + 1)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", vmax=max_count)
        plt.title(f"{name} Model")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.xticks([0.5, 1.5], ["γ (0)", "ALP (1)"])
        plt.yticks([0.5, 1.5], ["γ (0)", "ALP (1)"])

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f"{OUTPUT_DIR}/standardized_raw_cm.png", dpi=300)

    # Plot normalized confusion matrices
    plt.figure(figsize=(15, 12))
    plt.suptitle("Normalized Confusion Matrices (%)", fontsize=16)

    for i, name in enumerate(results.keys()):
        cm_norm = results[name]["cm_norm"]
        plt.subplot(2, 2, i + 1)
        sns.heatmap(cm_norm, annot=True, fmt=".1%", cmap="Blues", vmin=0, vmax=1)
        plt.title(f"{name} Model")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.xticks([0.5, 1.5], ["γ (0)", "ALP (1)"])
        plt.yticks([0.5, 1.5], ["γ (0)", "ALP (1)"])

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f"{OUTPUT_DIR}/standardized_norm_cm.png", dpi=300)

    # Also create a score distribution comparison
    plt.figure(figsize=(12, 8))
    for name in results.keys():
        scores = results[name]["scores"]
        labels = results[name]["labels"]

        # Plot distribution for class 0 (gamma)
        scores_class0 = scores[labels == 0]
        plt.hist(scores_class0, bins=50, alpha=0.3, label=f"{name} - γ", density=True)

        # Plot distribution for class 1 (ALP)
        scores_class1 = scores[labels == 1]
        plt.hist(scores_class1, bins=50, alpha=0.3, label=f"{name} - ALP", density=True)

    plt.xlabel("Model Score", fontsize=14)
    plt.ylabel("Density", fontsize=14)
    plt.title("Score Distribution Comparison Across Models", fontsize=16)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"{OUTPUT_DIR}/score_distribution_comparison.png", dpi=300)

    # Save confusion matrices to CSV

    # Save raw confusion matrices
    for name in results:
        cm = results[name]["cm"]
        cm_df = pd.DataFrame(
            cm,
            index=["True γ (0)", "True ALP (1)"],
            columns=["Pred γ (0)", "Pred ALP (1)"],
        )
        cm_df.to_csv(f"{OUTPUT_DIR}/{name}_raw_confusion_matrix.csv")

    # Save normalized confusion matrices
    for name in results:
        cm_norm = results[name]["cm_norm"]
        cm_norm_df = pd.DataFrame(
            cm_norm,
            index=["True γ (0)", "True ALP (1)"],
            columns=["Pred γ (0)", "Pred ALP (1)"],
        )
        cm_norm_df.to_csv(f"{OUTPUT_DIR}/{name}_norm_confusion_matrix.csv")

    # Save performance metrics
    metrics = []
    for name in results:
        # Calculate overall accuracy
        accuracy = np.mean(results[name]["predictions"] == results[name]["labels"])

        # Calculate class-specific metrics
        true_gamma = results[name]["labels"] == 0
        true_alp = results[name]["labels"] == 1
        pred_gamma = results[name]["predictions"] == 0
        pred_alp = results[name]["predictions"] == 1

        gamma_recall = np.mean(pred_gamma[true_gamma])
        alp_recall = np.mean(pred_alp[true_alp])

        gamma_precision = np.mean(true_gamma[pred_gamma]) if np.sum(pred_gamma) > 0 else 0
        alp_precision = np.mean(true_alp[pred_alp]) if np.sum(pred_alp) > 0 else 0

        # Calculate ROC AUC
        fpr, tpr, _ = roc_curve(results[name]["labels"], results[name]["scores"])
        roc_auc = auc(fpr, tpr)

        metrics.append(
            {
                "model": name,
                "accuracy": accuracy,
                "gamma_recall": gamma_recall,
                "alp_recall": alp_recall,
                "gamma_precision": gamma_precision,
                "alp_precision": alp_precision,
                "roc_auc": roc_auc,
            }
        )

    # Save metrics to CSV
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(f"{OUTPUT_DIR}/model_performance_metrics.csv", index=False)

    return results


# 3. Robustness Testing
def add_uniform_noise(tensor, noise_level):
    """Add uniform noise to a tensor"""
    noise = torch.FloatTensor(tensor.shape).uniform_(-noise_level, noise_level).to(tensor.device)
    noisy_tensor = tensor + noise
    return noisy_tensor


class NoisyDatasetWrapper:
    """Wrapper to add noise to dataset on-the-fly"""

    def __init__(self, dataset, noise_level=0.0):
        self.dataset = dataset
        self.noise_level = noise_level

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data, label = self.dataset[idx]
        if self.noise_level > 0:
            data = add_uniform_noise(data, self.noise_level)
        return data, label


def test_robustness():
    """Test model robustness to uniform noise"""
    # Load test dataset
    base_dataset = ChunkedPreprocessedDataset(TEST_PATH, max_chunks_in_memory=5)

    # Define noise levels
    noise_levels = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05]

    # Load models
    models = {name: load_model(name) for name in MODEL_PATHS.keys()}

    # Store results
    results = {name: {"accuracy": [], "auc": []} for name in models}

    for noise in noise_levels:
        print(f"Testing with noise level {noise}")

        # Create a dataset wrapper with the current noise level
        noisy_dataset = NoisyDatasetWrapper(base_dataset, noise_level=noise)
        noisy_loader = DataLoader(noisy_dataset, batch_size=32)

        for name, model in models.items():
            # Get predictions
            preds, labels, scores = get_predictions(model, noisy_loader)

            # Calculate metrics
            accuracy = np.mean(preds == labels)
            fpr, tpr, _ = roc_curve(labels, scores)
            roc_auc = auc(fpr, tpr)

            # Store results
            results[name]["accuracy"].append(accuracy)
            results[name]["auc"].append(roc_auc)

            print(f"  {name}: Accuracy = {accuracy:.4f}, AUC = {roc_auc:.4f}")

    # Plot accuracy vs noise
    plt.figure(figsize=(10, 6))
    for name in results:
        plt.plot(noise_levels, results[name]["accuracy"], "o-", label=name)

    plt.xlabel("Uniform Noise Level", fontsize=14)
    plt.ylabel("Accuracy", fontsize=14)
    plt.title("Model Accuracy vs. Noise Level", fontsize=16)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig(f"{OUTPUT_DIR}/robustness_accuracy.png", dpi=300)

    # Plot AUC vs noise
    plt.figure(figsize=(10, 6))
    for name in results:
        plt.plot(noise_levels, results[name]["auc"], "o-", label=name)

    plt.xlabel("Uniform Noise Level", fontsize=14)
    plt.ylabel("ROC AUC", fontsize=14)
    plt.title("Model ROC AUC vs. Noise Level", fontsize=16)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig(f"{OUTPUT_DIR}/robustness_auc.png", dpi=300)

    # Save results to CSV

    # Create DataFrame for accuracy
    acc_df = pd.DataFrame(
        {
            "noise_level": noise_levels,
            **{name: results[name]["accuracy"] for name in results},
        }
    )
    acc_df.to_csv(f"{OUTPUT_DIR}/robustness_accuracy.csv", index=False)

    # Create DataFrame for AUC
    auc_df = pd.DataFrame(
        {
            "noise_level": noise_levels,
            **{name: results[name]["auc"] for name in results},
        }
    )
    auc_df.to_csv(f"{OUTPUT_DIR}/robustness_auc.csv", index=False)

    return results


# Main execution
if __name__ == "__main__":
    print("Starting model comparison analysis...")

    print("\n1. Creating standardized confusion matrices...")
    cm_results = create_standardized_confusion_matrices()

    print("\n3. Testing robustness...")
    try:
        robustness_results = test_robustness()
    except Exception as e:
        print(f"Error during robustness testing: {e}")

    print("\nAnalysis complete! Results saved to:", OUTPUT_DIR)
