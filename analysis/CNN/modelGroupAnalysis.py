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

        gamma_precision = (
            np.mean(true_gamma[pred_gamma]) if np.sum(pred_gamma) > 0 else 0
        )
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


# 2. Activation Pattern Visualization
class ActivationVisualizer:
    def __init__(self, model, model_name, layer_names=None):
        self.model = model
        self.model_name = model_name
        self.activations = {}
        self.hooks = []

        # Define layers to hook based on model architecture
        if layer_names is None:
            if model_name == "MSAL" or model_name == "MS3L":
                # For multi-stream models
                self.layer_names = {
                    "layer1_stream": model.layer1_stream[0],
                    "layer2_stream": model.layer2_stream[0],
                    "layer3_stream": model.layer3_stream[0],
                    "merged_conv": model.merged_conv[0],
                }
            elif model_name == "SS3L":
                # For single-stream three layers model, access through base_cnn
                self.layer_names = {
                    "conv1": model.base_cnn.conv1[0],
                    "conv2": model.base_cnn.conv2[0],
                    "conv3": model.base_cnn.conv3[0],
                }
            else:
                # For single-stream models
                self.layer_names = {
                    "conv1": model.conv1[0],
                    "conv2": model.conv2[0],
                    "conv3": model.conv3[0],
                }
        else:
            self.layer_names = layer_names
        # Register hooks
        for name, layer in self.layer_names.items():
            hook = layer.register_forward_hook(self._get_activation(name))
            self.hooks.append(hook)

    def _get_activation(self, name):
        def hook(module, input, output):
            self.activations[name] = output.detach()

        return hook

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()

    def visualize_sample(self, input_tensor, true_label, save_dir):
        """Visualize activations for a single sample"""
        # Ensure the model is in eval mode
        self.model.eval()

        # Create output directory if it doesn't exist
        os.makedirs(save_dir, exist_ok=True)

        # Forward pass to get activations
        with torch.no_grad():
            input_tensor = input_tensor.unsqueeze(0).to(device)  # Add batch dimension
            output = self.model(input_tensor)
            prediction = 1 if output.item() > 0.5 else 0

        # Save the input image first (summed across layers)
        input_sum = input_tensor[0].sum(dim=0).cpu().numpy()
        plt.figure(figsize=(10, 8))
        plt.imshow(input_sum, cmap="viridis")
        plt.colorbar()
        plt.title(
            f"Input Energy (Sum) - True: {'ALP' if true_label == 1 else 'γ'}, Pred: {'ALP' if prediction == 1 else 'γ'}"
        )
        plt.savefig(f"{save_dir}/{self.model_name}_input_sum.png", dpi=300)
        plt.close()

        # Save individual layer inputs
        for layer_idx in range(input_tensor.shape[1]):
            layer_data = input_tensor[0, layer_idx].cpu().numpy()
            plt.figure(figsize=(8, 6))
            plt.imshow(layer_data, cmap="viridis")
            plt.colorbar()
            plt.title(f"Layer {layer_idx+1} Input")
            plt.savefig(
                f"{save_dir}/{self.model_name}_input_layer{layer_idx+1}.png", dpi=300
            )
            plt.close()

        # Now visualize each activation layer
        for name, activation in self.activations.items():
            # Get the mean activation across channels
            mean_activation = activation[0].mean(dim=0).cpu().numpy()

            plt.figure(figsize=(10, 8))
            plt.imshow(mean_activation, cmap="viridis")
            plt.colorbar()
            plt.title(f"{self.model_name} - {name} Activation")
            plt.savefig(f"{save_dir}/{self.model_name}_{name}_activation.png", dpi=300)
            plt.close()

            # Also plot top 4 strongest channel activations
            n_channels = min(4, activation.shape[1])
            plt.figure(figsize=(15, 3 * n_channels))
            plt.suptitle(
                f"{self.model_name} - {name} Top Channel Activations", fontsize=16
            )

            # Find channels with highest mean activation
            channel_means = activation[0].mean(dim=(1, 2))
            top_channels = torch.argsort(channel_means, descending=True)[:n_channels]

            for i, channel_idx in enumerate(top_channels):
                channel_data = activation[0, channel_idx].cpu().numpy()
                plt.subplot(n_channels, 1, i + 1)
                plt.imshow(channel_data, cmap="viridis")
                plt.colorbar()
                plt.title(f"Channel {channel_idx}")

            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.savefig(
                f"{save_dir}/{self.model_name}_{name}_top_channels.png", dpi=300
            )
            plt.close()


def visualize_activations():
    """Visualize activations for representative samples"""
    # Load test dataset
    test_dataset = ChunkedPreprocessedDataset(TEST_PATH, max_chunks_in_memory=5)
    test_loader = DataLoader(
        test_dataset, batch_size=1
    )  # Use batch size 1 for visualization

    # Get specific samples (2 from each class)
    sample_count = {"gamma": 0, "alp": 0}
    samples = {"gamma": [], "alp": []}

    for data, label in test_loader:
        label_val = label.item()
        if label_val == 0 and sample_count["gamma"] < 2:
            samples["gamma"].append((data[0], label_val))
            sample_count["gamma"] += 1
        elif label_val == 1 and sample_count["alp"] < 2:
            samples["alp"].append((data[0], label_val))
            sample_count["alp"] += 1

        if sample_count["gamma"] >= 2 and sample_count["alp"] >= 2:
            break

    # Visualize each sample with each model
    for class_name, class_samples in samples.items():
        for i, (sample, label) in enumerate(class_samples):
            sample_dir = f"{OUTPUT_DIR}/activations/{class_name}_sample{i+1}"
            os.makedirs(sample_dir, exist_ok=True)

            for model_name in MODEL_PATHS.keys():
                print(f"Visualizing {model_name} for {class_name} sample {i+1}")
                model = load_model(model_name)
                visualizer = ActivationVisualizer(model, model_name)

                visualizer.visualize_sample(sample, label, sample_dir)
                visualizer.remove_hooks()


# 3. Robustness Testing
def add_uniform_noise(tensor, noise_level):
    """Add uniform noise to a tensor"""
    noise = (
        torch.FloatTensor(tensor.shape)
        .uniform_(-noise_level, noise_level)
        .to(tensor.device)
    )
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
    noise_levels = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]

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


# 4. Ensemble Methods
def create_ensemble():
    """Create and evaluate ensemble models"""
    # Load test dataset
    test_dataset = ChunkedPreprocessedDataset(TEST_PATH, max_chunks_in_memory=5)
    test_loader = DataLoader(test_dataset, batch_size=32)

    # Load models
    models = {name: load_model(name) for name in MODEL_PATHS.keys()}

    # Get predictions from all models
    model_predictions = {}
    labels = None

    for name, model in models.items():
        _, true_labels, scores = get_predictions(model, test_loader)
        model_predictions[name] = scores

        if labels is None:
            labels = true_labels

    # Create different ensemble methods
    ensembles = {
        "Average": np.mean([model_predictions[name] for name in models], axis=0),
        "MS_Average": np.mean(
            [model_predictions["MSAL"], model_predictions["MS3L"]], axis=0
        ),
        "SS_Average": np.mean(
            [model_predictions["SSAL"], model_predictions["SS3L"]], axis=0
        ),
        "All3L_Average": np.mean(
            [model_predictions["MS3L"], model_predictions["SS3L"]], axis=0
        ),
        "Weighted": (
            0.3 * model_predictions["MSAL"]
            + 0.3 * model_predictions["MS3L"]
            + 0.2 * model_predictions["SSAL"]
            + 0.2 * model_predictions["SS3L"]
        ),
    }

    # Calculate metrics for all models and ensembles
    results = {}

    # First add individual models
    for name in models:
        fpr, tpr, _ = roc_curve(labels, model_predictions[name])
        roc_auc = auc(fpr, tpr)

        # Get binary predictions
        binary_preds = (model_predictions[name] > 0.5).astype(int)
        accuracy = np.mean(binary_preds == labels)

        results[name] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc, "accuracy": accuracy}

    # Then add ensembles
    for name, scores in ensembles.items():
        fpr, tpr, _ = roc_curve(labels, scores)
        roc_auc = auc(fpr, tpr)

        # Get binary predictions
        binary_preds = (scores > 0.5).astype(int)
        accuracy = np.mean(binary_preds == labels)

        results[f"Ensemble_{name}"] = {
            "fpr": fpr,
            "tpr": tpr,
            "auc": roc_auc,
            "accuracy": accuracy,
        }

    # Plot ROC curves
    plt.figure(figsize=(10, 8))

    # First plot individual models
    for name in models:
        plt.plot(
            results[name]["fpr"],
            results[name]["tpr"],
            label=f"{name} (AUC = {results[name]['auc']:.3f})",
        )

    # Then plot ensembles with dashed lines
    for name in ensembles:
        key = f"Ensemble_{name}"
        plt.plot(
            results[key]["fpr"],
            results[key]["tpr"],
            "--",
            label=f"Ensemble {name} (AUC = {results[key]['auc']:.3f})",
        )

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate", fontsize=14)
    plt.ylabel("True Positive Rate", fontsize=14)
    plt.title("ROC Curves for Individual Models and Ensembles", fontsize=16)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(f"{OUTPUT_DIR}/ensemble_roc.png", dpi=300)

    # Create a bar chart comparing accuracy
    plt.figure(figsize=(12, 6))
    accuracies = {k: v["accuracy"] for k, v in results.items()}
    aucs = {k: v["auc"] for k, v in results.items()}

    # Sort by AUC
    sorted_names = sorted(accuracies.keys(), key=lambda x: aucs[x], reverse=True)

    x = np.arange(len(sorted_names))
    width = 0.35

    plt.bar(
        x - width / 2,
        [accuracies[name] for name in sorted_names],
        width,
        label="Accuracy",
    )
    plt.bar(x + width / 2, [aucs[name] for name in sorted_names], width, label="AUC")

    plt.xlabel("Model", fontsize=14)
    plt.ylabel("Score", fontsize=14)
    plt.title("Model Performance Comparison", fontsize=16)
    plt.xticks(x, sorted_names, rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/ensemble_comparison.png", dpi=300)

    # Save ensemble results to CSV

    # Save overall performance metrics
    metrics = []
    for name, result in results.items():
        metrics.append(
            {"model": name, "accuracy": result["accuracy"], "auc": result["auc"]}
        )

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(f"{OUTPUT_DIR}/ensemble_performance_metrics.csv", index=False)

    # Save detailed ROC curve data for each model and ensemble
    for name, result in results.items():
        roc_df = pd.DataFrame({"fpr": result["fpr"], "tpr": result["tpr"]})
        roc_df.to_csv(f"{OUTPUT_DIR}/{name}_roc_curve_data.csv", index=False)

    # Save raw predictions for potential future analysis
    # For individual models
    model_predictions_df = pd.DataFrame(model_predictions)
    model_predictions_df["true_labels"] = labels
    model_predictions_df.to_csv(f"{OUTPUT_DIR}/all_model_predictions.csv", index=False)

    # For ensembles
    ensemble_predictions = {name: scores for name, scores in ensembles.items()}
    ensemble_df = pd.DataFrame(ensemble_predictions)
    ensemble_df["true_labels"] = labels
    ensemble_df.to_csv(f"{OUTPUT_DIR}/all_ensemble_predictions.csv", index=False)

    return results


# Main execution
if __name__ == "__main__":
    print("Starting model comparison analysis...")

    print("\n1. Creating standardized confusion matrices...")
    cm_results = create_standardized_confusion_matrices()

    print("\n2. Visualizing activations...")
    visualize_activations()

    print("\n3. Testing robustness...")
    robustness_results = test_robustness()

    print("\n4. Creating and evaluating ensembles...")
    ensemble_results = create_ensemble()

    print("\nAnalysis complete! Results saved to:", OUTPUT_DIR)
