import numpy as np
import torch
import h5py
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# Import your existing components
from ChunkedPreprocessedDataset import ChunkedPreprocessedDataset
from CNNs.singleStreams import SingleStreamCNN_FirstThreeLayers


def load_cnn_model(model_path, device):
    """Load CNN model"""
    model = SingleStreamCNN_FirstThreeLayers(input_shape=(6, 32, 32))
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model


def get_cnn_predictions(model, test_dataset, device, batch_size=32):
    """Get CNN predictions in the same order as test dataset"""
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)  # Important: no shuffle!

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for data, labels in test_loader:
            data = data.to(device)
            outputs = model(data)

            batch_preds = outputs.cpu().numpy().flatten()
            batch_labels = labels.cpu().numpy().flatten()

            all_preds.extend(batch_preds)
            all_labels.extend(batch_labels)

    return np.array(all_preds), np.array(all_labels)


def save_predictions(hdf5_path, predictions):
    """Save predictions to HDF5 file - following grad student's pattern"""
    with h5py.File(hdf5_path, "r+") as f:
        if "cnn_prediction" in f["jets"].dtype.names:
            print("CNN predictions already exist in dataset")
            # Would need to rebuild dataset - for now just print warning
            print("Warning: Cannot easily overwrite existing field in structured array")
        else:
            print("Adding cnn_prediction field to jets dataset")
            # Read existing data
            old_data = f["jets"][:]

            # Create new dtype
            new_dtype = f["jets"].dtype.descr + [("cnn_prediction", "<f4")]

            # Create new array
            new_data = np.empty(len(old_data), dtype=new_dtype)

            # Copy old fields
            for field in f["jets"].dtype.names:
                new_data[field] = old_data[field]

            # Add predictions
            new_data["cnn_prediction"] = predictions.astype(np.float32)

            # Replace dataset
            del f["jets"]
            f.create_dataset("jets", data=new_data)

        print("Saved CNN predictions under 'cnn_prediction'")


def plot_roc_curve(labels, predictions, save_path="cnn_roc_curve.png"):
    """Create ROC curve - following grad student's pattern"""
    fpr, tpr, _ = roc_curve(labels, predictions)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="blue", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("CNN ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()

    return roc_auc


def main(test_data_path, model_path, hdf5_path):
    """Main function following grad student's pattern"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    print("Loading CNN model...")
    model = load_cnn_model(model_path, device)

    # Load test data
    print("Loading test data...")
    test_dataset = ChunkedPreprocessedDataset(test_data_path, max_chunks_in_memory=5)

    # Get predictions
    print("Getting predictions...")
    predictions, labels = get_cnn_predictions(model, test_dataset, device)

    print(f"Generated {len(predictions)} predictions")
    print(f"Prediction range: {predictions.min():.6f} to {predictions.max():.6f}")

    # Save predictions to HDF5
    print("Saving predictions...")
    save_predictions(hdf5_path, predictions)

    # Create ROC curve
    print("Creating ROC curve...")
    auc_score = plot_roc_curve(labels, predictions)
    print(f"AUC: {auc_score:.4f}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 4:
        print("Usage: python add_cnn_predictions.py <test_data_path> <model_path> <hdf5_path>")
        sys.exit(1)

    test_data_path = sys.argv[1]
    model_path = sys.argv[2]
    hdf5_path = sys.argv[3]

    main(test_data_path, model_path, hdf5_path)
