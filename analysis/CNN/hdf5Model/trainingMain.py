import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os
from sklearn.metrics import roc_curve, auc, confusion_matrix
import seaborn as sns
from torch.optim import lr_scheduler
import time
import gc  # For garbage collection
import os.path


from trainingAnalysisFunctions import plot_training_curves, plot_roc_curve
from analysis.CNN.hdf5Model.CNNs.multiS3Layers import CalorimeterCNN
from ChunkedPreprocessedDataset import ChunkedPreprocessedDataset


# Define paths
MAIN_PATH = "/data/azamer/ALP_HDF5/"
TRAIN_PATH = MAIN_PATH + "preprocessed/train_data_metadata.json"
TEST_PATH = MAIN_PATH + "preprocessed/test_data_metadata.json"
VAL_PATH = MAIN_PATH + "preprocessed/val_data_metadata.json"

# Create output directory for plots and models
os.makedirs("output", exist_ok=True)


def train_model(model, train_loader, val_loader, n_epochs=20, device="cuda"):
    """
    Train the CNN model with memory optimizations
    Keep timing measurements in the same places
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=3, verbose=True)

    # For tracking metrics
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": [], "epoch_times": []}

    best_val_loss = float("inf")
    patience = 5
    patience_counter = 0
    best_model = None

    # Try-Catch block so I can stop the training whenever I want
    # and still have the best model saved
    try:
        for epoch in range(n_epochs):
            epoch_start = time.time()

            # Training phase
            model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            epoch_start = time.time()
            data_load_time = 0
            compute_time = 0
            batch_end = 0

            for batch_idx, (data, targets) in enumerate(train_loader):
                data_load_end = time.time()
                if batch_idx > 0:  # Skip first batch timing
                    data_load_time += data_load_end - batch_end

                # Forward/backward pass timing
                compute_start = time.time()

                data = data.to(device)
                targets = targets.to(device).float().view(-1, 1)

                optimizer.zero_grad()
                outputs = model(data)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                train_correct += ((outputs > 0.5).float() == targets).sum().item()
                train_total += targets.size(0)

                # Track batch time
                batch_end = time.time()
                compute_time += batch_end - compute_start

                # More accurate remaining time estimate - KEEP SAME TIMING CODE
                if batch_idx > 0 and batch_idx % 500 == 0:
                    elapsed = time.time() - epoch_start
                    batches_done = batch_idx + 1
                    sec_per_batch = elapsed / batches_done
                    remaining = (len(train_loader) - batches_done) * sec_per_batch

                    print(
                        f"  Batch {batch_idx+1}/{len(train_loader)}, "
                        f"Loss: {loss.item():.4f}, "
                        f"Avg batch: {sec_per_batch:.3f}s, "
                        f"Data loading: {data_load_time/batches_done:.3f}s, "
                        f"Compute: {compute_time/batches_done:.3f}s, "
                        f"Est. remaining: {remaining/60:.1f} min"
                    )

                # Free up memory
                del data, targets, outputs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Validation phase
            model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0
            all_outputs = []
            all_targets = []

            with torch.no_grad():
                for data, targets in val_loader:
                    data = data.to(device)
                    targets = targets.to(device).float().view(-1, 1)

                    outputs = model(data)
                    val_loss += criterion(outputs, targets).item()
                    val_correct += ((outputs > 0.5).float() == targets).sum().item()
                    val_total += targets.size(0)

                    # Store predictions and targets for ROC curve
                    all_outputs.append(outputs.cpu().numpy())
                    all_targets.append(targets.cpu().numpy())

                    # Free up memory
                    del data, targets, outputs
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None

            # Calculate epoch metrics
            epoch_train_loss = train_loss / len(train_loader)
            epoch_val_loss = val_loss / len(val_loader)
            epoch_train_acc = 100 * train_correct / train_total
            epoch_val_acc = 100 * val_correct / val_total
            current_lr = optimizer.param_groups[0]["lr"]
            epoch_time = time.time() - epoch_start
            history["epoch_times"].append(epoch_time)
            print(f"Epoch {epoch+1}/{n_epochs} completed in {epoch_time/60:.1f} minutes")

            # Update history
            history["train_loss"].append(epoch_train_loss)
            history["val_loss"].append(epoch_val_loss)
            history["train_acc"].append(epoch_train_acc)
            history["val_acc"].append(epoch_val_acc)
            history["lr"].append(current_lr)

            # Print metrics
            print(f"Epoch {epoch+1}/{n_epochs} - Time: {epoch_time:.1f}s")
            print(f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.1f}%")
            print(f"Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.1f}%")
            print(f"Learning Rate: {current_lr:.6f}\n")

            # Plot training curves every 5 epochs
            if (epoch + 1) % 5 == 0 or epoch == n_epochs - 1:
                plot_training_curves(history, save_path=f"output/curves_epoch_{epoch+1}.png")
                # save the best model every 5 epochs
                best_model = model.state_dict().copy()
                torch.save(best_model, "output/best_model.pth")

            # Early stopping check
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                best_model = model.state_dict().copy()
                torch.save(best_model, "output/best_model.pth")
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print("Early stopping triggered")
                    break

            # Learning rate scheduling
            scheduler.step(epoch_val_loss)

            # Explicit garbage collection
            gc.collect()
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

        # Load best model
        if best_model is not None:
            model.load_state_dict(best_model)

    except KeyboardInterrupt:
        print("\n" + "=" * 50)
        print("Training interrupted by user! Stopping training...")
        print("Will proceed to evaluation with best model so far.")
        print("=" * 50 + "\n")

        # Save interrupted state
        interrupted_checkpoint = {
            "epoch": len(history["train_loss"]),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "best_val_loss": best_val_loss,
        }
        torch.save(interrupted_checkpoint, "output/interrupted_model.pth")
        print("Interrupted model state saved to 'output/interrupted_model.pth'")

    # Load best model (outside try-except to ensure this happens either way)
    if best_model is not None:
        model.load_state_dict(best_model)
        print("Loaded best model from training")

    # Calculate ROC curve using validation data
    all_outputs = np.vstack(all_outputs)
    all_targets = np.vstack(all_targets)
    plot_roc_curve(all_outputs, all_targets, save_path="output/validation_roc_curve.png")
    return model, history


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

    criterion = nn.BCELoss()

    with torch.no_grad():
        for data, targets in test_loader:
            data = data.to(device)
            targets = targets.to(device).float().view(-1, 1)

            outputs = model(data)
            test_loss += criterion(outputs, targets).item()

            preds = (outputs > 0.5).float()
            correct += (preds == targets).sum().item()
            total += targets.size(0)

            all_preds.append(outputs.cpu().numpy())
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


def main():
    """Main function using preprocessed data"""
    # Parse command line arguments
    import argparse

    parser = argparse.ArgumentParser(description="Train CNN model for calorimeter data")
    parser.add_argument(
        "--continue-training", action="store_true", help="Continue training from a previously saved model"
    )
    parser.add_argument("--batch-size", type=int, default=16, help="The batch size of the current datase")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs to train (default: 10)")
    parser.add_argument(
        "--model-path",
        type=str,
        default="output/final_model.pth",
        help="Path to saved model for continued training (default: output/final_model.pth)",
    )
    args = parser.parse_args()

    # Create output directory
    os.makedirs("output", exist_ok=True)

    # Clear GPU memory first
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize model with smaller input shape if needed
    # Reduce model size by using smaller grid size
    grid_size = 32  # Smaller grid size
    model = CalorimeterCNN(input_shape=(6, grid_size, grid_size))

    # Load previous model if continuing training
    if args.continue_training:
        if os.path.exists(args.model_path):
            print(f"Loading model from {args.model_path} to continue training...")
            model.load_state_dict(torch.load(args.model_path, map_location=device))
            print("Model loaded successfully!")
        else:
            print(f"Warning: Model file {args.model_path} not found. Starting with a new model.")

    # Move model to device BEFORE loading any data
    try:
        model = model.to(device)
    except RuntimeError as e:
        print(f"Error moving model to GPU: {e}")
        print("Trying with CPU instead...")
        device = "cpu"
        model = model.to(device)

    print(model)

    # Only create the training dataset first
    print("Loading training dataset...")
    MEM_CHUNK = 200
    train_dataset = ChunkedPreprocessedDataset(TRAIN_PATH, max_chunks_in_memory=MEM_CHUNK)

    # Create training data loader with reduced batch size if needed
    batch_size = args.batch_size  # Start with smaller batch size
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=1,  # Reduce workers
        pin_memory=(device == "cuda"),
        persistent_workers=False,  # Disable for now
    )

    # Create validation dataset only when needed
    print("Loading validation dataset...")
    val_dataset = ChunkedPreprocessedDataset(VAL_PATH, max_chunks_in_memory=MEM_CHUNK)
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, num_workers=1, pin_memory=(device == "cuda"), persistent_workers=False
    )

    # Train model
    print(f"Starting training for {args.epochs} epochs...")
    trained_model, history = train_model(model, train_loader, val_loader, n_epochs=args.epochs, device=device)

    # Only load test dataset after training
    print("Loading test dataset...")
    test_dataset = ChunkedPreprocessedDataset(TEST_PATH, max_chunks_in_memory=MEM_CHUNK)
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, num_workers=1, pin_memory=(device == "cuda"), persistent_workers=False
    )

    # Plot final training curves
    plot_training_curves(history, save_path="output/final_training_curves.png")

    # Evaluate on test set
    print("Evaluating on test set...")
    test_results = evaluate_model(trained_model, test_loader, device=device)

    # Print final results
    print("\nFinal Test Results:")
    print(f"Accuracy: {test_results['accuracy']:.2f}%")
    print(f"ROC AUC: {test_results['roc_auc']:.4f}")

    # Save model
    model_filename = "continued_model.pth" if args.continue_training else "final_model.pth"
    save_path = f"output/{model_filename}"
    torch.save(trained_model.state_dict(), save_path)
    print(f"Model saved to {save_path}")


if __name__ == "__main__":
    main()
