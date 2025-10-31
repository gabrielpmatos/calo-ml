import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import os
from torch.optim import lr_scheduler
import time
import gc  # For garbage collection
import os.path
import pandas as pd
import argparse
from trainingAnalysisFunctions import plot_training_curves, plot_roc_curve, evaluate_model
import json
# from CNNs.multiS3Layers import CalorimeterCNN
from ChunkedPreprocessedDataset import ChunkedPreprocessedDataset
from spCNN.spConvDataset import SpConvDataset, get_dataloader
from spCNN.SS3L_3D import CalorimeterCNN as CalorimeterCNN_3D

import torch.multiprocessing as mp
# Define paths
# MAIN_PATH = "/data/azamer/ALP_HDF5/"
from torch.cuda.amp import GradScaler, autocast
MAIN_PATH = os.environ.get("ALP_DATA_PATH", "/home/azamer/data/ALP_HDF5")
TRAIN_PATH = MAIN_PATH + "/preprocessed/train_data_metadata.json"
TEST_PATH = MAIN_PATH + "/preprocessed/test_data_metadata.json"
VAL_PATH = MAIN_PATH + "/preprocessed/val_data_metadata.json"

# Create output directory for plots and models
output_dir = "output"


def create_model(model_name, input_shape):
    """Factory function to create models based on name"""
    if model_name == "MSAL":
        from CNNs.multiStreamCNN import CalorimeterCNN

        return CalorimeterCNN(input_shape=input_shape)
    elif model_name == "MS3L":
        from CNNs.multiS3Layers import CalorimeterCNN

        return CalorimeterCNN(input_shape=input_shape)
    elif model_name == "SSAL":
        from CNNs.singleStreams import CalorimeterCNN

        return CalorimeterCNN(input_shape=input_shape)
    elif model_name == "SS3L":
        from CNNs.singleStreams import SingleStreamCNN_FirstThreeLayers

        return SingleStreamCNN_FirstThreeLayers(input_shape=input_shape)
    elif model_name == "SpConv_SS3L":
        from spCNN.SS3L import CalorimeterCNN

        return CalorimeterCNN(input_shape=input_shape)
    elif model_name == "SpConv_SS3L_3D":  # NEW 3D MODEL
        return CalorimeterCNN_3D(input_shape=input_shape)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def save_sweep_results(args, test_results, history, output_dir):
    sweep_results = {
        "job_id": args.job_id,
        "hyperparameters": {
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "alpha": args.alpha,
            "beta": args.beta,
            "weight_decay": args.weight_decay,
            "optimizer": args.optimizer,
            "epochs": args.epochs
        },
        "final_results": {
            "test_accuracy": test_results["accuracy"],
            "test_auc": test_results["roc_auc"],
            "final_train_loss": history["train_loss"][-1],
            "final_val_loss": history["val_loss"][-1],
            "epochs_trained": len(history["train_loss"])
        }
    }
    
    with open(f"{output_dir}/sweep_results.json", "w") as f:
        json.dump(sweep_results, f, indent=2)

def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    n_epochs=20,
    device="cuda",
    starting_epoch=0,
    learning_rate=0.001,
    early_stopping=True,
    alpha=1.0,
    beta=0.3,
    
):
    """ "
    Train the CNN model with memory optimizations
    Keep timing measurements in the same places
    """
    scaler = GradScaler("cuda")

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()

    test_input = next(iter(train_loader))
    test_data = test_input[0] if len(test_input) > 2 else test_input[0]
    with torch.no_grad():
        test_output = model(test_data[:1] if hasattr(test_data, "__getitem__") else test_data)
        is_multitask_model = isinstance(test_output, tuple)

    if is_multitask_model:
        print(f"Multi-task model detected. Loss weights: α={alpha} (classification), β={beta} (mass regression)")
    else:
        print("Single-task model detected.")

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
            # Training phase
            model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            epoch_start = time.time()
            data_load_time = 0
            compute_time = 0
            batch_end = 0

            # Forward/backward pass timing
            for batch_idx, batch_data in enumerate(train_loader):
                data_load_end = time.time()
                if batch_idx > 0:  # Skip first batch timing
                    data_load_time += data_load_end - batch_end

                # Forward/backward pass timing
                compute_start = time.time()

                # Handle both single-task and multi-task data
                if len(batch_data) == 3:  # Multi-task: (data, targets, masses)
                    data, targets, masses = batch_data
                    is_multitask = True
                else:  # Single-task: (data, targets)
                    data, targets = batch_data
                    masses = None
                    is_multitask = False

                if hasattr(data, "features"):
                    # SpConv tensor
                    targets = targets.float().view(-1, 1)
                    if is_multitask:
                        masses = masses.float().view(-1, 1)
                else:
                    data = data.to(device)
                    targets = targets.to(device).float().view(-1, 1)
                    if is_multitask:
                        masses = masses.to(device).float().view(-1, 1)

                optimizer.zero_grad()
                with autocast():
                    model_outputs = model(data)

                    # Handle single-task vs multi-task outputs
                    if isinstance(model_outputs, tuple):  # Multi-task model
                        classification_outputs, mass_outputs = model_outputs

                        # Classification loss
                        class_loss = criterion(classification_outputs, targets)

                        # Mass regression loss (only for ALPs, where targets == 1)
                        if is_multitask and masses is not None:
                            alp_mask = (targets == 1).squeeze()
                            if alp_mask.sum() > 0:  # Only if there are ALPs in this batch
                                mass_criterion = nn.MSELoss()
                                mass_loss = mass_criterion(mass_outputs[alp_mask], masses[alp_mask])
                                # Weighted combination
                                loss = alpha * class_loss + beta * mass_loss
                            else:
                                loss = class_loss  # No ALPs in batch, only classification loss
                        else:
                            loss = class_loss

                        outputs = classification_outputs  # Use classification for accuracy calc
                    else:  # Single-task model
                        outputs = model_outputs
                        loss = criterion(outputs, targets)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                probabilities = torch.sigmoid(outputs)


                train_loss += loss.item()
                train_correct += ((probabilities > 0.5).float() == targets).sum().item()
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

                del data, targets, outputs
                if torch.cuda.is_available() and batch_idx % 100 == 0:
                    # might be a time sink to wipe each time
                    torch.cuda.empty_cache()

            # Validation phase
            model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0
            all_outputs = []
            all_targets = []

            with torch.no_grad():
                for batch_data in val_loader:
                    # Handle both single-task and multi-task data
                    if len(batch_data) == 3:  # Multi-task
                        data, targets, masses = batch_data
                        is_multitask = True
                    else:  # Single-task
                        data, targets = batch_data
                        masses = None
                        is_multitask = False

                    if hasattr(data, "features"):  # SpConv tensor
                        targets = targets.float().view(-1, 1)
                        if is_multitask:
                            masses = masses.float().view(-1, 1)
                    else:  # Regular tensor
                        data = data.to(device)
                        targets = targets.to(device).float().view(-1, 1)
                        if is_multitask:
                            masses = masses.to(device).float().view(-1, 1)

                    model_outputs = model(data)

                    # Handle single-task vs multi-task outputs
                    if isinstance(model_outputs, tuple):  # Multi-task model
                        classification_outputs, mass_outputs = model_outputs

                        # Classification loss
                        class_loss = criterion(classification_outputs, targets)

                        # Mass regression loss (only for ALPs)
                        mass_criterion = nn.MSELoss()
                        if is_multitask and masses is not None:
                            alp_mask = (targets == 1).squeeze()
                            if alp_mask.sum() > 0:
                                mass_loss = mass_criterion(mass_outputs[alp_mask], masses[alp_mask])
                                val_loss += (alpha * class_loss + beta * mass_loss).item()
                            else:
                                val_loss += class_loss.item()
                        else:
                            val_loss += class_loss.item()

                        outputs = classification_outputs
                    else:  # Single-task model
                        outputs = model_outputs
                        val_loss += criterion(outputs, targets).item()

                    probabilities = torch.sigmoid(outputs)
                    val_correct += ((probabilities > 0.5).float() == targets).sum().item()
                    val_total += targets.size(0)

                    # Store predictions and targets for ROC curve
                    all_outputs.append(probabilities.cpu().numpy())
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
            # Save training stats to CSV
            stats_data = {
                "epoch": starting_epoch + epoch + 1,
                "train_loss": epoch_train_loss,
                "val_loss": epoch_val_loss,
                "train_acc": epoch_train_acc,
                "val_acc": epoch_val_acc,
                "learning_rate": current_lr,
                "epoch_time": epoch_time,
            }

            stats_df = pd.DataFrame([stats_data])
            csv_path = f"{output_dir}/training_stats.csv"

            # Append to existing CSV or create new one
            if os.path.exists(csv_path):
                stats_df.to_csv(csv_path, mode="a", header=False, index=False)
            else:
                stats_df.to_csv(csv_path, mode="w", header=True, index=False)

            # Print metrics
            print(f"Epoch {epoch+1}/{n_epochs} - Time: {epoch_time:.1f}s")
            print(f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.1f}%")
            print(f"Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.1f}%")
            print(f"Learning Rate: {current_lr:.6f}\n")

            # Plot training curves every 5 epochs
            if (epoch + 1) % 5 == 0 or epoch == n_epochs - 1:
                plot_training_curves(history, save_path=f"{output_dir}/curves_epoch_{epoch+1}.png")
                # save the best model every 5 epochs
                best_model = model.state_dict().copy()
                torch.save(best_model, f"{output_dir}/best_model.pth")

            # Early stopping check
            if epoch_val_loss < best_val_loss or not early_stopping:
                # if the validation loss improved, save the model
                # or if early stopping is not enabled then save the model regardless
                best_val_loss = epoch_val_loss
                best_model = model.state_dict().copy()
                torch.save(best_model, f"{output_dir}/best_model.pth")
                patience_counter = 0
            elif early_stopping:
                patience_counter += 1
                if patience_counter >= patience:
                    print("Early stopping triggered")
                    break

            scheduler.step(epoch_val_loss)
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
        torch.save(interrupted_checkpoint, f"{output_dir}/interrupted_model.pth")
        print(f"Interrupted model state saved to '{output_dir}/interrupted_model.pth'")

    # Load best model (outside try-except to ensure this happens either way)
    if best_model is not None:
        model.load_state_dict(best_model)
        print("Loaded best model from training")

    # Calculate ROC curve using validation data
    all_outputs = np.vstack(all_outputs)
    all_targets = np.vstack(all_targets)
    plot_roc_curve(all_outputs, all_targets, save_path=f"{output_dir}/validation_roc_curve.png")
    return model, history


def main():
    global output_dir
    """Main function using preprocessed data"""

    parser = argparse.ArgumentParser(description="Train CNN model for calorimeter data")
    parser.add_argument(
        "--continue-training", action="store_true", help="Continue training from a previously saved model"
    )
    parser.add_argument(
        "--learning-rate",
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate for training (default: 0.001, use 0.0001 for fine-tuning)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="SpConv_SS3L",
        choices=["MSAL", "MS3L", "SSAL", "SS3L", "SpConv_SS3L","SpConv_SS3L_3D"],
        help="Model architecture to use (default: MS3L)",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="The batch size of the current datase")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs to train (default: 10)")

    parser.add_argument(
        "--model-path",
        type=str,
        help="Path to saved model for continued training",
    )
    parser.add_argument(
    "--early-stopping",
    action="store_true", 
    default=True,
    help="Enable early stopping"
)
    parser.add_argument(
        "--alpha",
        type=float,
        help="multitask weight for classification",
        default=1,
    )
    parser.add_argument(
        "--beta",
        type=float,
        help="multitask weight for mass classification",
        default=0,
    )

    parser.add_argument(
        "--optimizer",
        type=str,
        default = "Adam",
        choices=["Adam", "AdamW", "SGD"],
        help="Optimizer to use for training (default: Adam)",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--job-id", type=str, default="", 
                   help="Unique job identifier")
    parser.add_argument("--dataset", type=str,
                        default = "rawCords",
                   help="preprocessed directory to use, default is multiTask")
    args = parser.parse_args()
    output_dir = f"output/{args.model}"
    if(args.job_id!=""):
        output_dir += f"_{args.job_id}"
    os.makedirs(output_dir, exist_ok=True)
    if not args.model_path:
        args.model_path = f"{output_dir}/final_model.pth"


    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    grid_size = 64
    # Updated to increase the availible spacial resolution
    batch_size = args.batch_size
    print(f"Creating {args.model} model...")
    if args.model == "SpConv_SS3L":
        model = create_model(args.model, input_shape=(5, 1000, 1000))  
        is_3d_model = False
    elif args.model == "SpConv_SS3L_3D":
        # 3D format: (x_max, y_max, n_layers)
        model = create_model(args.model, input_shape=(144, 64, 3))
        is_3d_model = True
    else:
        model = create_model(args.model, input_shape=(6, grid_size, grid_size))
        is_3d_model = False

    # Load previous model if continuing training
    starting_epoch = 0
    if args.continue_training:
        if os.path.exists(args.model_path):
            print(f"Loading model from {args.model_path} to continue training...")

            checkpoint = torch.load(args.model_path, map_location=device)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                # If it's a full checkpoint with state dict
                model.load_state_dict(checkpoint["model_state_dict"])
                starting_epoch = checkpoint.get("epoch", 0)
                print(f"Resuming from epoch {starting_epoch}")
            else:
                model.load_state_dict(checkpoint)
                print("loaded from state dict")
            print("Model loaded successfully!")
        else:
            print(f"Warning: Model file {args.model_path} not found. Starting with a new model.")
        # if the path alrady exists, load the training stats
        if os.path.exists(f"{output_dir}/training_stats.csv"):
            existing_stats = pd.read_csv(f"{output_dir}/training_stats.csv")
            starting_epoch = existing_stats["epoch"].max() if len(existing_stats) > 0 else 0
            print(f"Continuing from epoch {starting_epoch}")
    print("cleared the path statement")
    # Move model to device BEFORE loading any data
    try:
        print("Moving model to GPU...")
        model = model.to(device)
    except RuntimeError as e:
        print(f"Error moving model to GPU: {e}")
        print("Trying with CPU instead...")
        device = "cpu"
        model = model.to(device)

    print(model)

    # Only create the training dataset first
    print("Loading training dataset...")

    MEM_CHUNK = 50

    if args.model.startswith("SpConv_"):
        # Use SpConv dataset and loader
        SPCONV_PATH = MAIN_PATH + "/" +args.dataset
        TRAIN_PATH = SPCONV_PATH + "/preprocessed/train_data_metadata_spconv.json"
        TEST_PATH = SPCONV_PATH + "/preprocessed/test_data_metadata_spconv.json"
        VAL_PATH = SPCONV_PATH + "/preprocessed/val_data_metadata_spconv.json"
        train_dataset = SpConvDataset(TRAIN_PATH, max_chunks_in_memory=MEM_CHUNK)
        val_dataset = SpConvDataset(VAL_PATH, max_chunks_in_memory=MEM_CHUNK)
        test_dataset = SpConvDataset(TEST_PATH, max_chunks_in_memory=MEM_CHUNK)

        expected_format = "spconv_3d" if is_3d_model else "spconv_2d"
        if train_dataset.format_type != expected_format:
            raise ValueError(f"Model {args.model} expects {expected_format} format, "
                           f"but dataset has {train_dataset.format_type}")
        print(f"Using {train_dataset.format_type} format with {args.model}")
        test_loader = get_dataloader(test_dataset, batch_size=batch_size, device=device, shuffle=False, num_workers=0)
        val_loader = get_dataloader(val_dataset, batch_size=batch_size, device=device, shuffle=False, num_workers=0)
        train_loader = get_dataloader(train_dataset, batch_size=batch_size, device=device, shuffle=False, num_workers=0)
    else:
        # Use original dataset and loader
        train_dataset = ChunkedPreprocessedDataset(TRAIN_PATH, max_chunks_in_memory=MEM_CHUNK)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=1,
            pin_memory=(device == "cuda"),
            persistent_workers=False,
        )

        print("Loading validation dataset...")
        val_dataset = ChunkedPreprocessedDataset(VAL_PATH, max_chunks_in_memory=MEM_CHUNK)
        # val_dataset = DirectHDF5Dataset(hdf5Paths["val"],grid_size,normalization)

        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, num_workers=1, pin_memory=(device == "cuda"), persistent_workers=False
        )
        # Only load test dataset after training
        print("Loading test dataset...")
        test_dataset = ChunkedPreprocessedDataset(TEST_PATH, max_chunks_in_memory=MEM_CHUNK)
        # test_dataset = DirectHDF5Dataset(hdf5Paths["test"],grid_size,normalization)
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, num_workers=1, pin_memory=(device == "cuda"), persistent_workers=False
        )
    if args.optimizer == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, 
                                    weight_decay=args.weight_decay)
    elif args.optimizer == "AdamW":
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, 
                                    weight_decay=args.weight_decay)
    elif args.optimizer == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, 
                                momentum=0.9, weight_decay=args.weight_decay)

    # Train model
    print(f"Starting training for {args.epochs} epochs...")
    trained_model, history = train_model(
        model,
        train_loader,
        val_loader,
        optimizer,
        n_epochs=args.epochs,
        device=device,
        starting_epoch=starting_epoch,
        learning_rate=args.learning_rate,
        early_stopping=args.early_stopping,
        alpha=args.alpha,
        beta=args.beta,
        
    )

    # Plot final training curves
    # plot_training_curves(history, save_path=f"{output_dir}/final_training_curves.png")

    # Evaluate on test set
    print("Evaluating on test set...")
    test_results = evaluate_model(trained_model, test_loader, device=device)
    save_sweep_results(args,test_results, history, output_dir)


    # Print final results
    print("\nFinal Test Results:")
    print(f"Accuracy: {test_results['accuracy']:.2f}%")
    print(f"ROC AUC: {test_results['roc_auc']:.4f}")

    # Save model
    model_filename = "continued_model.pth" if args.continue_training else "final_model.pth"
    save_path = f"{output_dir}/{model_filename}"
    torch.save(trained_model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
    pass



if __name__ == "__main__":
    
    main()
