"""
Training engine for CNN models with mixed precision support.
Handles both single-task and multi-task training scenarios.
"""

import numpy as np
import torch
from torch import nn
from torch.optim import lr_scheduler
from torch.amp import GradScaler, autocast
import time
import gc
import os
import pandas as pd
from trainingAnalysisFunctions import plot_training_curves, plot_roc_curve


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
    output_dir="output",
):
    """
    Train the CNN model with memory optimizations and mixed precision.
    Keep timing measurements in the same places.

    Args:
        model: PyTorch model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        optimizer: PyTorch optimizer
        n_epochs: Number of epochs to train
        device: Device to use for training
        starting_epoch: Starting epoch for continued training
        learning_rate: Learning rate for training
        early_stopping: Whether to use early stopping
        alpha: Loss weight for classification task
        beta: Loss weight for mass regression task
        output_dir: Directory to save outputs

    Returns:
        tuple: (trained_model, training_history)
    """
    scaler = GradScaler("cuda")

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    criterion = nn.BCEWithLogitsLoss()

    # Detect if model is multi-task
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
                if len(batch_data) == 3:  
                    # Multi-task: (data, targets, masses)
                    data, targets, masses = batch_data
                    is_multitask = True
                else:  
                    # Single-task: (data, targets)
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
                with autocast(device_type="cuda"):
                    model_outputs = model(data)

                    # Handle single-task vs multi-task outputs
                    if isinstance(model_outputs, tuple):  # Multi-task model
                        classification_outputs, mass_outputs = model_outputs

                        # Classification loss
                        class_loss = criterion(classification_outputs, targets)

                        # Mass regression loss (only for ALPs, where targets == 1)
                        if is_multitask and masses is not None:
                            alp_mask = (targets == 1).squeeze()
                            if alp_mask.sum() > 0: 
                                 # Only if there are ALPs in this batch
                                mass_criterion = nn.MSELoss()
                                mass_loss = mass_criterion(mass_outputs[alp_mask], masses[alp_mask])
                                # Weighted combination
                                loss = alpha * class_loss + beta * mass_loss
                            else:
                                loss = class_loss  
                                # No ALPs in batch, only classification loss
                        else:
                            loss = class_loss

                        outputs = classification_outputs 
                         # Use classification for accuracy calc
                    else:  
                        # Single-task model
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
                    if len(batch_data) == 3: 
                        # Multi-task
                        data, targets, masses = batch_data
                        is_multitask = True
                    else:  
                        # Single-task
                        data, targets = batch_data
                        masses = None
                        is_multitask = False

                    if hasattr(data, "features"): 
                         # SpConv tensor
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
                    if isinstance(model_outputs, tuple): 
                         # Multi-task model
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
                    else:  
                        # Single-task model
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
