#!/usr/bin/env python3
"""
Enhanced CNN training script with modular architecture.
Supports both YAML configuration files and command line arguments.
Maintains compatibility with original trainingMain.py while adding new features.
"""

import argparse
import os
import gc
import json
import torch

# Import modular components
from core.models import create_model
from core.data_utils import create_datasets, create_data_loaders, create_optimizer
from core.training import train_model
from core.config import load_config, merge_config_with_args

# Import analysis functions
from trainingAnalysisFunctions import evaluate_model

# Set up paths
MAIN_PATH = os.environ.get("ALP_DATA_PATH", "/home/azamer/data/ALP_HDF5")


def save_sweep_results(args, test_results, history, output_dir):
    """Save hyperparameter sweep results to JSON file."""
    sweep_results = {
        "job_id": args.job_id,
        "hyperparameters": {
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "alpha": args.alpha,
            "beta": args.beta,
            "weight_decay": args.weight_decay,
            "optimizer": args.optimizer,
            "epochs": args.epochs,
        },
        "final_results": {
            "test_accuracy": test_results["accuracy"],
            "test_auc": test_results["roc_auc"],
            "final_train_loss": history["train_loss"][-1],
            "final_val_loss": history["val_loss"][-1],
            "epochs_trained": len(history["train_loss"]),
        },
    }

    with open(f"{output_dir}/sweep_results.json", "w") as f:
        json.dump(sweep_results, f, indent=2)


def setup_output_directory(args):
    """Create and return output directory path."""
    output_dir = f"output/{args.model}"
    if args.job_id:
        output_dir += f"_{args.job_id}"
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def load_existing_model(model, args, output_dir, device):
    """Load existing model for continued training."""
    starting_epoch = 0

    if not args.model_path:
        args.model_path = f"{output_dir}/final_model.pth"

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

        # Load existing training stats if available
        stats_path = f"{output_dir}/training_stats.csv"
        if os.path.exists(stats_path):
            import pandas as pd

            existing_stats = pd.read_csv(stats_path)
            starting_epoch = existing_stats["epoch"].max() if len(existing_stats) > 0 else 0
            print(f"Continuing from epoch {starting_epoch}")

    return starting_epoch


def determine_input_shape(args):
    """Determine input shape based on model type and dataset."""
    grid_size = 64

    if args.model == "SpConv_SS3L" or args.model == "SpConv_SS3L_3D":
        # Try to read shape from dataset metadata
        spconv_path = os.path.join(MAIN_PATH, args.dataset, "preprocessed")
        metadata_path = os.path.join(spconv_path, "train_data_metadata_spconv.json")

        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)

                n_channels = metadata.get('n_channels', 3)
                spatial_shape = tuple(metadata['spatial_shape'])

                if args.model == "SpConv_SS3L":
                    # For 2D models: (n_channels, height, width)
                    input_shape = (n_channels,) + spatial_shape
                    print(f"Read input shape from metadata: {input_shape}")
                    print(f"  n_channels: {n_channels}, spatial_shape: {spatial_shape}")
                    return input_shape
                else:
                    # For 3D models: spatial_shape is already (height, width, layers)
                    print(f"Read 3D input shape from metadata: {spatial_shape}")
                    return spatial_shape
            except Exception as e:
                print(f"Warning: Could not read metadata from {metadata_path}: {e}")
                print("Falling back to default input shape")

        # Fallback to legacy hardcoded shapes
        print("Using legacy hardcoded input shapes")
        if args.model == "SpConv_SS3L":
            if args.dataset == "rawCords6":
                return (6, 144, 64)  
            else:
                return (3, 144, 64)  
        elif args.model == "SpConv_SS3L_3D":
            if args.dataset == "rawCords6":
                return (144, 64, 6)
            else:
                return (144, 64, 3)  
    else:
        return (6, grid_size, grid_size)


def setup_device_and_model(model, device):
    """Move model to appropriate device with error handling."""
    try:
        print("Moving model to GPU...")
        model = model.to(device)
    except RuntimeError as e:
        print(f"Error moving model to GPU: {e}")
        print("Trying with CPU instead...")
        device = "cpu"
        model = model.to(device)

    return model, device


def create_argument_parser():
    """Create argument parser with all training options."""
    parser = argparse.ArgumentParser(description="Train CNN model for calorimeter data")

    # Configuration file
    parser.add_argument("--config", type=str, help="Path to YAML configuration file")

    # Training parameters
    parser.add_argument(
        "--continue-training", action="store_true", help="Continue training from a previously saved model"
    )
    parser.add_argument(
        "--learning-rate", "--lr", type=float, default=0.001, help="Learning rate for training (default: 0.001)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="SpConv_SS3L",
        choices=["MSAL", "MS3L", "SSAL", "SS3L", "SpConv_SS3L", "SpConv_SS3L_3D"],
        help="Model architecture to use",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="The batch size of the current dataset")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs to train")
    parser.add_argument("--model-path", type=str, help="Path to saved model for continued training")
    parser.add_argument("--early-stopping", action="store_true", default=True, help="Enable early stopping")

    # Multi-task learning weights
    parser.add_argument("--alpha", type=float, default=1.0, help="Multi-task weight for classification")
    parser.add_argument("--beta", type=float, default=0.0, help="Multi-task weight for mass regression")

    # Optimizer settings
    parser.add_argument(
        "--optimizer", type=str, default="Adam", choices=["Adam", "AdamW", "SGD"], help="Optimizer to use for training"
    )
    parser.add_argument("--weight-decay", type=float, default=1e-5, help="Weight decay for optimizer")

    # Job management
    parser.add_argument("--job-id", type=str, default="", help="Unique job identifier")
    parser.add_argument("--dataset", type=str, default="multiTask", help="Preprocessed directory to use")

    return parser


def main():
    """Main training function."""
    parser = create_argument_parser()
    cli_args = parser.parse_args()

    # Load configuration from YAML if provided
    if cli_args.config:
        print(f"Loading configuration from {cli_args.config}")
        config = load_config(cli_args.config)
        args = merge_config_with_args(config, cli_args)
    else:
        args = cli_args

    # Setup output directory
    output_dir = setup_output_directory(args)
    print(f"Output directory: {output_dir}")

    # Setup device
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create model
    input_shape = determine_input_shape(args)
    print(f"Creating {args.model} model with input shape {input_shape}...")
    model = create_model(args.model, input_shape)

    # Move model to device
    model, device = setup_device_and_model(model, device)
    print(model)

    # Load existing model if continuing training
    starting_epoch = load_existing_model(model, args, output_dir, device)

    # Create datasets and data loaders
    print("Creating datasets...")
    train_dataset, val_dataset, test_dataset = create_datasets(args, MAIN_PATH)

    print("Creating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(train_dataset, val_dataset, test_dataset, args, device)

    # Create optimizer
    optimizer = create_optimizer(model, args)

    # Train model
    print(f"Starting training for {args.epochs} epochs...")
    trained_model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        n_epochs=args.epochs,
        device=device,
        starting_epoch=starting_epoch,
        learning_rate=args.learning_rate,
        early_stopping=args.early_stopping,
        alpha=args.alpha,
        beta=args.beta,
        output_dir=output_dir,
    )

    # Evaluate on test set
    print("Evaluating on test set...")
    test_results = evaluate_model(trained_model, test_loader, device=device)
    save_sweep_results(args, test_results, history, output_dir)

    # Print final results
    print("\nFinal Test Results:")
    print(f"Accuracy: {test_results['accuracy']:.2f}%")
    print(f"ROC AUC: {test_results['roc_auc']:.4f}")

    # Save model
    model_filename = "continued_model.pth" if args.continue_training else "final_model.pth"
    save_path = f"{output_dir}/{model_filename}"
    torch.save(trained_model.state_dict(), save_path)
    print(f"Model saved to {save_path}")


if __name__ == "__main__":
    main()
