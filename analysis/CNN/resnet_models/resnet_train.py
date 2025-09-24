#!/usr/bin/env python3
"""
ResNet training script for calorimeter data
Cross-training comparison with SpConv models
"""

import argparse
import os
import sys
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add parent directory to path for imports
sys.path.append('..')

from resnet_calo import resnet18_calo, resnet34_calo, resnet50_calo
from resnet_dataset import create_dense_dataloader

# Import existing data utilities
try:
    from core.data_utils import create_datasets
    from core.training import train_model  # Will need adaptation
    from spCNN.spConvDataset import spConvDataset
except ImportError as e:
    print(f"Warning: Could not import core modules: {e}")
    print("Make sure to run from parent directory or adjust Python path")


def create_resnet_model(model_name, input_channels=3):
    """Create ResNet model by name"""
    models = {
        'resnet18': resnet18_calo,
        'resnet34': resnet34_calo, 
        'resnet50': resnet50_calo,
    }
    
    if model_name.lower() not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
    
    return models[model_name.lower()](input_channels=input_channels)


def train_resnet_model(model, train_loader, val_loader, epochs=20, learning_rate=0.001,
                      alpha=1.0, beta=0.3, device='cuda', output_dir='resnet_output'):
    """
    Train ResNet model with multitask learning
    Adapted from core.training.train_model
    """
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Optimizer and criterion
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    classification_criterion = nn.BCEWithLogitsLoss()
    mass_criterion = nn.MSELoss()
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)
    
    # Training history
    history = {
        'train_loss': [], 'val_loss': [], 
        'train_acc': [], 'val_acc': [],
        'lr': []
    }
    
    os.makedirs(output_dir, exist_ok=True)
    best_val_loss = float('inf')
    
    print(f"Training ResNet on {device} for {epochs} epochs")
    print(f"Loss weights: α={alpha} (classification), β={beta} (mass regression)")
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_data in train_loader:
            if len(batch_data) == 3:  # Multitask
                data, targets, masses = batch_data
                data = data.to(device)
                targets = targets.to(device).float().view(-1, 1)
                masses = masses.to(device).float().view(-1, 1)
                has_mass = True
            else:  # Single task
                data, targets = batch_data
                data = data.to(device)
                targets = targets.to(device).float().view(-1, 1)
                masses = None
                has_mass = False
            
            optimizer.zero_grad()
            
            # Forward pass
            class_outputs, mass_outputs = model(data)
            
            # Classification loss
            class_loss = classification_criterion(class_outputs, targets)
            
            # Mass regression loss (only for ALPs)
            total_loss = alpha * class_loss
            if has_mass and beta > 0:
                alp_mask = (targets == 1).squeeze()
                if alp_mask.sum() > 0:
                    mass_loss = mass_criterion(mass_outputs[alp_mask], masses[alp_mask])
                    total_loss += beta * mass_loss
            
            # Backward pass
            total_loss.backward()
            optimizer.step()
            
            train_loss += total_loss.item()
            
            # Calculate accuracy
            predictions = torch.sigmoid(class_outputs) > 0.5
            train_correct += (predictions == targets).sum().item()
            train_total += targets.size(0)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch_data in val_loader:
                if len(batch_data) == 3:  # Multitask
                    data, targets, masses = batch_data
                    data = data.to(device)
                    targets = targets.to(device).float().view(-1, 1)
                    masses = masses.to(device).float().view(-1, 1)
                    has_mass = True
                else:  # Single task
                    data, targets = batch_data
                    data = data.to(device)
                    targets = targets.to(device).float().view(-1, 1)
                    masses = None
                    has_mass = False
                
                class_outputs, mass_outputs = model(data)
                
                # Classification loss
                class_loss = classification_criterion(class_outputs, targets)
                
                # Total loss
                total_loss = alpha * class_loss
                if has_mass and beta > 0:
                    alp_mask = (targets == 1).squeeze()
                    if alp_mask.sum() > 0:
                        mass_loss = mass_criterion(mass_outputs[alp_mask], masses[alp_mask])
                        total_loss += beta * mass_loss
                
                val_loss += total_loss.item()
                
                # Calculate accuracy
                predictions = torch.sigmoid(class_outputs) > 0.5
                val_correct += (predictions == targets).sum().item()
                val_total += targets.size(0)
        
        # Calculate averages
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        train_acc = 100.0 * train_correct / train_total
        val_acc = 100.0 * val_correct / val_total
        current_lr = optimizer.param_groups[0]['lr']
        
        # Update history
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)
        
        # Update scheduler
        scheduler.step(avg_val_loss)
        
        print(f"Epoch {epoch+1:2d}/{epochs}: "
              f"Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, "
              f"Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%, LR: {current_lr:.6f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val_loss,
                'history': history
            }, os.path.join(output_dir, 'best_model.pth'))
    
    return model, history


def main():
    parser = argparse.ArgumentParser(description='Train ResNet for calorimeter data')
    parser.add_argument('--model', type=str, default='resnet18', 
                       choices=['resnet18', 'resnet34', 'resnet50'],
                       help='ResNet architecture to use')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--alpha', type=float, default=1.0, help='Classification loss weight')
    parser.add_argument('--beta', type=float, default=0.5, help='Mass regression loss weight')
    parser.add_argument('--dataset', type=str, default='rawCords', help='Dataset to use')
    parser.add_argument('--job-id', type=str, default='resnet_test', help='Job identifier')
    
    args = parser.parse_args()
    
    print(f"Training ResNet model: {args.model}")
    print(f"Configuration: epochs={args.epochs}, batch_size={args.batch_size}, "
          f"lr={args.learning_rate}, α={args.alpha}, β={args.beta}")
    
    # Create output directory
    output_dir = f"../results/ResNet_{args.model}_{args.job_id}"
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Load datasets (using existing data loading)
        print("Loading datasets...")
        train_dataset, val_dataset, test_dataset = create_datasets(args.dataset)
        
        # Convert to dense format for ResNet
        train_loader = create_dense_dataloader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = create_dense_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False)
        test_loader = create_dense_dataloader(test_dataset, batch_size=args.batch_size, shuffle=False)
        
        print(f"Dataset loaded: {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test")
        
        # Create model
        model = create_resnet_model(args.model, input_channels=3)
        
        # Train model
        trained_model, history = train_resnet_model(
            model, train_loader, val_loader, 
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            alpha=args.alpha,
            beta=args.beta,
            output_dir=output_dir
        )
        
        # Evaluate on test set
        print("Evaluating on test set...")
        # TODO: Add test evaluation similar to existing evaluation code
        
        # Save results
        results = {
            'job_id': args.job_id,
            'model': args.model,
            'hyperparameters': {
                'learning_rate': args.learning_rate,
                'batch_size': args.batch_size,
                'alpha': args.alpha,
                'beta': args.beta,
                'epochs': args.epochs
            },
            'final_results': {
                # TODO: Add test metrics
                'epochs_trained': args.epochs
            },
            'training_history': history
        }
        
        with open(os.path.join(output_dir, 'sweep_results.json'), 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Training completed! Results saved to {output_dir}")
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
