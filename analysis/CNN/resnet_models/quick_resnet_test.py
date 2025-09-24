#!/usr/bin/env python3
"""
Quick ResNet test with best hyperparameters from SpConv sweep
"""

import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Add parent directory for imports
sys.path.append('..')

from torchvision_resnet import resnet18_torchvision
try:
    from core.data_utils import create_datasets
    from spCNN.spConvDataset import spConvDataset
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure to run from parent directory or with proper Python path")
    sys.exit(1)


def sparse_to_dense_batch(sparse_batch):
    """Convert sparse batch to dense format for ResNet"""
    if len(sparse_batch) == 3:  # Multitask
        sparse_tensors, targets, masses = sparse_batch
        has_mass = True
    else:  # Single task  
        sparse_tensors, targets = sparse_batch
        masses = None
        has_mass = False
    
    # Convert sparse to dense
    batch_size = len(targets)
    dense_batch = torch.zeros(batch_size, 3, 64, 64)  # (batch, channels, height, width)
    
    for i, sparse_tensor in enumerate(sparse_tensors):
        if hasattr(sparse_tensor, 'dense'):
            dense_batch[i] = sparse_tensor.dense().squeeze(0) if sparse_tensor.dense().dim() == 4 else sparse_tensor.dense()
        else:
            # Fallback: assume it's already dense or convertible
            if isinstance(sparse_tensor, torch.Tensor):
                if sparse_tensor.dim() == 3:  # (C, H, W)
                    dense_batch[i] = sparse_tensor
                elif sparse_tensor.dim() == 2:  # Flattened, need to reshape
                    dense_batch[i] = sparse_tensor.view(3, 64, 64)
    
    if has_mass:
        return dense_batch, targets, masses
    else:
        return dense_batch, targets


def quick_test_resnet():
    """Quick test of ResNet18 with best hyperparameters"""
    print("=== Quick ResNet Test ===")
    print("Using best hyperparameters: LR=0.0005, Beta=0.5, Epochs=5")
    
    # Load datasets
    print("\nLoading datasets...")
    try:
        train_dataset, val_dataset, test_dataset = create_datasets('rawCords')
        print(f"Datasets loaded: {len(train_dataset)} train, {len(val_dataset)} val, {len(test_dataset)} test")
    except Exception as e:
        print(f"Error loading datasets: {e}")
        return
    
    # Create data loaders (smaller batch for quick test)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=lambda x: x)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, collate_fn=lambda x: x)
    
    # Create ResNet model
    print("\nCreating ResNet-18 model...")
    model = resnet18_torchvision(pretrained=True, input_channels=3)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"Model created on device: {device}")
    
    # Setup training
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-5)
    class_criterion = nn.BCEWithLogitsLoss()
    mass_criterion = nn.MSELoss()
    
    alpha, beta = 1.0, 0.5
    epochs = 5
    
    print(f"\nTraining for {epochs} epochs with α={alpha}, β={beta}")
    
    # Quick training loop
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, batch_data in enumerate(train_loader):
            if batch_idx >= 10:  # Only train on first 10 batches for quick test
                break
                
            # Convert sparse to dense
            try:
                dense_data, targets, masses = sparse_to_dense_batch(batch_data)
                dense_data = dense_data.to(device)
                targets = torch.tensor([float(t) for t in targets]).to(device).view(-1, 1)
                masses = torch.tensor([float(m) for m in masses]).to(device).view(-1, 1)
            except Exception as e:
                print(f"Error processing batch {batch_idx}: {e}")
                continue
            
            optimizer.zero_grad()
            
            # Forward pass
            class_out, mass_out = model(dense_data)
            
            # Loss calculation
            class_loss = class_criterion(class_out, targets)
            total_loss = alpha * class_loss
            
            # Mass regression loss (only for ALPs)
            alp_mask = (targets == 1).squeeze()
            if alp_mask.sum() > 0 and beta > 0:
                mass_loss = mass_criterion(mass_out[alp_mask], masses[alp_mask])
                total_loss += beta * mass_loss
            
            total_loss.backward()
            optimizer.step()
            
            train_loss += total_loss.item()
            
            # Accuracy
            with torch.no_grad():
                predictions = torch.sigmoid(class_out) > 0.5
                train_correct += (predictions == targets).sum().item()
                train_total += targets.size(0)
        
        train_acc = 100.0 * train_correct / train_total if train_total > 0 else 0
        avg_train_loss = train_loss / min(10, len(train_loader))
        
        print(f"Epoch {epoch+1}: Loss={avg_train_loss:.4f}, Acc={train_acc:.2f}%")
    
    print("\n=== Quick Test Complete ===")
    print("ResNet-18 successfully trained on calorimeter data!")
    return model


if __name__ == '__main__':
    try:
        model = quick_test_resnet()
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
