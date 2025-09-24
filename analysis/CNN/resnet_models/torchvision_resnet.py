#!/usr/bin/env python3
"""
Torchvision ResNet models adapted for calorimeter data
Uses existing pre-trained ResNet architectures for cross-training comparison
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ResNetCalorimeter(nn.Module):
    """
    Torchvision ResNet adapted for calorimeter data (ALP vs Photon + Mass Regression)
    
    Uses pre-trained ResNet backbone with custom classification and regression heads
    """

    def __init__(self, architecture='resnet18', pretrained=False, input_channels=3):
        super(ResNetCalorimeter, self).__init__()
        
        self.architecture = architecture
        
        # Load torchvision ResNet
        if architecture == 'resnet18':
            self.backbone = models.resnet18(pretrained=pretrained)
        elif architecture == 'resnet34':
            self.backbone = models.resnet34(pretrained=pretrained)
        elif architecture == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
        elif architecture == 'resnet101':
            self.backbone = models.resnet101(pretrained=pretrained)
        elif architecture == 'resnet152':
            self.backbone = models.resnet152(pretrained=pretrained)
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")
        
        # Adapt first conv layer if input_channels != 3
        if input_channels != 3:
            self.backbone.conv1 = nn.Conv2d(
                input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
        
        # Get the number of features from the last layer
        num_features = self.backbone.fc.in_features
        
        # Remove the original fully connected layer
        self.backbone.fc = nn.Identity()
        
        # Shared feature extractor (after backbone)
        self.shared_fc = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        
        # Classification head (ALP vs Photon)
        self.classification_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),  # Binary classification
        )
        
        # Mass regression head
        self.mass_regression_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),  # Mass prediction
        )
        
        print(f"Torchvision {architecture} Calorimeter model initialized")
        print(f"  Pretrained: {pretrained}")
        print(f"  Input channels: {input_channels}")
        print(f"  Backbone features: {num_features}")

    def forward(self, x):
        # Handle sparse tensor input - convert to dense if needed
        if hasattr(x, 'dense'):
            x = x.dense()  # Convert SpConv tensor to dense
        
        # Forward through ResNet backbone (without final FC)
        features = self.backbone(x)
        
        # Shared features
        shared_features = self.shared_fc(features)
        
        # Dual heads for multitask learning
        classification_output = self.classification_head(shared_features)
        mass_output = self.mass_regression_head(shared_features)
        
        return classification_output, mass_output

    def get_model_info(self):
        """Return model architecture information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'architecture': self.architecture,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
        }


# Factory functions for different ResNet architectures
def resnet18_torchvision(pretrained=True, **kwargs):
    """ResNet-18 from torchvision"""
    return ResNetCalorimeter('resnet18', pretrained=pretrained, **kwargs)


def resnet34_torchvision(pretrained=True, **kwargs):
    """ResNet-34 from torchvision"""
    return ResNetCalorimeter('resnet34', pretrained=pretrained, **kwargs)


def resnet50_torchvision(pretrained=True, **kwargs):
    """ResNet-50 from torchvision"""
    return ResNetCalorimeter('resnet50', pretrained=pretrained, **kwargs)


def resnet101_torchvision(pretrained=True, **kwargs):
    """ResNet-101 from torchvision"""
    return ResNetCalorimeter('resnet101', pretrained=pretrained, **kwargs)


def resnet152_torchvision(pretrained=True, **kwargs):
    """ResNet-152 from torchvision"""
    return ResNetCalorimeter('resnet152', pretrained=pretrained, **kwargs)


if __name__ == "__main__":
    print("Testing Torchvision ResNet models...")
    
    # Create test input (batch_size=4, channels=3, height=64, width=64)
    test_input = torch.randn(4, 3, 64, 64)
    
    models_to_test = [
        ("ResNet-18 (pretrained)", lambda: resnet18_torchvision(pretrained=True)),
        ("ResNet-34 (pretrained)", lambda: resnet34_torchvision(pretrained=True)),
        ("ResNet-50 (pretrained)", lambda: resnet50_torchvision(pretrained=True)),
        ("ResNet-18 (scratch)", lambda: resnet18_torchvision(pretrained=False)),
    ]
    
    for name, model_fn in models_to_test:
        print(f"\n{name}:")
        model = model_fn()
        
        # Get model info
        info = model.get_model_info()
        
        # Test forward pass
        model.eval()
        with torch.no_grad():
            class_out, mass_out = model(test_input)
            
        print(f"  Architecture: {info['architecture']}")
        print(f"  Total parameters: {info['total_parameters']:,}")
        print(f"  Trainable parameters: {info['trainable_parameters']:,}")
        print(f"  Output shapes: Classification {class_out.shape}, Mass {mass_out.shape}")
