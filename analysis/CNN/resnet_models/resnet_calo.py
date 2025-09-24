import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """Basic ResNet block with two 3x3 convolutions"""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = F.relu(out)

        return out


class Bottleneck(nn.Module):
    """Bottleneck ResNet block with 1x1, 3x3, 1x1 convolutions"""
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = F.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = F.relu(out)

        return out


class ResNetCalorimeter(nn.Module):
    """
    ResNet for Calorimeter Data (ALP vs Photon Classification + Mass Regression)
    
    Adapted for 3-layer calorimeter data (3, 64, 64) input
    Supports multitask learning with classification and mass regression heads
    """

    def __init__(self, block, layers, input_channels=3, num_classes=1):
        super(ResNetCalorimeter, self).__init__()
        self.in_channels = 64
        
        # Initial convolution - adapted for calorimeter data
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # ResNet layers
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Shared feature extractor
        self.shared_fc = nn.Sequential(
            nn.Linear(512 * block.expansion, 256),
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
        
        # Initialize weights
        self._initialize_weights()
        
        print(f"ResNet Calorimeter model initialized")
        print(f"  Architecture: {len(layers)} layers with {layers} blocks each")
        print(f"  Block type: {block.__name__}")
        print(f"  Input channels: {input_channels}")

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion, 
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Handle sparse tensor input - convert to dense if needed
        if hasattr(x, 'dense'):
            x = x.dense()  # Convert SpConv tensor to dense
        
        # Initial convolution
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.maxpool(x)
        
        # ResNet blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Global average pooling
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        # Shared features
        shared_features = self.shared_fc(x)
        
        # Dual heads for multitask learning
        classification_output = self.classification_head(shared_features)
        mass_output = self.mass_regression_head(shared_features)
        
        return classification_output, mass_output


# Model factory functions
def resnet18_calo(**kwargs):
    """ResNet-18 for calorimeter data"""
    return ResNetCalorimeter(BasicBlock, [2, 2, 2, 2], **kwargs)


def resnet34_calo(**kwargs):
    """ResNet-34 for calorimeter data"""
    return ResNetCalorimeter(BasicBlock, [3, 4, 6, 3], **kwargs)


def resnet50_calo(**kwargs):
    """ResNet-50 for calorimeter data"""
    return ResNetCalorimeter(Bottleneck, [3, 4, 6, 3], **kwargs)


def resnet101_calo(**kwargs):
    """ResNet-101 for calorimeter data"""
    return ResNetCalorimeter(Bottleneck, [3, 4, 23, 3], **kwargs)


def resnet152_calo(**kwargs):
    """ResNet-152 for calorimeter data"""
    return ResNetCalorimeter(Bottleneck, [3, 8, 36, 3], **kwargs)


if __name__ == "__main__":
    # Test the models
    print("Testing ResNet models...")
    
    # Create test input (batch_size=4, channels=3, height=64, width=64)
    test_input = torch.randn(4, 3, 64, 64)
    
    models_to_test = [
        ("ResNet-18", resnet18_calo),
        ("ResNet-34", resnet34_calo),
        ("ResNet-50", resnet50_calo),
    ]
    
    for name, model_fn in models_to_test:
        print(f"\n{name}:")
        model = model_fn()
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Test forward pass
        model.eval()
        with torch.no_grad():
            class_out, mass_out = model(test_input)
            
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Output shapes: Classification {class_out.shape}, Mass {mass_out.shape}")
