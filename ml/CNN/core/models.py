"""
Model factory for creating CNN models based on architecture name.
Supports MSAL, MS3L, SSAL, SS3L, SpConv_SS3L, and SpConv_SS3L_3D architectures.
"""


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
    elif model_name.startswith("ResNet"):
        from resnet_addon import TorchvisionResNet
        arch = model_name.lower().replace("resnet", "resnet")
        return TorchvisionResNet(architecture=arch, pretrained=True)

    elif model_name == "SpConv_SS3L_3D":  # NEW 3D MODEL
        from spCNN.SS3L_3D import CalorimeterCNN as CalorimeterCNN_3D

        return CalorimeterCNN_3D(input_shape=input_shape)
    else:
        raise ValueError(f"Unknown model: {model_name}")
