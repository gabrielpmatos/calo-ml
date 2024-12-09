import torch
import torch.nn as nn


class ParticleFlowNetwork(nn.Module):
    """Parameters
    ----------
    input_dims : int
        Input feature dimensions.
    num_classes : int
        Number of output classes.
    layer_params : list
        List of the feature size for each layer.
    """

    def __init__(self, n_inputs, num_classes, phi_layers, F_layers, **kwargs):
        super().__init__(**kwargs)

        phi_layer_list = []
        F_layer_list = []

        # Input layer
        phi_layer_list.append(nn.Conv1d(n_inputs, phi_layers[0], kernel_size=1))
        phi_layer_list.append(nn.ReLU())

        # Phi layers
        for i in range(len(phi_layers[:-1])):
            phi_layer_list.append(nn.Conv1d(phi_layers[i], phi_layers[i+1], kernel_size=1))
            phi_layer_list.append(nn.ReLU())

        # Transition from phi to F
        F_layer_list.append(nn.Linear(phi_layers[-1], F_layers[0]))
        F_layer_list.append(nn.ReLU())

        # F layers
        for i in range(len(F_layers[:-1])):
            F_layer_list.append(nn.Linear(F_layers[i], F_layers[i+1]))
            F_layer_list.append(nn.ReLU()) 

        # Output layer
        F_layer_list.append(nn.Linear(F_layers[-1], num_classes))

        self.phi = nn.Sequential(*phi_layer_list)
        self.F = nn.Sequential(*F_layer_list)

    def forward(self, x):
        # Pass through encoder phi_i functions
        x = self.phi(x)

        # NOTE: mask?

        # Sum the phi_i to get \mathcal{O}_i
        x = x.sum(-1)

        # Pass through F classifier and return
        return self.F(x)