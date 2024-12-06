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
        F_layer_list.append(nn.Linear(phi_layer_list[-1], F_layer_list[0]))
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



    def __init__(self, input_dims, num_classes,
                 Phi_sizes=(100, 100, 128),
                 F_sizes=(100, 100, 100),
                 use_bn=True,
                 for_inference=False,
                 **kwargs):

        super(ParticleFlowNetwork, self).__init__(**kwargs)
        # input bn
        self.input_bn = nn.BatchNorm1d(input_dims) if use_bn else nn.Identity()
        # per-particle functions
        phi_layers = []
        for i in range(len(Phi_sizes)):
            phi_layers.append(nn.Sequential(
                nn.Conv1d(input_dims if i == 0 else Phi_sizes[i - 1], Phi_sizes[i], kernel_size=1),
                nn.BatchNorm1d(Phi_sizes[i]) if use_bn else nn.Identity(),
                nn.ReLU())
            )
        self.phi = nn.Sequential(*phi_layers)
        # global functions
        f_layers = []
        for i in range(len(F_sizes)):
            f_layers.append(nn.Sequential(
                nn.Linear(Phi_sizes[-1] if i == 0 else F_sizes[i - 1], F_sizes[i]),
                nn.ReLU())
            )
        f_layers.append(nn.Linear(F_sizes[-1], num_classes))
        if for_inference:
            f_layers.append(nn.Softmax(dim=1))
        self.fc = nn.Sequential(*f_layers)

    def forward(self, points, features, lorentz_vectors, mask):
        # x: the feature vector initally read from the data structure, in dimension (N, C, P)
        x = self.input_bn(features)
        x = self.phi(x)
        if mask is not None:
            x = x * mask.bool().float()
        x = x.sum(-1)
        return self.fc(x)


def get_model(data_config, **kwargs):
    Phi_sizes = (128, 128, 128)
    F_sizes = (128, 128, 128)
    input_dims = len(data_config.input_dicts['pf_features'])
    num_classes = len(data_config.label_value)
    model = ParticleFlowNetwork(input_dims, num_classes, Phi_sizes=Phi_sizes,
                                F_sizes=F_sizes, use_bn=kwargs.get('use_bn', False))

    model_info = {
        'input_names': list(data_config.input_names),
        'input_shapes': {k: ((1,) + s[1:]) for k, s in data_config.input_shapes.items()},
        'output_names': ['softmax'],
        'dynamic_axes': {**{k: {0: 'N', 2: 'n_' + k.split('_')[0]} for k in data_config.input_names}, **{'softmax': {0: 'N'}}},
    }

    return model, model_info


def get_loss(data_config, **kwargs):
    return torch.nn.CrossEntropyLoss()