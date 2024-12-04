import torch
import torch.nn as nn

class DNN(nn.Module):
    def __init__(self, layers, n_inputs, loss_func, device="cpu"):
        """
        Constructor for a simple DNN model

        Attributes
        ----------
        layers : List[int]
            A list of number of nodes in each layer. For example, layers=[32, 32, 32] represents 3
            layers with 32 nodes in each layer

        n_inputs : int
            Number of input features.

        device : string
            CPU or GPU device to use in training/evaluation. The default is CPU.
        """

        super().__init__()

        # Initialize the layes of the network
        layer_list = []

        # First, define input layer
        nodes = layers[0]
        layer_list.append(nn.Linear(n_inputs, nodes))
        layer_list.append(nn.ReLU())

        n_inputs = nodes

        # Next, add the hidden layers
        for nodes in layers[1:]:
            layer_list.append(nn.Linear(n_inputs, nodes))
            layer_list.append(nn.ReLU())
            n_inputs = nodes

        # Then, add the output layer
        layer_list.append(nn.Linear(n_inputs, 1))
        layer_list.append(nn.Sigmoid())

        # Lastly, stack the layers with the nn.Sequential() function
        self.model_stack = nn.Sequential(*layer_list)

        # Loss function
        self.loss = loss_func

        # Specify the device
        self.device = device

    def forward(self, x):
        return self.model_stack(x)

    def predict(self, x):
        with torch.no_grad():
            self.eval()
            x = torch.tensor(x, device=self.device)
            prediction = self.forward(x).detach().cpu().numpy()

        return prediction