import argparse
import os
import numpy as np
import utils
from model import DNN
import torch 
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm

def train(X_train, Y_train, X_val, Y_val): 
    # Model parameters
    layers = [32, 32, 32]
    n_inputs = 12
    loss_func = F.binary_cross_entropy
    device = "cpu"
    model = DNN(layers=layers, n_inputs=n_inputs).to(device)

    # Training parameters
    n_epochs = 50
    batch_size = 5000
    learning_rate = 1e-3
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Saving training parameters
    epochs = []
    losses, losses_val = [], []

    train_dataset = utils.inputs_to_dataloader(X_train, Y_train, batch_size=batch_size)
    val_dataset = utils.inputs_to_dataloader(X_val, Y_val, batch_size=len(Y_val))

    for epoch in tqdm(range(n_epochs), ascii=' >='):
        losses_batch_per_e = []
        model.train()

        for batch_idx, data in enumerate(train_dataset):
            batch_inputs, batch_labels = data
            batch_inputs, batch_labels = batch_inputs.to(device), batch_labels.to(device)

            # (Re)set gradients of all model parameters to zero.
            optimizer.zero_grad()

            # Calculate the predicted outputs of this batch
            batch_outputs = model(batch_inputs)

            # Calculate the loss
            loss = loss_func(batch_outputs, batch_labels.unsqueeze(1))

            # Save the loss
            losses_batch_per_e.append(loss.detach().cpu().numpy())
            mean_loss = np.mean(losses_batch_per_e)

            # Perform backpropagation.
            loss.backward()

            # Update the model parameters based on the gradients calculated during backpropagation.
            optimizer.step()

        epochs.append(epoch)
        losses.append(mean_loss)

        # Validation

        # No backpropagation, make it faster.
        with torch.no_grad():
            # set the mode to eval
            model.eval()
            val_losses_batch_per_e = []

            for batch_idx, data in enumerate(val_dataset):
                batch_inputs, batch_labels = data
                batch_inputs, batch_labels = batch_inputs.to(device), batch_labels.to(device)

                batch_outputs = model(batch_inputs)
                val_loss = loss_func(batch_outputs, batch_labels.unsqueeze(1))
                val_losses_batch_per_e.append(val_loss.detach().cpu().numpy())

            mean_val_loss = np.mean(val_losses_batch_per_e)
            losses_val.append(mean_val_loss)

    return (epochs, losses, losses_val), model
    
def process_data(signal_path, background_path):
    """
    X, Y, _ = utils.load_shower_shapes(
        signal_path, 
        background_path, 
        exclude_columns=["particle_e", "daughter_dR", "particle_mass"]
    )
    """

    _, _, X, Y, _ = utils.load_mass_split_shower_shapes(
        signal_path, 
        background_path, 
        exclude_columns=["particle_e", "daughter_dR", "particle_mass"]
    )

    X_train, Y_train, _, _, X_val, Y_val = utils.train_test_val_split(X, Y)

    X_train, scaler = utils.apply_scaling(X_train, do_fit=True)
    X_val, _ = utils.apply_scaling(X_val, scaler=scaler, do_fit=False)

    return X_train, Y_train, X_val, Y_val, scaler

def save_model(model, scaler, arch_dir="./", model_name="dnn"):
    utils.save_scaler(scaler, arch_dir, model_name)


def main():
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--signal", type=str, help="Input signal SSV file in (file_path):(ttree_name) format.")
    parser.add_argument("-b", "--background", type=str, help="Input background SSV file in (file_path):(ttree_name) format.")
    parser.add_argument("-m", "--model_name", type=str, default="dnn", help="Name of model to save training.")
    parser.add_argument("-a", "--arch_dir", type=str, default="./", help="Directory to save output.")
 
    options = parser.parse_args()

    signal_path = options.signal
    background_path = options.background
    model_name = options.model_name
    arch_dir = options.arch_dir

    X_train, Y_train, X_val, Y_val, scaler = process_data(signal_path, background_path) 
    results, trained_model = train(X_train, Y_train, X_val, Y_val)

    if not os.path.exists(arch_dir):
        os.makedirs(arch_dir)

    utils.save_scaler(scaler, arch_dir, model_name)
    utils.save_model(trained_model, arch_dir, model_name)
    utils.save_training_results(*results, arch_dir, model_name)

if __name__ == "__main__":
    main()
