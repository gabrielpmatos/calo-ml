import argparse
import os
import numpy as np
import utils
from model import DNN
import torch 
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm
import yaml
import typer

def train(X_train, Y_train, X_val, Y_val, config): 
    # Model parameters
    layers = config["model"]["layers"]
    n_inputs = config["data"]["n_inputs"]
    loss_func = F.binary_cross_entropy
    device = config["trainer"]["accelerator"]
    model = DNN(layers=layers, n_inputs=n_inputs).to(device)

    # Training parameters
    n_epochs = config["trainer"]["n_epochs"]
    batch_size = config["data"]["batch_size"]
    learning_rate = float(config["trainer"]["learning_rate"])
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
    
def process_data(config):
    X_train, Y_train, jet_vars, scaler = utils.load_data(config, "train")
    X_val, Y_val, jet_vars, scaler = utils.load_data(config, "val", scaler=scaler)

    return X_train, Y_train, X_val, Y_val, scaler


def main(config_file):

    with open(config_file, "r") as file:
        config = yaml.safe_load(file)

    model_name = config["model"]["name"]
    arch_dir = config["archive_dir"]
    print("I am processing data")
    X_train, Y_train, X_val, Y_val, scaler = process_data(config) 
    utils.save_scaler(scaler, arch_dir, model_name)
    print("I am training the model")
    results, trained_model = train(X_train, Y_train, X_val, Y_val, config)
    print("I am saving the model")

    if not os.path.exists(arch_dir):
        os.makedirs(arch_dir)

    utils.save_model(trained_model, arch_dir, model_name)
    utils.save_training_results(*results, arch_dir, model_name)


if __name__ == "__main__":
    #main("photon_jets_dnn_cc.yaml")
    typer.run(main)
