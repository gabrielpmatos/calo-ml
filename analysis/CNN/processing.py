import awkward as ak
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


# def process_calorimeter_data(cells, bin_size=72):
#     """
#     Process calorimeter cell data into a regular grid

#     Args:
#         cells: awkward array of cells with x, y, e, l fields
#         bin_size: size of bins for x and y coordinates
#     """
#     # Get coordinate ranges
#     x_coords = ak.flatten(cells.x)
#     y_coords = ak.flatten(cells.y)

#     # grid dims
#     x_min, x_max = np.min(x_coords), np.max(x_coords)
#     y_min, y_max = np.min(y_coords), np.max(y_coords)

#     # x,y binning
#     x_bins = np.arange(x_min, x_max + bin_size, bin_size)
#     y_bins = np.arange(y_min, y_max + bin_size, bin_size)

#     #  output tensor (6 layers, x bins, y bins)
#     n_events = len(cells)
#     grid_shape = (n_events, 6, len(x_bins) - 1, len(y_bins) - 1)
#     energy_grid = np.zeros(grid_shape)

#     # Process each event

#     # FUTURE AZAL: This needs to be parallelized,
#     # right now I just move through the entire energy grid 2d
#     # and add the energy of the cell to the corresponding bin
#     print("Processing cells")
#     for i in range(n_events):
#         event_cells = cells[i]
#         for j in range(len(event_cells)):
#             cell = event_cells[j]

#             x_idx = np.digitize(cell.x, x_bins) - 1
#             y_idx = np.digitize(cell.y, y_bins) - 1
#             layer = cell.l - 1
#             # 0 based index

#             if 0 <= x_idx < len(x_bins) - 1 and 0 <= y_idx < len(y_bins) - 1 and 0 <= layer < 6:
#                 energy_grid[i, layer, x_idx, y_idx] += cell.e
#     print("Done processing cells")
#     return torch.FloatTensor(energy_grid)


def process_calorimeter_data(cells, bin_size=72):
    """
    Process calorimeter cell data into a regular grid with fixed spatial dimensions (64x64)
    to maintain compatibility with the model architecture.
    """
    # Get coordinate ranges
    x_flat = ak.flatten(cells.x)
    y_flat = ak.flatten(cells.y)
    x_min, x_max = np.min(x_flat), np.max(x_flat)
    y_min, y_max = np.min(y_flat), np.max(y_flat)

    # Calculate required range for 64 bins (64 * bin_size)
    x_range = x_max - x_min
    y_range = y_max - y_min

    # Adjust ranges to ensure exact 64 bins
    x_adj = ((x_range // (64 * bin_size)) + 1) * (64 * bin_size)
    y_adj = ((y_range // (64 * bin_size)) + 1) * (64 * bin_size)
    x_max = x_min + x_adj
    y_max = y_min + y_adj

    # Create bins with fixed 64 spatial divisions
    x_bins = np.linspace(x_min, x_max, 65)  # 64 bins
    y_bins = np.linspace(y_min, y_max, 65)

    # Calculate indices
    event_indices = ak.local_index(cells)
    cell_counts = ak.num(cells.x)

    x_idx = ak.unflatten(np.digitize(ak.flatten(cells.x), x_bins) - 1, cell_counts)
    y_idx = ak.unflatten(np.digitize(ak.flatten(cells.y), y_bins) - 1, cell_counts)
    layer_idx = cells.l - 1

    # Validity mask (0 <= indices < 64)
    valid_mask = (x_idx >= 0) & (x_idx < 64) & (y_idx >= 0) & (y_idx < 64) & (layer_idx >= 0) & (layer_idx < 6)

    # Filter valid cells
    valid = (
        event_indices[valid_mask],
        layer_idx[valid_mask],
        x_idx[valid_mask],
        y_idx[valid_mask],
        cells.e[valid_mask],
    )

    # Convert to numpy arrays
    event_np = ak.to_numpy(ak.flatten(valid[0]))
    layer_np = ak.to_numpy(ak.flatten(valid[1]))
    x_np = ak.to_numpy(ak.flatten(valid[2]))
    y_np = ak.to_numpy(ak.flatten(valid[3]))
    e_np = ak.to_numpy(ak.flatten(valid[4]))

    # Initialize fixed-size grid (64x64 spatial dimensions)
    grid_shape = (len(cells), 6, 64, 64)
    energy_grid = np.zeros(grid_shape, dtype=np.float32)

    # Accumulate energies
    np.add.at(energy_grid, (event_np.astype(int), layer_np.astype(int), x_np.astype(int), y_np.astype(int)), e_np)

    return torch.FloatTensor(energy_grid)


class CalorimeterCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # 6 input channels (one per layer)
        self.conv1 = nn.Conv2d(6, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        # Pooling layers
        self.pool = nn.MaxPool2d(2)

        # Calculate size after convolutions and pooling
        self.fc1_size = 128 * 8 * 8

        # Fully connected layers
        self.fc1 = nn.Linear(self.fc1_size, 512)
        self.fc2 = nn.Linear(512, 1)
        # Binary classification

        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # Convolutional layers
        x = F.relu(self.conv1(x))
        x = self.pool(x)

        x = F.relu(self.conv2(x))
        x = self.pool(x)

        x = F.relu(self.conv3(x))
        x = self.pool(x)

        # Flatten
        x = x.view(-1, self.fc1_size)

        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc2(x))

        return x


def train_model(model, train_loader, val_loader, n_epochs=10, device="cuda"):
    """
    Train the CNN model
    returns the generated model, in the pytorch model format
    # TODO: Improve this comment to be more descriptive
    """
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters())

    model = model.to(device)

    for epoch in range(n_epochs):
        model.train()
        train_loss = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0
        correct = 0

        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                val_loss += criterion(output, target).item()
                pred = output.round()
                correct += pred.eq(target.view_as(pred)).sum().item()

        print(f"Epoch: {epoch}")
        print(f"Training loss: {train_loss/len(train_loader)}")
        print(f"Validation loss: {val_loss/len(val_loader)}")
        print(f"Validation accuracy: {100.*correct/len(val_loader.dataset)}%\n")

    return model
