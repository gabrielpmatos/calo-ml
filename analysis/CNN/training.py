import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from processing import process_calorimeter_data, CalorimeterCNN, train_model
from pathlib import Path
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from preprocess import _zip_events


# 1. Load and process data
print("shoop")
pi0_path = Path("/eos/user/a/azamer/calo-ml/analysis/CNN/data/pi0_60_GeV_ssv_10k.root")
print(pi0_path)
print("shoop")
pi0_cells, _, _, _ = _zip_events(pi0_path, "physics")
gamma_path = Path("/eos/user/a/azamer/calo-ml/analysis/CNN/data/gamma_60_GeV_ssv_10k.root")
gamma_cells, _, _, _ = _zip_events(gamma_path, "physics")

# 2. Process data
print("Processing pi0 data...")
pi0_processed = process_calorimeter_data(pi0_cells)
print("Processing gamma data...")
gamma_processed = process_calorimeter_data(gamma_cells)

# 3. Create labels
pi0_labels = torch.ones(len(pi0_processed))
gamma_labels = torch.zeros(len(gamma_processed))

# 4. Combine datasets
X = torch.cat([pi0_processed, gamma_processed], dim=0)
y = torch.cat([pi0_labels, gamma_labels], dim=0)

# 5. Normalize the input features
X = (X - X.mean()) / X.std()
# I can change up the normalization funciton
# O.H.E highest number then scale, using ti for the DNN
#


# 6. Split data - make sure splits are balanced
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# 7. Create datasets with smaller batch size
batch_size = 8  # Reduced batch size
train_dataset = TensorDataset(X_train, y_train.unsqueeze(1))
val_dataset = TensorDataset(X_val, y_val.unsqueeze(1))
test_dataset = TensorDataset(X_test, y_test.unsqueeze(1))

# 8. Create data loaders with drop_last=True to ensure consistent batch sizes
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, drop_last=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, drop_last=True)

# 9. Create and train model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CalorimeterCNN().to(device)

# 10. Train model
print("trying to train again")
trained_model = train_model(model, train_loader, val_loader, n_epochs=10, device=device)
# Data preparation
batch_size = 32  # We can use larger batch size now
train_dataset = TensorDataset(X_train, y_train.unsqueeze(1))
val_dataset = TensorDataset(X_val, y_val.unsqueeze(1))
test_dataset = TensorDataset(X_test, y_test.unsqueeze(1))

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

# Initialize and train model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CalorimeterCNN().to(device)

# Train
trained_model = train_model(model, train_loader, val_loader, n_epochs=10, device=device)
# Data preparation
batch_size = 32  # We can use larger batch size now
train_dataset = TensorDataset(X_train, y_train.unsqueeze(1))
val_dataset = TensorDataset(X_val, y_val.unsqueeze(1))
test_dataset = TensorDataset(X_test, y_test.unsqueeze(1))

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

# Initialize and train model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CalorimeterCNN().to(device)

# Train
trained_model = train_model(model, train_loader, val_loader, n_epochs=10, device=device)
trained_model.save("calorimeter_cnn.pt")
