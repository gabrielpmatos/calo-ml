import json
import matplotlib.pyplot as plt

# Initialize lists to store data
epochs = []
train_loss = []
val_loss = []
train_accuracy = []
val_accuracy = []

run_name = "photon_jets_gnn_optimal_20250310-T104932"
# Change the file name if needed
filename = f"logs/{run_name}/performance_metric.json"

# Read and parse the file
with open(filename, "r") as file:
    for line in file:
        record = json.loads(line)
        epochs.append(record["epoch"])
        train_loss.append(float(record["train_loss"]))
        val_loss.append(float(record["val_loss"]))
        train_accuracy.append(float(record["train_accuracy"]))
        val_accuracy.append(float(record["val_accuracy"]))

# Plot 1: Train and Validation Loss vs. Epoch
plt.figure(figsize=(10, 5))
plt.plot(epochs, train_loss, label="Train Loss")
plt.plot(epochs, val_loss, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Train and Validation Loss vs. Epoch")
plt.legend()
plt.grid(True)

# Plot 2: Train and Validation Accuracy vs. Epoch
plt.figure(figsize=(10, 5))
plt.plot(epochs, train_accuracy, label="Train Accuracy")
plt.plot(epochs, val_accuracy, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Train and Validation Accuracy vs. Epoch")
plt.legend()
plt.grid(True)

# Display the plots
plt.show()
