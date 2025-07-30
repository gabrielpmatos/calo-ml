import numpy as np
import matplotlib.pyplot as plt
import h5py
from matplotlib import cm
from sklearn.metrics import roc_curve, roc_auc_score, auc
import os
import json

plt.style.use('default')  # Clean style for physics plots
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['legend.fontsize'] = 12

def load_training_history(model_path):
    """Loads loss, accuracy, val_loss, and val_accuracy from the model's training history JSON."""
    
    history_path = f"saved_models/{model_path}/train_history.json"
    
    if not os.path.exists(history_path):
        print(f"Warning: {history_path} not found. Skipping history data.")
        return None
    
    with open(history_path, "r") as f:
        history = json.load(f)
    
    return history

def plot_training_history(model_path, save_path=None):
    """
    Plot training history with loss/val_loss and accuracy/val_accuracy overlays.
    
    Args:
        history: Dictionary with 'loss', 'val_loss', 'accuracy', 'val_accuracy' keys
        save_path: Optional path to save the plots
    """
    history = load_training_history(model_path)

    if history is None:
        print("No history data to plot.")
        return
    
    epochs = range(1, len(history['loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot loss
    ax1.plot(epochs, history['loss'], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot accuracy
    ax2.plot(epochs, history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.savefig(f"training_history_{model_path}.png", dpi=300, bbox_inches='tight')

def plot_score_by_mass(h5_file_path, dataset='test', masses=[0., 0.1, 0.2, 0.5, 1.0, 1.5, 2, 2.5], plot_dir='plots', bins=50):
    """
    Plot PFN score distributions for different mass bins.
    
    Args:
        h5_file_path: Path to the HDF5 file (e.g., 'preds.h5')
        dataset: Which dataset to use ('TEST', 'VAL', or 'TRAIN')
        masses: List of mass bin edges
        save_path: Optional path to save the plot
    """
    
    with h5py.File(h5_file_path, 'r') as f:
        truth = f[dataset]['truth'][:]
        pred = f[dataset]['predictions'][:]
        mass = f[dataset]['masses'][:]
    
    plt.figure(figsize=(10, 8))
    
    # Define colors for different mass bins
    colors = cm.Blues(np.linspace(0, 1, len(masses))[1:])
    
    bkg_pred = pred[truth == 0]
    plt.hist(bkg_pred, color='red', label=f'Photons (N={len(bkg_pred)})', histtype='step', bins=bins, density=True)
    for i in range(len(masses)-1):
        mass_min = masses[i]
        mass_max = masses[i+1]
        
        # Create mask for this mass bin
        mask = (mass >= mass_min) & (mass < mass_max) & (truth == 1)
        
        if np.sum(mask) == 0:
            print(f"Warning: No events in mass bin [{mass_min}, {mass_max})")
            continue
        
        pred_bin = pred[mask]
        plt.hist(pred_bin, color=colors[i], histtype='step', density=True,
                label=f'{mass_min}-{mass_max} GeV Alps (N={len(pred_bin)})', bins=bins, alpha=0.7)
    
    plt.yscale('log')
    plt.xlim([0.0, 1.0])
    plt.xlabel('PFN Score')
    plt.ylabel('Density')
    plt.title(f'PFN Score Distribution ({dataset} Dataset)')
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)
    
    plt.savefig(f"{plot_dir}/score_by_mass_{dataset}.png", dpi=300, bbox_inches='tight')


def print_bkg_rej(signal_eff, fpr, tpr):
    """
    Print background rejection at given signal efficiency.
    Matches the function used in your GNN code.
    """
    # Find the index closest to desired signal efficiency
    idx = np.argmin(np.abs(tpr - signal_eff))
    background_rej = 1.0 / fpr[idx] if fpr[idx] > 0 else float('inf')
    print(f"  Signal eff = {signal_eff:.2f}, Background rejection = {background_rej:.1f}")

def plot_roc_by_mass(h5_file_path, dataset='test', masses=[0., 0.1, 0.2, 0.5, 1.0, 1.5, 2, 2.5], plot_dir='plots'):
    """
    Plot overlaid ROC curves for different mass bins.
    
    Args:
        h5_file_path: Path to the HDF5 file (e.g., 'preds.h5')
        dataset: Which dataset to use ('TEST', 'VAL', or 'TRAIN')
        masses: List of mass bin edges
        save_path: Optional path to save the plot
    """
    
    with h5py.File(h5_file_path, 'r') as f:
        truth = f[dataset]['truth'][:]
        pred = f[dataset]['predictions'][:]
        mass = f[dataset]['masses'][:]
    
    plt.figure(figsize=(10, 8))
    
    # Define colors for different mass bins
    colors = cm.Blues(np.linspace(0, 1, len(masses))[1:])
    
    for i in range(len(masses)-1):
        mass_min = masses[i]
        mass_max = masses[i+1]
        
        # Create mask for this mass bin
        mask = ((mass >= mass_min) & (mass < mass_max)) | (truth == 0)
        
        if np.sum(mask) == 0:
            print(f"Warning: No events in mass bin [{mass_min}, {mass_max})")
            continue
        
        # Get truth and predictions for this mass bin
        truth_bin = truth[mask]
        pred_bin = pred[mask]
        
        # Calculate ROC curve
        fpr, tpr, _ = roc_curve(truth_bin, pred_bin)
        roc_auc = auc(fpr, tpr)
        
        # Plot ROC curve
        plt.plot(fpr, tpr, color=colors[i], linewidth=2, 
                label=f'{mass_min}-{mass_max} GeV Alps (AUC = {roc_auc:.3f})')
 
    # Plot diagonal line (random classifier)
    plt.plot([0, 1], [0, 1], 'r--', linewidth=2)
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curves by Mass Bins ({dataset} Dataset)')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    plt.savefig(f"{plot_dir}/roc_by_mass_{dataset}.png", dpi=300, bbox_inches='tight')


# Example usage:
if __name__ == "__main__":

    plot_roc_by_mass('preds.h5', dataset='test')
    plot_score_by_mass('preds.h5', dataset='test')