import os 
import tensorflow as tf
import keras
import re
from sklearn.metrics import roc_curve, auc, roc_auc_score
import utils
import h5py

colors = ["blue", "red", "green", "orange", "purple", "brown", "pink", "gray", "olive", "cyan"]
MODEL_DIR = "saved_models"

def parse_hyperparameters(s):
    pattern = r"(REPROCESSED|PROCESSED|LATEST)?_?depth(\d+)_width(\d+)_epochs(\d+)_lr([\d\.]+)_bs(\d+)_RLRpat(\d+)_ESpat(\d+)_RLRfact([\d\.]+)"
    match = re.search(pattern, s)
    
    if match:
        return {
            "flag": match.group(1) if match.group(1) else "UNKNOWN",
            "depth": int(match.group(2)),
            "width": int(match.group(3)),
            "epochs": int(match.group(4)),
            "lr": float(match.group(5)),
            "bs": int(match.group(6)),
            "RLRpat": int(match.group(7)),
            "ESpat": int(match.group(8)),
            "RLRfact": float(match.group(9)),
        }
    else:
        return None

def make_preds(model_path, train_path, val_path, test_path, out_path="preds.h5"):

    print(f"Processing model: {model_path}")
    
    # Load model
    model = keras.saving.load_model(f"saved_models/{model_path}/model.keras")
    
    # Load masses
    print("Loading masses...")
    masses = {
        "train": utils.load_mass(train_path),
        "val": utils.load_mass(val_path),
        "test": utils.load_mass(test_path),
    }
    
    # Load processed data for making predictions
    print("Loading processed data for predictions...")
    samples = dict(zip(
        ["X_train", "Y_train", "X_val", "Y_val", "X_test", "Y_test", "scaler_e", "scaler_x", "scaler_y"],
        utils.process_data(train_path, val_path, test_path)
    ))
    print(f"size of x_train: {samples['X_train'].shape}, size of y_train: {samples['Y_train'].shape}")
    
    # Make predictions
    print("Making predictions...")
    preds = {
        "train": tf.nn.softmax(model.predict(samples["X_train"])).numpy()[:, 1],
        "val": tf.nn.softmax(model.predict(samples["X_val"])).numpy()[:, 1],
        "test": tf.nn.softmax(model.predict(samples["X_test"])).numpy()[:, 1],
    }


    with h5py.File(out_path, 'w') as f:
        for dataset in ['train', 'val', 'test']:
            group = f.create_group(dataset)
            group.create_dataset('predictions', data=preds[dataset])
            group.create_dataset('masses', data=masses[dataset])
            group.create_dataset('truth', data=samples[f"Y_{dataset}"][:, 1])
    return

### Configure GPUs ###
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(f"GPU setup error: {e}")

# File paths
train_path = "/nevis/katya01/data/users/mbressan/calo-ml/samples/hdf5/calo_ml_LATEST_TRAIN.h5"
val_path = "/nevis/katya01/data/users/mbressan/calo-ml/samples/hdf5/calo_ml_LATEST_VAL.h5"
test_path = "/nevis/katya01/data/users/mbressan/calo-ml/samples/hdf5/calo_ml_LATEST_TEST.h5"

model_path = "LATEST_depth6_width128_epochs100_lr0.0002_bs256_RLRpat3_ESpat5_RLRfact0.5"

# Process models and add predictions to original files
make_preds(model_path, train_path, val_path, test_path, "preds.h5")
