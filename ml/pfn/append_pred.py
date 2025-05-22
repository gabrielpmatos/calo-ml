import h5py
import numpy as np
import tensorflow as tf
from utils import load_cells, apply_scaling, load_scaler
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Force CPU usage


def add_predictions_to_hdf5(test_file_path, model_path, output_file_path, scalers_path):
    """
    Load a trained PFN model, make predictions on test data, and save to new HDF5 file
    with predictions added as a new column.
    """
    
    print(f"Loading trained model {model_path}")
    model = tf.keras.models.load_model(f"saved_models/{model_path}/model.keras")
    
    X_test, Y_test, features = load_cells(test_file_path)
    
    scaler_e = load_scaler(f"saved_models/{model_path}", "e")
    scaler_x = load_scaler(f"saved_models/{model_path}", "x") 
    scaler_y = load_scaler(f"saved_models/{model_path}", "y")
    
    X_test[:, :, 0], _ = apply_scaling(X_test[:, :, 0], scaler=scaler_e, do_fit=False)
    X_test[:, :, 1], _ = apply_scaling(X_test[:, :, 1], scaler=scaler_x, do_fit=False)
    X_test[:, :, 2], _ = apply_scaling(X_test[:, :, 2], scaler=scaler_y, do_fit=False)
    
    print("Making predictions...")
    raw_predictions = model.predict(X_test)
    
    predictions = tf.nn.softmax(raw_predictions).numpy()[:, 1]
    
    print(f"Predictions shape: {predictions.shape}")
    print(f"Prediction range: {predictions.min():.4f} to {predictions.max():.4f}")
    
    print("Adding predictions to HDF5 file...")
    
    with h5py.File(test_file_path, 'r') as source_file:
        with h5py.File(output_file_path, 'w') as output_file:
            for key in source_file.keys():
                if key == 'jets':
                    jets_data = source_file['jets'][:]
                    
                    # Create new structured array with additional 'pred' field
                    old_dtype = jets_data.dtype
                    new_dtype = old_dtype.descr + [('pred', '<f8')]
                    new_jets_data = np.zeros(jets_data.shape, dtype=new_dtype)
                    
                    for field_name in old_dtype.names:
                        new_jets_data[field_name] = jets_data[field_name]
                    
                    new_jets_data['pred'] = predictions
                    
                    output_file.create_dataset('jets', data=new_jets_data)
                    print(f"Added 'pred' column to jets dataset")
                    
                else:
                    source_file.copy(key, output_file)
    
    print(f"Saved predictions to: {output_file_path}")
    return predictions

# Usage example:
if __name__ == "__main__":
    model_name = "LATEST_depth6_width256_epochs1_lr0.0002_bs256_RLRpat3_ESpat5_RLRfact0.5" 
    test_file = "/nevis/katya01/data/users/mbressan/calo-ml/samples/hdf5/calo_ml_LATEST_TEST.h5"
    output_file = "/nevis/katya01/data/users/mbressan/calo-ml/samples/hdf5/calo_ml_LATEST_TEST_PRED.h5"
    
    predictions = add_predictions_to_hdf5(
        test_file_path=test_file,
        model_path=model_name,
        output_file_path=output_file,
        scalers_path=f"saved_models/{model_name}"
    )
    
    print(f"Prediction statistics:")
    print(f"Mean: {predictions.mean():.4f}")
    print(f"Std: {predictions.std():.4f}")
    print(f"Min: {predictions.min():.4f}")
    print(f"Max: {predictions.max():.4f}")