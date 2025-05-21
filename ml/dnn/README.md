# PhotonJetsDNN

A PyTorch-based deep neural network (DNN) pipeline for binary classification of jet events in high-energy physics. This project supports training, validation, evaluation, and inference using data stored in HDF5 format, and generates ROC curves to visualize model performance.

---

## 🧠 Project Overview

This repository provides a modular framework for:
- Training a DNN on jet features using PyTorch
- Saving models and preprocessing scalers
- Making predictions on test data
- Storing model predictions in HDF5 files
- Visualizing model performance via ROC curves and AUC

---

## 📦 Features

- Fully configurable via YAML
- Batch processing with PyTorch `DataLoader`
- Binary cross-entropy loss for classification
- HDF5 input/output support
- ROC curve and AUC score generation
- Scaler persistence for consistent preprocessing

---

## 🗂 Directory Structure

├── model.py # DNN architecture
├── dnn_train.py # Training pipeline
├── dnn_test.py # Run inference and generate ROC curve
├── utils.py # Helper functions (data loading, saving, etc.)
├── photon_jets_dnn_cc.yaml # Example configuration file for cell level DNN
├── photon_jets_dnn_ssv.yaml # Example configuration file for shower-shape variable DNN
├── archive/ # Saved models, scalers, and plots
└── README.md # This documentation


---

## To Train the Model 

To train the model you need to edit the yaml configuration file to match your desired hyperparameters
then run the command

You will need to have already seperated the data into a Train, Validation, and Test split. 

```
python dnn_train.py photon_jets_dnn_cc.yaml
```
This will create two files with the model name, from ther example confiuguration file it is: DNN_CC_CustomDenotationHere
The training epoch data will be saved as DNN_CC_CustomDenotationHere.npz
The weights will be saved as DNN_CC_CustomDenotationHere.photon_jets_dnn_cc

---

## To Test the Model 

Once you have trained the model you can do a quick evaluation with the dnn_test.py in the same way you used the training file

```
python dnn_train.py photon_jets_dnn_cc.yaml
```
This will edit the Test data set hdf5 file and add the predictions of the model to the file and make a RCO curve plot with the AUC on it. 




