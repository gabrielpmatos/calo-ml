#!/bin/bash

set -e


BASE_FILE="alp_gamma_50_300_GeV_merged_"

# Download
curl -u azamer -o "/data/azamer/ALP_HDF5/${BASE_FILE}TRAIN.h5" "https://cernbox.cern.ch/cernbox/webdav/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/${BASE_FILE}TRAIN.h5"
curl -u azamer -o "/data/azamer/ALP_HDF5/${BASE_FILE}VAL.h5" "https://cernbox.cern.ch/cernbox/webdav/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/${BASE_FILE}VAL.h5"
curl -u azamer -o "/data/azamer/ALP_HDF5/${BASE_FILE}TEST.h5" "https://cernbox.cern.ch/cernbox/webdav/eos/user/g/gpinheir/calo_sim/calo-ml/samples/hdf5s/${BASE_FILE}TEST.h5"

# Preprocess
python preprocess.py \
  --train /data/azamer/ALP_HDF5/${BASE_FILE}TRAIN.h5 \
  --val /data/azamer/ALP_HDF5/${BASE_FILE}VAL.h5 \
  --test /data/azamer/ALP_HDF5/${BASE_FILE}TEST.h5 \
  --out-dir /data/azamer/ALP_HDF5/preprocessed \
  --grid-size 32 \
  --norm cluster \
  --batch-size 100 \
  --chunk-size 10000

# Train
python trainingMain.py

#  predictions
python add_cnn_predictions.py \
  /data/azamer/ALP_HDF5/preprocessed/test_data_metadata.json \
  /code/azamer/calo-ml/analysis/CNN/output/best_model.pth \
  /data/azamer/ALP_HDF5/${BASE_FILE}TEST.h5

python add_cnn_predictions.py \
  /data/azamer/ALP_HDF5/preprocessed/test_data_metadata.json \
  /code/azamer/calo-ml/analysis/CNN/output/best_model.pth \
  /data/azamer/ALP_HDF5/alp_gamma_50_300_GeV_merged_TEST.h5
