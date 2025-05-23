#!/bin/bash

python preprocess.py \
  --train /data/azamer/ALP_HDF5/alp_gamma_50_300_GeV_merged_TRAIN.h5 \
  --val /data/azamer/ALP_HDF5/alp_gamma_50_300_GeV_merged_VAL.h5 \
  --test /data/azamer/ALP_HDF5/alp_gamma_50_300_GeV_merged_TEST.h5 \
  --out-dir /data/azamer/ALP_HDF5/preprocessed \
  --grid-size 32 \
  --norm cluster \
  --batch-size 100 \
  --chunk-size 10000

python trainingMain.py

python add_cnn_predictions.py \
  /data/azamer/ALP_HDF5/preprocessed/test_data_metadata.json \
  /code/azamer/calo-ml/analysis/CNN/SS3L/best_model.pth \
  /data/azamer/ALP_HDF5/alp_gamma_50_300_GeV_merged_TEST.h5
