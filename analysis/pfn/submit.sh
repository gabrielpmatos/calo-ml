#!/bin/bash
eval "$('/home/mbressan/.miniconda3/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
conda activate /data/mbressan/.conda/envs/tf_gpu

python pfn_train.py --signal /data/mbressan/lepton-jets/calo-ml/samples/cell-level/alp_e_60_GeV_REPROCESSED.root:cells --background /data/mbressan/lepton-jets/calo-ml/samples/cell-level/gamma_e_60_GeV_REPROCESSED.root:cells --flag reprocessed --epochs 2