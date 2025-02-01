#!/bin/bash
eval "$('/home/mbressan/.miniconda3/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
conda activate /data/mbressan/.conda/envs/tf_gpu

python pfn_hpscan.py --signal /data/mbressan/lepton-jets/calo-ml/samples/cell-level/alp_e_60_GeV_REPROCESSED.root:cells --background /data/mbressan/lepton-jets/calo-ml/samples/cell-level/gamma_e_60_GeV_REPROCESSED.root:cells --flag REPROCESSED
# python pfn_train.py --signal $1 --background $2 -depth $3 -width $4 -epochs $5 -lr $6 -bs $7 -RLRpat $8 -ESpat $9 -RLRfact ${10} --flag ${11}