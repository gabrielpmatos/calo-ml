#!/bin/bash
eval "$('/home/mbressan/.conda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
conda activate /data/mbressan/.conda/envs/salt

mkdir -p logs

python optuna_study.py -m hi
python optuna_study.py -m lo
python optuna_study.py -m hihi
python optuna_study.py -m lolo