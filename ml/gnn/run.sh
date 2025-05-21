#!/bin/bash
eval "$('/home/mbressan/.conda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
conda activate /data/mbressan/.conda/envs/salt

mkdir -p logs

for config in "$@"; do
    salt fit --config "$config"
done