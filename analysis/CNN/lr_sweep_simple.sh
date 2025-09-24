#!/bin/bash

echo "=== Learning Rate Sweep Started ==="
echo "Time: $(date)"

python -u cnn_train.py --model SpConv_SS3L --dataset rawCords --batch-size 256 --epochs 5 --learning-rate 0.0005 --optimizer Adam --alpha 1.0 --beta 0.2 --job-id lr_0.0005
echo "✅ Completed lr=0.0005 at $(date)"
echo ""

python -u cnn_train.py --model SpConv_SS3L --dataset rawCords --batch-size 256 --epochs 5 --learning-rate 0.001 --optimizer Adam --alpha 1.0 --beta 0.2 --job-id lr_0.001
echo "✅ Completed lr=0.001 at $(date)"
echo ""

python -u cnn_train.py --model SpConv_SS3L --dataset rawCords --batch-size 256 --epochs 5 --learning-rate 0.002 --optimizer Adam --alpha 1.0 --beta 0.2 --job-id lr_0.002
echo "✅ Completed lr=0.002 at $(date)"
echo ""

python -u cnn_train.py --model SpConv_SS3L --dataset rawCords --batch-size 256 --epochs 5 --learning-rate 0.005 --optimizer Adam --alpha 1.0 --beta 0.2 --job-id lr_0.005
echo "✅ Completed lr=0.005 at $(date)"

echo ""
echo "=== Learning Rate Sweep Completed ==="
echo "Final time: $(date)"
ls -la output/ | grep lr_
