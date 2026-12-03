#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

python main.py \
    --data_set cub \
    --output_dir exp/cub \
    --seed 1028 \
    --phase1_epochs 50 \
    --phase2_epochs 10 \
    --batch_size 256 \
    --hard_pos_k 2 \
    --hard_top_k 16 \
    --tau_supcon 0.1 \
    --percentile 5 \
    --tau_new_scale 0.8 \
    --ema 0.9 \
    --ckpt last
