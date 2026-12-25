#!/usr/bin/env bash
set -euo pipefail

# Stage 1: 100 epochs on 128x128 patches
python train.py \
    --exp_name fsbrnet_3d_stage1 \
    --mode 3D \
    --data_root ./data \
    --data_file_dir ./data_dir \
    --enc_blks 2,2,4,18 \
    --dec_blks 2,2,2,2 \
    --patch_size 128 \
    --batch_size 48 \
    --lr 3e-4 \
    --warmup_epochs 4 \
    --epochs 100 \
    --w_psnr 0.005 \
    --w_edge 0.05 \
    --max_scale 15.0 \
    --auto_resume

# Stage 2: 20 epochs fine-tuning on 256x256 patches
python train.py \
    --exp_name fsbrnet_3d_stage2 \
    --mode 3D \
    --data_root ./data \
    --data_file_dir ./data_dir \
    --enc_blks 2,2,4,18 \
    --dec_blks 2,2,2,2 \
    --patch_size 256 \
    --batch_size 24 \
    --lr 2.5e-5 \
    --warmup_epochs 2 \
    --epochs 20 \
    --w_psnr 0.015 \
    --w_edge 0.05 \
    --max_scale 15.0 \
    --init_ckpt ./checkpoints/fsbrnet_3d_stage1/last.ckpt \
    --auto_resume
