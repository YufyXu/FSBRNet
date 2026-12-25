#!/usr/bin/env bash
set -euo pipefail

# Stage 1: 60 epochs on 128x128 patches
python train.py \
    --exp_name fsbrnet_5d_stage1 \
    --mode 5D \
    --data_root ./data \
    --data_file_dir ./data_dir \
    --enc_blks 2,2,4,18 \
    --dec_blks 2,2,2,2 \
    --patch_size 128 \
    --batch_size 64 \
    --lr 3.5e-4 \
    --warmup_epochs 4 \
    --epochs 60 \
    --w_psnr 0.005 \
    --w_edge 0.05 \
    --max_scale 15.0 \
    --auto_resume

# Stage 2a: 12 epochs fine-tuning on 256x256 patches
python train.py \
    --exp_name fsbrnet_5d_stage2 \
    --mode 5D \
    --data_root ./data \
    --data_file_dir ./data_dir \
    --enc_blks 2,2,4,18 \
    --dec_blks 2,2,2,2 \
    --patch_size 256 \
    --batch_size 24 \
    --lr 2.5e-5 \
    --warmup_epochs 2 \
    --epochs 12 \
    --w_psnr 0.015 \
    --w_edge 0.05 \
    --max_scale 15.0 \
    --init_ckpt ./checkpoints/fsbrnet_5d_stage1/last.ckpt \
    --auto_resume

# Stage 2b: 4 low-LR polish epochs on 256x256 patches
python train.py \
    --exp_name fsbrnet_5d_stage2_polish \
    --mode 5D \
    --data_root ./data \
    --data_file_dir ./data_dir \
    --enc_blks 2,2,4,18 \
    --dec_blks 2,2,2,2 \
    --patch_size 256 \
    --batch_size 24 \
    --lr 8e-6 \
    --warmup_epochs 1 \
    --epochs 4 \
    --w_psnr 0.02 \
    --w_edge 0.05 \
    --max_scale 15.0 \
    --init_ckpt ./checkpoints/fsbrnet_5d_stage2/last.ckpt \
    --auto_resume
