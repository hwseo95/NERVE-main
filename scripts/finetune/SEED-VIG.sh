#!/bin/bash
# Usage (from repo root): bash scripts/finetune/SEED-VIG.sh [GPU] [SEED]
# Expects data under dataset/processed/eeg/SEED-VIG/ and pretrained weights at
# outputs/pretrain_checkpoints/eegmodel/base/encoder_ckpt_best.pth
GPU=${1:-0}
SEED=${2:-2025}

python finetune_eegmodel.py --model base --dset_name SEED-VIG --gpu $GPU --seed $SEED \
    --head_type norm-twolayer --train_epochs 20 --warmup_epochs 2
