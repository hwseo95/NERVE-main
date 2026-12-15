#!/bin/bash
# Usage (from repo root): bash scripts/finetune/Alljoined-1.6M.sh [GPU] [SEED]
# 3-class setting: keeps only classes 1, 3, 4 (remapped to 0, 1, 2 internally).
# Expects data under dataset/processed/eeg/Alljoined-1.6M/ and pretrained weights at
# outputs/pretrain_checkpoints/eegmodel/base/encoder_ckpt_best.pth
GPU=${1:-0}
SEED=${2:-2025}

python finetune_eegmodel.py --model base --dset_name Alljoined-1.6M --gpu $GPU --seed $SEED \
    --head_type onelayer --train_epochs 20 --warmup_epochs 2 --batch_size 256 \
    --class_filter 1 3 4
