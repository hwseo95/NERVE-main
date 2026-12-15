#!/bin/bash
# Usage (from repo root): bash scripts/finetune/HCI-Tagging_emotion.sh [GPU] [SEED]
# Expects data under dataset/processed/eeg/HCI-Tagging_emotion/ and pretrained weights at
# outputs/pretrain_checkpoints/eegmodel/base/encoder_ckpt_best.pth
GPU=${1:-0}
SEED=${2:-2025}

python finetune_eegmodel.py --model base --dset_name HCI-Tagging_emotion --gpu $GPU --seed $SEED \
    --head_type norm-onelayer --train_epochs 20 --warmup_epochs 2 --batch_size 128
