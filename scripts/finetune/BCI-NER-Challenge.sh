#!/bin/bash
# Usage (from repo root): bash scripts/finetune/BCI-NER-Challenge.sh [GPU] [SEED]
# Expects data under dataset/processed/eeg/BCI-NER-Challenge/ and pretrained weights at
# outputs/pretrain_checkpoints/eegmodel/base/encoder_ckpt_best.pth
GPU=${1:-0}
SEED=${2:-2025}

python finetune_eegmodel.py --model base --dset_name BCI-NER-Challenge --gpu $GPU --seed $SEED \
    --head_type onelayer --train_epochs 20 --warmup_epochs 2 --batch_size 64
