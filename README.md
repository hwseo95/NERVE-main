# NERVE: Noise- and Variability-Robust EEG Foundation Model with Latent Spatial Routing

Official code for NERVE: a noise- and variability-robust EEG foundation model with latent spatial routing. Pretrained weights are hosted separately (see *Checkpoints*).

## Layout
```
configs/            vq / foundation-model / argument definitions
data_processor/     datasets, h5 conversion (prepare_dataset.py)
exp/, models/       training loops and model code
pretrain_nrvq.py    stage 1: vector-quantizer (tokenizer) pretraining
pretrain_eegmodel.py stage 2: foundation-model pretraining
finetune_eegmodel.py downstream fine-tuning / evaluation
scripts/            example launch scripts (scripts/finetune/<dataset>.sh)
```

## Checkpoints
Download the pretrained weights from https://huggingface.co/hwseo95/NERVE-base and place the encoder at
`outputs/pretrain_checkpoints/eegmodel/base/encoder_ckpt_best.pth`
(the tokenizer `quantizer/vq_ckpt_best.pth` is only needed to re-run stage-2 pretraining; it goes to
`outputs/pretrain_checkpoints/quantizer/`). Run every command from the repository root.

## Evaluating on a new dataset

### 1. Raw data layout
Put the raw files in `dataset/processed/eeg/<name>/` (`--root_path` changes the parent folder):

```
channels.csv      # one header row with the channel names, same order as the .npy rows/columns
labels.csv        # no header; column 0 = file name (stem), column 1 = label
npy_files/*.npy   # one trial/recording per file, (channels, time) or (time, channels)
```
Pre-split data may instead provide `train_npy_files/`, `validation_npy_files/` (optional), `test_npy_files/`
with `train_labels.csv`, `validation_labels.csv`, `test_labels.csv`.

### 2. Convert to h5
```
python data_processor/prepare_dataset.py --data_dir dataset/processed/eeg/<name> --sfreq <raw Hz> [--notch 60] [--regression]
```
This writes `<name>_train.h5`, `<name>_validation.h5`, `<name>_test.h5` (finetuning reads only these).
Preprocessing: keep channels in `standard_1020`, band-pass 0.3-75 Hz, notch (default 50 Hz, `--notch 0` disables),
resample to 200 Hz, per-channel z-score.

* **Channels.** The model has a fixed table of 128 channel embeddings (`standard_1020` in
  `data_processor/dataset_utils.py`). Channels not in that list are dropped; rename yours with
  `--channel_map map.csv` (`source,target` per line). New channel names cannot be added without retraining.
* **Splits.** For the automatic split (`--split_ratio`, default 0.7/0.15/0.15) files are grouped by a `sub###`
  id in the file name (per file if absent) and shuffled with `--seed`; it is not stratified, so check the
  printed class counts. Use pre-split folders to reproduce an official protocol.
* If `<name>_validation.h5` is missing, 20% of train is held out for validation.

### 3. Fine-tune / evaluate
```
python finetune_eegmodel.py --model base --dset_name <name> --time_window <seconds> [--task regression] \
    [--head_type onelayer] [--batch_size 256] [--class_filter 1 3 4]
```
* `--time_window`: seconds per sample (default: dataset-specific value, else 10).
* `--task`: `auto` (default; regression only for SEED-VIG), `classification`, `regression`.
* Classification labels must be integers; they are shifted by the train split's minimum label so that class ids
  are `0..K-1`, and every class must appear in train. Two classes -> binary metrics, more -> multi-class metrics.
* `--head_type` defaults to `onelayer`; other heads: `twolayer`, `norm-*`, `conv-*`, `conv-norm-*`.
* Pretraining: `scripts/vq.sh` (stage 1) then `scripts/pretrain_fm.sh` (stage 2).

## Requirements
Python 3.11, PyTorch, `mne`, `h5py`, `pandas`, `numpy`, `scikit-learn`, `einops`, `tqdm`, `pyyaml`, `joblib` (`wandb` optional).
`mne` releases that predate numpy 2 need `numpy<2` (or a recent `mne`); `prepare_dataset.py` contains a small shim.
