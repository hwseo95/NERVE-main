"""Convert raw .npy EEG trials into the h5 files read by finetune_eegmodel.py.

Expected raw layout (inside --data_dir, e.g. dataset/processed/eeg/MyData):

  (A) automatic split                      (B) pre-split
  channels.csv                             channels.csv
  labels.csv                               train_npy_files/*.npy      train_labels.csv
  npy_files/*.npy                          validation_npy_files/*.npy validation_labels.csv  (optional)
                                           test_npy_files/*.npy       test_labels.csv

  * channels.csv: one header row holding the channel names (same order as the rows/columns of the .npy files).
  * *.npy: one trial/recording each, shape (channels, time) or (time, channels), sampled at --sfreq.
  * labels.csv: no header; column 0 = file name (stem or name), column 1 = label. If column 0 does not
    match the file names, rows are assigned to files in natural-sorted file-name order (only valid when
    the number of rows equals the number of files).

Output (written next to the raw files): <name>_train.h5, <name>_validation.h5 (if any), <name>_test.h5.

Preprocessing (same as the paper datasets): keep channels found in standard_1020, band-pass, notch,
resample to 200 Hz, per-channel z-score.

Example:
  python data_processor/prepare_dataset.py --data_dir dataset/processed/eeg/MyData --sfreq 256 --notch 60
"""
import argparse
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

if not hasattr(np, 'in1d'):   # old mne releases call np.in1d, removed in numpy 2
    np.in1d = np.isin
import mne

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_processor.dataset_utils import standard_1020

TARGET_SFREQ = 200
SPLITS = ('train', 'validation', 'test')
SPLIT_FOLDERS = {s: f'{s}_npy_files' for s in SPLITS}


def natural_key(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', p.name)]


def load_channels(data_dir, channel_map):
    names = [str(c).strip().upper() for c in pd.read_csv(data_dir / 'channels.csv').columns]
    names = [channel_map.get(n, n) for n in names]
    keep = [i for i, n in enumerate(names) if n in standard_1020]
    dropped = [names[i] for i in range(len(names)) if i not in keep]
    if not keep:
        raise ValueError(f'None of the channels {names} is in standard_1020. Provide --channel_map '
                         f'(csv: source,target) to rename them to names in data_processor/dataset_utils.py.')
    kept = [names[i] for i in keep]
    if len(set(kept)) != len(kept):
        raise ValueError(f'Duplicate channel names after mapping: {kept}')
    if dropped:
        print(f'[channels] dropped (not in standard_1020): {dropped}')
    print(f'[channels] using {len(kept)}/{len(names)}: {kept}')
    return len(names), keep, kept


def load_labels(label_path, files, regression):
    df = pd.read_csv(label_path, header=None)
    if df.shape[1] >= 2:
        keys = [str(k) for k in df[0].tolist()]
        values = df[1].tolist()
        table = dict(zip(keys, values))
        table.update({Path(k).stem: v for k, v in zip(keys, values)})
        if all(f.stem in table or f.name in table for f in files):
            labels = [table[f.name] if f.name in table else table[f.stem] for f in files]
            return _cast(labels, regression)
        values_in_order = values
    else:
        values_in_order = df[0].tolist()
    if len(values_in_order) != len(files):
        raise ValueError(f'{label_path}: {len(values_in_order)} labels but {len(files)} files, and file names '
                         f'in column 0 do not match.')
    print(f'[labels] {label_path.name}: file names not matched, assigning in sorted file-name order')
    return _cast(values_in_order, regression)


def _cast(labels, regression):
    if regression:
        return [float(v) for v in labels]
    out = []
    for v in labels:
        if float(v) != int(float(v)):
            raise ValueError(f'Non-integer label {v!r}; use --regression for continuous targets.')
        out.append(int(float(v)))
    return out


def preprocess(eeg, keep, n_total, sfreq, bp_low, bp_high, notch, kept_names):
    if eeg.shape[0] != n_total:
        if eeg.shape[1] == n_total:
            eeg = eeg.T
        else:
            raise ValueError(f'trial shape {eeg.shape} has no axis of size {n_total} (channels.csv)')
    eeg = np.nan_to_num(eeg[keep].astype(np.float64))
    nyq = sfreq / 2
    info = mne.create_info(ch_names=kept_names, sfreq=sfreq, ch_types=['eeg'] * len(kept_names), verbose=0)
    raw = mne.io.RawArray(eeg, info, verbose=0)
    raw.filter(l_freq=bp_low, h_freq=bp_high if bp_high < nyq else None, verbose=0)
    if notch and notch < nyq:
        raw.notch_filter(notch, verbose=0)
    if sfreq != TARGET_SFREQ:
        raw.resample(TARGET_SFREQ, verbose=0)
    eeg = raw.get_data(verbose=0)
    eeg = (eeg - eeg.mean(-1, keepdims=True)) / (eeg.std(-1, keepdims=True) + 1e-9)
    return eeg.astype(np.float32)


def convert_files(files, labels, ctx):
    trials, kept_labels = [], []
    for f, y in zip(files, labels):
        eeg = preprocess(np.load(f), *ctx)
        if eeg.shape[1] < TARGET_SFREQ:
            print(f'[skip] {f.name}: shorter than 1 s after resampling')
            continue
        trials.append(eeg)
        kept_labels.append(y)
    return trials, kept_labels


def save_h5(path, trials, labels, ch_names):
    with h5py.File(path, 'w') as f:
        f.attrs['channels'] = ch_names
        try:
            f.attrs['labels'] = labels
        except Exception:   # attribute size limit (64KB) -> store as dataset
            f.create_dataset('labels', data=labels)
        g = f.create_group('eeg')
        for i, x in enumerate(trials):
            g.create_dataset(str(i), data=x)
    print(f'[saved] {path}  ({len(trials)} trials)')


def split_indices(files, ratios, seed):
    """Group-wise split (by subject id `sub###` in the file name; per file if absent)."""
    groups = defaultdict(list)
    for i, f in enumerate(files):
        m = re.search(r'(sub[a-z]*\d+)', f.stem, re.IGNORECASE)
        groups[m.group(1).lower() if m else f'file{i}'].append(i)
    keys = sorted(groups)
    if not any(k.startswith('sub') for k in keys):
        print('[split] no subject id (sub###) in file names -> splitting per file (possible subject leakage)')
    rng = np.random.RandomState(seed)
    rng.shuffle(keys)
    r = np.array(ratios, dtype=float) / sum(ratios)
    n = len(keys)
    n_val = max(1, int(round(n * r[1]))) if r[1] > 0 else 0
    n_test = max(1, int(round(n * r[2]))) if r[2] > 0 else 0
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(f'Only {n} groups: too few for ratios {ratios}.')
    cuts = {'train': keys[:n_train], 'validation': keys[n_train:n_train + n_val], 'test': keys[n_train + n_val:]}
    print(f'[split] groups train/val/test = {n_train}/{n_val}/{n_test}')
    return {s: sorted(i for k in ks for i in groups[k]) for s, ks in cuts.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_dir', required=True, type=Path, help='dataset folder, e.g. dataset/processed/eeg/MyData')
    ap.add_argument('--sfreq', required=True, type=float, help='sampling rate (Hz) of the raw .npy files')
    ap.add_argument('--notch', type=float, default=50.0, help='notch frequency in Hz (50 or 60); 0 disables')
    ap.add_argument('--bandpass_low', type=float, default=0.3)
    ap.add_argument('--bandpass_high', type=float, default=75.0)
    ap.add_argument('--regression', action='store_true', help='labels are continuous (kept as float)')
    ap.add_argument('--split_ratio', type=float, nargs=3, default=[0.7, 0.15, 0.15], metavar=('TRAIN', 'VAL', 'TEST'),
                    help='only used for layout (A); default 0.7 0.15 0.15')
    ap.add_argument('--seed', type=int, default=2025)
    ap.add_argument('--channel_map', type=Path, default=None,
                    help='csv (source,target, no header) renaming channels to names in standard_1020')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()

    name = a.data_dir.name
    channel_map = {}
    if a.channel_map:
        df = pd.read_csv(a.channel_map, header=None)
        channel_map = {str(s).strip().upper(): str(t).strip().upper() for s, t in zip(df[0], df[1])}
    n_total, keep, kept = load_channels(a.data_dir, channel_map)
    ctx = (keep, n_total, a.sfreq, a.bandpass_low, a.bandpass_high, a.notch, kept)  # args of preprocess() after `eeg`

    out = {s: a.data_dir / f'{name}_{s}.h5' for s in SPLITS}
    split_dirs = {s: a.data_dir / SPLIT_FOLDERS[s] for s in SPLITS}
    pre_split = split_dirs['train'].is_dir()

    data = {}
    if pre_split:
        for s in SPLITS:
            if not split_dirs[s].is_dir():
                continue
            files = sorted(split_dirs[s].glob('*.npy'), key=natural_key)
            data[s] = (files, load_labels(a.data_dir / f'{s}_labels.csv', files, a.regression))
    else:
        files = sorted((a.data_dir / 'npy_files').glob('*.npy'), key=natural_key)
        if not files:
            raise FileNotFoundError(f'No .npy files in {a.data_dir / "npy_files"} (or {split_dirs["train"]})')
        labels = load_labels(a.data_dir / 'labels.csv', files, a.regression)
        for s, idx in split_indices(files, a.split_ratio, a.seed).items():
            if idx:
                data[s] = ([files[i] for i in idx], [labels[i] for i in idx])

    for s, (files, labels) in data.items():
        if out[s].exists() and not a.overwrite:
            raise FileExistsError(f'{out[s]} exists (use --overwrite)')
    for s, (files, labels) in data.items():
        trials, labels = convert_files(files, labels, ctx)
        if not a.regression:
            counts = {c: labels.count(c) for c in sorted(set(labels))}
            print(f'[{s}] class counts: {counts}')
        save_h5(out[s], trials, labels, kept)

    print('\nDone. Evaluate with e.g.:\n'
          f'  python finetune_eegmodel.py --dset_name {name} --time_window <seconds>'
          f'{" --task regression" if a.regression else ""}')


if __name__ == '__main__':
    main()
