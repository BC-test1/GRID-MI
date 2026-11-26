"""Extract frozen CBraMod representations from EA-aligned MI trials.

Training features form the GRID-MI candidate pool. Test features are exported
separately and must not enter reference-model construction or sample selection.
This implementation flattens the returned channel-by-patch representations."""
import sys as _sys
from pathlib import Path as _Path

_repo_root = _Path(__file__).resolve().parents[1]
if str(_repo_root) not in _sys.path:
    _sys.path.insert(0, str(_repo_root))
import paths as _paths

import argparse
from tqdm import tqdm
from models.cbramod_classifier import CBraModClassifier
import torch
from torch.utils.data import DataLoader
import numpy as np
import os
import random
from data.mi_dataset import EEGDataset
from data.evaluation_protocols import circular_chronological_split, ea_align_train_test


def _configure_dataset(params, dataset_name):
    configs = {
        'BNCI2014_001': (2, 9),
        'BNCI2014_001-4': (4, 9),
        'BNCI2015_001': (2, 12),
        'BNCI2014_004': (2, 9),
    }
    if dataset_name not in configs:
        raise ValueError(f'Unsupported BCI dataset: {dataset_name}')
    params.downstream_dataset = dataset_name
    params.dataset_name = dataset_name
    (params.num_of_classes, params.sub_num) = configs[dataset_name]
    params.subject_ids = list(range(params.sub_num))


def _dataset_subject_ids(params):
    return params.subject_ids


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def extract_subject_features(params, subject):
    """Save separate candidate/test arrays with the integer label in the last column.

    Rows retain dataset order; flattened encoder features, not task logits,
    form the representations consumed by the selection algorithms.
    """
    if params.subject_mode == 'within':
        params.sub = [subject]
        params.defer_ea = True
        dataset = EEGDataset(args=params)
        (train_data, test_data) = circular_chronological_split(
            dataset, params.seed, context=f'dataset={params.downstream_dataset}, subject={subject}'
        )
        (train_data, test_data, _) = ea_align_train_test(train_data, test_data)
    elif params.subject_mode == 'cross':
        params.defer_ea = False
        params.sub = [subject]
        test_data = EEGDataset(args=params)
        params.sub = [i for i in range(params.sub_num) if i != subject]
        train_data = EEGDataset(args=params)
    # Do not shuffle: selection indices are positions in this ordered candidate pool.
    train_loader = DataLoader(
        train_data, batch_size=params.batch_size, shuffle=False, num_workers=params.num_workers
    )
    test_loader = DataLoader(
        test_data, batch_size=params.batch_size, shuffle=False, num_workers=params.num_workers
    )
    model = CBraModClassifier(params)
    model.eval()
    model = model.cuda()
    train_features = []
    train_labels = []
    test_features = []
    test_labels = []
    with torch.no_grad():
        for (eeg_data, label) in tqdm(train_loader, mininterval=10):
            eeg_data = eeg_data.cuda()
            (train_pooled_feature, _) = model(eeg_data)
            train_pooled_feature = train_pooled_feature.view(train_pooled_feature.shape[0], -1)
            train_features.append(train_pooled_feature.cpu())
            train_labels.append(label.cpu())
        for (eeg_data, label) in tqdm(test_loader, mininterval=10):
            eeg_data = eeg_data.cuda()
            (test_pooled_feature, _) = model(eeg_data)
            test_pooled_feature = test_pooled_feature.view(test_pooled_feature.shape[0], -1)
            test_features.append(test_pooled_feature.cpu())
            test_labels.append(label.cpu())
    output_dir = os.path.join(params.feature_path, params.subject_mode, params.downstream_dataset)
    os.makedirs(output_dir, exist_ok=True)
    train_features = torch.cat(train_features, dim=0)
    train_labels = torch.cat(train_labels, dim=0)
    train_features = train_features.numpy()
    train_labels = train_labels.numpy()
    train_labels = train_labels.reshape(-1, 1)
    print(f'train_features shape: {train_features.shape}')
    print(f'train_labels shape: {train_labels.shape}')
    outputs = np.concatenate([train_features, train_labels], axis=1)
    save_file = os.path.join(
        output_dir, f'{params.downstream_dataset}_{subject}_train_feature_seed{params.seed}.npy'
    )
    np.save(save_file, outputs)
    print(f'save : {save_file}')
    test_features = torch.cat(test_features, dim=0)
    test_labels = torch.cat(test_labels, dim=0)
    test_features = test_features.numpy()
    test_labels = test_labels.numpy()
    test_labels = test_labels.reshape(-1, 1)
    print(f'test_features shape: {test_features.shape}')
    print(f'test_labels shape: {test_labels.shape}')
    outputs = np.concatenate([test_features, test_labels], axis=1)
    save_file = os.path.join(
        output_dir, f'{params.downstream_dataset}_{subject}_test_feature_seed{params.seed}.npy'
    )
    np.save(save_file, outputs)
    print(f'save : {save_file}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Frozen CBraMod feature extraction')
    parser.add_argument('--cuda', type=int, default=0, help='CUDA device index')
    parser.add_argument(
        '--batch_size', type=int, default=64, help='Batch size for feature extraction'
    )
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument(
        '--classifier',
        type=str,
        default='avgpooling_patch_reps',
        help='[all_patch_reps, all_patch_reps_twolayer, all_patch_reps_onelayer, avgpooling_patch_reps]',
    )
    parser.add_argument(
        '--downstream_dataset',
        type=str,
        default='BNCI2014_001',
        help='Default MI dataset; --datasets controls the batch dataset list.',
    )
    parser.add_argument(
        '--feature_path',
        type=str,
        default=_paths.RUNTIME_ROOT + '/features/cbramod',
        help='CBraMod feature root',
    )
    parser.add_argument('--num_workers', type=int, default=16, help='num_workers')
    parser.add_argument(
        '--use_pretrained_weights',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='use_pretrained_weights',
    )
    parser.add_argument(
        '--foundation_dir',
        type=str,
        default=_paths.CBRAMOD_WEIGHTS,
        help='CBraMod pretrained weights',
    )
    parser.add_argument(
        '--model', default='cbramod', choices=['cbramod'], help='Backbone identifier'
    )
    parser.add_argument('--num_exp', type=int, default=10, help='Number of experiment repetitions')
    parser.add_argument(
        '--datasets',
        nargs='+',
        default=None,
        help='BCI datasets to extract; defaults to all four MI datasets.',
    )
    parser.add_argument('--subject_mode', choices=['within', 'cross'], default='within')
    params = parser.parse_args()
    params.subject = None
    if not torch.cuda.is_available():
        raise RuntimeError('CBraMod feature extraction requires a CUDA GPU.')
    if params.cuda < 0 or params.cuda >= torch.cuda.device_count():
        raise ValueError(
            f'Invalid CUDA index {params.cuda}; available count={torch.cuda.device_count()}'
        )
    if params.use_pretrained_weights and not os.path.isfile(params.foundation_dir):
        raise FileNotFoundError(f'CBraMod weights not found: {params.foundation_dir}')
    torch.cuda.set_device(params.cuda)
    print('The downstream dataset is {}'.format(params.downstream_dataset))
    datasets = params.datasets or ['BNCI2014_001', 'BNCI2014_001-4', 'BNCI2015_001', 'BNCI2014_004']
    print(
        f'[MI FEATURE EXTRACTION] model=CBraMod, mode={params.subject_mode}, datasets={datasets}, seeds={params.num_exp}, cuda={params.cuda}',
        flush=True,
    )
    for dataset_name in datasets:
        _configure_dataset(params, dataset_name)
        for seed_offset in range(params.num_exp):
            params.seed = seed_offset + 666
            setup_seed(params.seed)
            for subject in _dataset_subject_ids(params):
                params.subject = subject
                extract_subject_features(params, subject)
