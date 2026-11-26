"""Extract frozen MIRepNet representations from EA-aligned MI trials.

The encoder returns pooled features and class logits. Only the pooled features
and candidate-pool labels are used by GRID-MI; test outputs are kept separate."""
import sys as _sys
from pathlib import Path as _Path

_repo_root = _Path(__file__).resolve().parents[1]
if str(_repo_root) not in _sys.path:
    _sys.path.insert(0, str(_repo_root))
import paths as _paths

import os
import argparse
import numpy as np
import torch
from models.mirepnet import MIRepNet
from data.mi_dataset import EEGDataset
from torch.utils.data import DataLoader
from data.mirepnet_preprocessing import process_and_replace_loader
from random_utils import set_mirepnet_seed as set_seed
from data.evaluation_protocols import circular_chronological_split


def extract_subject_features(args, subject, seed):
    """Extract candidate/test features separately with the frozen MIRepNet encoder."""
    print('\n'.join(('%s: %s' % (k, str(v)) for (k, v) in sorted(dict(vars(args)).items()))))
    torch.cuda.set_device(args.device)
    if args.dataset_name == 'BNCI2014_001':
        args.num_classes = 2
    elif args.dataset_name == 'BNCI2014_001-4':
        args.num_classes = 4
    elif args.dataset_name == 'BNCI2014_004':
        args.num_classes = 2
    elif args.dataset_name == 'BNCI2015_001':
        args.num_classes = 2
    else:
        raise NotImplementedError
    if args.subject_mode == 'within':
        args.sub = [subject]
        dataset = EEGDataset(args=args)
        (train_data, test_data) = circular_chronological_split(
            dataset, seed, context=f'dataset={args.dataset_name}, subject={subject}'
        )
    elif args.subject_mode == 'cross':
        args.sub = [subject]
        test_data = EEGDataset(args=args)
        print(f'testset:{len(test_data)}')
        args.sub = [i for i in range(args.sub_num) if i != subject]
        train_data = EEGDataset(args=args)
        print(f'trainset:{len(train_data)}')
    # Saved row indices must still address the same D_train trials in fine-tuning.
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    test_loader = DataLoader(
        test_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    if args.subject_mode == 'within':
        (train_loader, within_ea_matrix) = process_and_replace_loader(
            train_loader, ischangechn=True, dataset=args.dataset_name, return_ea_matrix=True
        )
        test_loader = process_and_replace_loader(
            test_loader, ischangechn=True, dataset=args.dataset_name, ea_matrix=within_ea_matrix
        )
    else:
        # Extraction fits source EA on all candidates. Original cross-subject
        # fine-tuning instead refits EA on S after the saved indices are loaded.
        train_loader = process_and_replace_loader(
            train_loader, ischangechn=True, dataset=args.dataset_name
        )
        test_loader = process_and_replace_loader(
            test_loader, ischangechn=True, dataset=args.dataset_name
        )
    model = MIRepNet(
        emb_size=args.emb_size,
        depth=args.depth,
        n_classes=args.num_classes,
        pretrainmode=False,
        pretrain=args.pretrain_path,
    ).to(args.device)
    model.eval()
    print(f'loaded {args.pretrain_path}')
    print(f'Extracting features: dataset={args.dataset_name}, subject={subject}')
    train_features = []
    train_labels = []
    test_features = []
    test_labels = []
    with torch.no_grad():
        for (eeg_data, label) in train_loader:
            eeg_data = eeg_data.to(args.device)
            (train_pooled_feature, _) = model(eeg_data)
            train_features.append(train_pooled_feature.cpu())
            train_labels.append(label.cpu())
        for (eeg_data, label) in test_loader:
            eeg_data = eeg_data.to(args.device)
            (test_pooled_feature, _) = model(eeg_data)
            test_features.append(test_pooled_feature.cpu())
            test_labels.append(label.cpu())
    output_dir = os.path.join(args.output_dir, args.subject_mode)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, args.dataset_name)
    os.makedirs(output_path, exist_ok=True)
    train_features = torch.cat(train_features, dim=0)
    train_labels = torch.cat(train_labels, dim=0)
    train_features = train_features.numpy()
    train_labels = train_labels.numpy()
    train_labels = train_labels.reshape(-1, 1)
    print(f'train_features shape: {train_features.shape}')
    print(f'train_labels shape: {train_labels.shape}')
    outputs = np.concatenate([train_features, train_labels], axis=1)
    save_file = os.path.join(
        output_path, f'{args.dataset_name}_{subject}_train_feature_seed{seed}.npy'
    )
    np.save(save_file, outputs)
    print(f'save : {args.dataset_name}_{subject}_train_feature_seed{seed}.npy')
    test_features = torch.cat(test_features, dim=0)
    test_labels = torch.cat(test_labels, dim=0)
    test_features = test_features.numpy()
    test_labels = test_labels.numpy()
    test_labels = test_labels.reshape(-1, 1)
    print(f'test_features shape: {test_features.shape}')
    print(f'test_labels shape: {test_labels.shape}')
    outputs = np.concatenate([test_features, test_labels], axis=1)
    save_file = os.path.join(
        output_path, f'{args.dataset_name}_{subject}_test_feature_seed{seed}.npy'
    )
    np.save(save_file, outputs)
    print(f'save : {args.dataset_name}_{subject}_test_feature_seed{seed}.npy')


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Feature extraction')
    parser.add_argument(
        '--output_dir',
        default=_paths.RUNTIME_ROOT + '/features/mirepnet',
        help='Path to save extracted features',
    )
    parser.add_argument(
        '--model', default='mirepnet', choices=['mirepnet'], help='Backbone identifier'
    )
    parser.add_argument('--emb_size', type=int, default=256, help='Embedding size for the model')
    parser.add_argument('--depth', type=int, default=6, help='Number of transformer layers')
    parser.add_argument('--num_classes', type=int, default=2, help='Number of output classes')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device')
    parser.add_argument(
        '--pretrain_path', default=_paths.MIREPNET_WEIGHTS, help='Path to pretrained model weights'
    )
    parser.add_argument(
        '--dataset_name',
        default='BNCI2014_001',
        type=str,
        help='Default MI dataset; --datasets controls the batch dataset list.',
    )
    parser.add_argument('--num_exp', type=int, default=10, help='Number of experiment repetitions')
    parser.add_argument(
        '--batch_size', type=int, default=8, help='Batch size for feature extraction'
    )
    parser.add_argument(
        '--num_workers', default=8, type=int, help='Number of data loading workers per GPU.'
    )
    parser.add_argument(
        '--datasets',
        nargs='+',
        default=None,
        help='Datasets to extract; defaults to all four MI datasets.',
    )
    parser.add_argument('--subject_mode', choices=['within', 'cross'], default='within')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('MIRepNet feature extraction requires a CUDA GPU.')
    if not os.path.isfile(args.pretrain_path):
        raise FileNotFoundError(f'MIRepNet weights not found: {args.pretrain_path}')
    dataset_subjects = {
        'BNCI2014_001': 9,
        'BNCI2015_001': 12,
        'BNCI2014_004': 9,
        'BNCI2014_001-4': 9,
    }
    cpu_num = 8
    torch.set_num_threads(cpu_num)
    datasets = args.datasets or ['BNCI2014_001', 'BNCI2014_001-4', 'BNCI2015_001', 'BNCI2014_004']
    print(
        f'[MI FEATURE EXTRACTION] model=MIRepNet, mode={args.subject_mode}, datasets={datasets}, seeds={args.num_exp}, device={args.device}',
        flush=True,
    )
    for dataset_name in datasets:
        if dataset_name not in dataset_subjects:
            raise ValueError(f'Unsupported dataset: {dataset_name}')
        args.dataset_name = dataset_name
        args.sub_num = dataset_subjects[dataset_name]
        for seed_offset in range(args.num_exp):
            seed = seed_offset + 666
            set_seed(seed, args.device)
            for subject in range(args.sub_num):
                extract_subject_features(args, subject, seed)
