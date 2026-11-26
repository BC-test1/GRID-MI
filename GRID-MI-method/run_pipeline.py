"""Coordinate preprocessing, frozen-feature extraction, selection, and fine-tuning.

Within-subject evaluation uses temporal partitions of one subject. Cross-subject
evaluation uses leave-one-subject-out (LOSO) testing. All stages share dataset,
seed, model, and path settings so selected indices refer to the same trial order."""
import argparse
import subprocess
import sys
import paths
from selection_io import METHODS, BASELINES, index_root

DATASETS = ('BNCI2014_001', 'BNCI2014_001-4', 'BNCI2014_004', 'BNCI2015_001')
SUBJECTS = dict(zip(DATASETS, (9, 9, 9, 12)))


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--stage', choices=['all', 'prepare', 'features', 'select', 'train'], default='all'
    )
    parser.add_argument('--model', choices=['cbramod', 'mirepnet'], default='cbramod')
    parser.add_argument(
        '--methods',
        nargs='+',
        choices=[*METHODS, 'baselines', 'all'],
        default=['grid_mi'],
        help='Selection methods; baselines runs all nine manuscript baselines',
    )
    parser.add_argument('--mode', choices=['within', 'cross', 'both'], default='both')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--num-exp', type=positive, default=10)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--selection-device', choices=['cpu', 'cuda', 'auto'], default='auto')
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print commands without downloads, training or writes',
    )
    args = parser.parse_args()
    methods = []
    for method in args.methods:
        expanded = (
            list(METHODS)
            if method == 'all'
            else list(BASELINES)
            if method == 'baselines'
            else [method]
        )
        methods.extend(item for item in expanded if item not in methods)
    root = paths.REPO_ROOT
    features = paths.feature_root(args.model)
    # Selection and fine-tuning resolve the same candidate-row index files.
    indices = index_root(args.model, 'grid_mi')
    modes = ['within', 'cross'] if args.mode == 'both' else [args.mode]
    stages = ['prepare', 'features', 'select', 'train'] if args.stage == 'all' else [args.stage]

    def run(script, options):
        command = [sys.executable, '-B', str(root / script), *map(str, options)]
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=root, check=True)

    if 'prepare' in stages:
        sources = list(
            dict.fromkeys('BNCI2014_001' if d == 'BNCI2014_001-4' else d for d in args.datasets)
        )
        run('prepare_data.py', ['--datasets', *sources])
    for mode in modes:
        if 'features' in stages:
            common = [
                '--subject_mode',
                mode,
                '--num_exp',
                args.num_exp,
                '--datasets',
                *args.datasets,
            ]
            if args.model == 'cbramod':
                run(
                    'features/extract_features_cbramod.py',
                    [*common, '--cuda', args.device, '--feature_path', features],
                )
            else:
                run(
                    'features/extract_features_mirepnet.py',
                    [*common, '--device', f'cuda:{args.device}', '--output_dir', features],
                )
        if 'select' in stages and 'grid_mi' in methods:
            for dataset in args.datasets:
                for seed in range(666, 666 + args.num_exp):
                    for subject in range(SUBJECTS[dataset]):
                        feature = (
                            features
                            / mode
                            / dataset
                            / f'{dataset}_{subject}_train_feature_seed{seed}.npy'
                        )
                        run(
                            'select_grid_mi.py',
                            [
                                '--train_feature_path',
                                feature,
                                '--dataset_name',
                                dataset,
                                '--subject_mode',
                                mode,
                                '--subject',
                                subject,
                                '--seed',
                                seed,
                                '--percent',
                                30,
                                '--device',
                                args.device,
                                '--selection_device',
                                args.selection_device,
                                '--output_dir',
                                indices,
                            ],
                        )
        if 'select' in stages:
            selection_device = 'cpu' if args.selection_device == 'cpu' else f'cuda:{args.device}'
            if args.selection_device == 'auto' and not args.dry_run:
                import torch

                selection_device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
            for method in methods:
                if method == 'random':
                    print(
                        'Random samples uniformly inside fine-tuning; no selection index files.',
                        flush=True,
                    )
                elif method != 'grid_mi':
                    run(
                        'select_baselines.py',
                        [
                            '--method',
                            method,
                            '--model',
                            args.model,
                            '--mode',
                            mode,
                            '--datasets',
                            *args.datasets,
                            '--num-exp',
                            args.num_exp,
                            '--device',
                            selection_device,
                        ],
                    )
        if 'train' in stages:
            script = 'finetune_cbramod.py' if args.model == 'cbramod' else 'finetune_mirepnet.py'
            for method in methods:
                for dataset in args.datasets:
                    run(
                        f'training/{script}',
                        [
                            '--subject_mode',
                            mode,
                            '--num_exp',
                            args.num_exp,
                            '--device',
                            args.device,
                            '--sample_mode',
                            METHODS[method][0],
                            '--only_dataset',
                            dataset,
                        ],
                    )


if __name__ == '__main__':
    main()
