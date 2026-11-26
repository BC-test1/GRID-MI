"""Select manuscript baseline subsets from the shared frozen candidate features.

The original feature-level adaptations and their default hyperparameters are
retained. Random selection remains inside the downstream fine-tuning routines.
"""
import argparse
from pathlib import Path
import paths
from selection_io import BASELINES, index_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=[m for m in BASELINES if m != 'random'], required=True)
    parser.add_argument('--model', choices=['cbramod', 'mirepnet'], default='cbramod')
    parser.add_argument('--mode', choices=['within', 'cross'], required=True)
    parser.add_argument(
        '--datasets',
        nargs='+',
        choices=['BNCI2014_001', 'BNCI2014_001-4', 'BNCI2014_004', 'BNCI2015_001'],
        required=True,
    )
    parser.add_argument('--num-exp', type=int, default=10)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.num_exp < 1:
        parser.error('--num-exp must be positive')
    import torch
    from baselines import feature_baselines, activeft
    from random_utils import set_seed

    device = args.device
    if device == 'auto':
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA selection requested but CUDA is unavailable; pass --device cpu')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    module = activeft if args.method == 'activeft' else feature_baselines
    options = module.build_arg_parser().parse_args([])
    options.model = args.model
    options.subject_mode = args.mode
    options.device = device
    options.baseline_method = args.method
    options.output_dir = str(index_root(args.model, args.method))
    features = paths.feature_root(args.model)
    options.feature_path = str(features)
    percents = [30, 10, 5, 2, 1] if args.mode == 'cross' else [30, 10, 5]
    for dataset in args.datasets:
        options.dataset_name = dataset
        options.num_classes = 4 if dataset == 'BNCI2014_001-4' else 2
        for subject in range(12 if dataset == 'BNCI2015_001' else 9):
            for seed in range(666, 666 + args.num_exp):
                options.train_feature_path = str(
                    features
                    / args.mode
                    / dataset
                    / f'{dataset}_{subject}_train_feature_seed{seed}.npy'
                )
                if not Path(options.train_feature_path).is_file():
                    raise FileNotFoundError(options.train_feature_path)
                for percent in percents:
                    options.percent = percent
                    set_seed(seed, device if device.startswith('cuda') else None)
                    module.main(options, subject, seed)


if __name__ == '__main__':
    main()
