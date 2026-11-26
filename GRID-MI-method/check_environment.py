"""Check stage dependencies, compute device and optional checkpoint fingerprints.

No data are downloaded, no models are trained, and no reports are written.
This preflight does not certify numerical reproduction of manuscript results.
"""
import argparse
import hashlib
import importlib
from pathlib import Path
import sys

import paths

CHECKPOINT_SHA256 = {
    'mirepnet': '432288958007e344a5a84a9ffe9d0e5e5c0cb616aef86c85522375a3f4da9aaf',
    'cbramod': '0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178',
}
STAGE_IMPORTS = {
    'prepare': ('numpy', 'pandas', 'mne', 'moabb'),
    'select': ('numpy', 'scipy', 'sklearn', 'torch', 'threadpoolctl'),
    'features': ('numpy', 'scipy', 'pandas', 'mne', 'sklearn', 'torch', 'einops', 'tqdm'),
    'train': (
        'numpy',
        'scipy',
        'pandas',
        'mne',
        'sklearn',
        'torch',
        'einops',
        'tqdm',
        'threadpoolctl',
    ),
}


def checkpoint_matches(path, model):
    """Check the official file fingerprint without deserializing the checkpoint."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest() == CHECKPOINT_SHA256[model]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['all', *STAGE_IMPORTS], default='all')
    parser.add_argument('--model', choices=['cbramod', 'mirepnet'], default='cbramod')
    parser.add_argument('--device', default='cpu', help='cpu or cuda:<index>')
    parser.add_argument(
        '--check-checkpoint', action='store_true', help='Require the official checkpoint SHA-256'
    )
    args = parser.parse_args()
    stages = list(STAGE_IMPORTS) if args.stage == 'all' else [args.stage]
    errors = []
    print(f'Python {sys.version.split()[0]}')
    if sys.version_info < (3, 9):
        errors.append('Python 3.9 or newer is required by the source syntax and CLI.')
    modules = {}
    for name in dict.fromkeys(name for stage in stages for name in STAGE_IMPORTS[stage]):
        try:
            modules[name] = importlib.import_module(name)
            print(f'OK {name}: {getattr(modules[name], "__version__", "imported")}')
        except Exception as error:
            errors.append(f'{name}: {type(error).__name__}: {error}')
    if 'torch' in modules:
        torch = modules['torch']
        if 'numpy' in modules:
            try:
                # Import success alone does not prove PyTorch/NumPy ABI compatibility.
                sample = modules['numpy'].zeros(1, dtype='float32')
                torch.from_numpy(sample).numpy()
                print('OK PyTorch/NumPy tensor conversion')
            except Exception as error:
                errors.append(f'PyTorch/NumPy conversion: {type(error).__name__}: {error}')
        try:
            device = torch.device(args.device)
            if device.type not in {'cpu', 'cuda'}:
                raise ValueError('Only CPU and CUDA are supported.')
            if device.type == 'cuda':
                # Allocation detects driver/context failures as well as invalid indices.
                torch.empty(1, device=device)
            print(f'OK device: {device}; PyTorch CUDA build: {torch.version.cuda}')
            if device.type != 'cuda' and any(s in stages for s in ('features', 'train')):
                errors.append(
                    'The published extraction/fine-tuning entry points require --device cuda:<index>.'
                )
        except Exception as error:
            errors.append(f'device: {type(error).__name__}: {error}')
    if args.check_checkpoint:
        path = paths.CBRAMOD_WEIGHTS if args.model == 'cbramod' else paths.MIREPNET_WEIGHTS
        if not Path(path).is_file():
            errors.append(
                f'Missing {args.model} checkpoint; set GRID_MI_{args.model.upper()}_WEIGHTS.'
            )
        elif not checkpoint_matches(path, args.model):
            errors.append(f'{args.model} SHA-256 differs from the official reference checkpoint.')
        else:
            print(f'OK {args.model}: official checkpoint SHA-256 matches')
    for error in errors:
        print(f'FAIL {error}')
    print('Preflight passed.' if not errors else f'Preflight failed: {len(errors)} issue(s).')
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
