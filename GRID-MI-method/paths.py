"""Portable paths for data, pretrained weights, and runtime artifacts.

Environment overrides keep machine-specific paths outside the source code."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def _path(name, default):
    return str(Path(os.environ.get(name, default)).expanduser().resolve())


RUNTIME_ROOT = _path('GRID_MI_RUNTIME_ROOT', REPO_ROOT / 'work')
DATA_ROOT = _path('GRID_MI_DATA_ROOT', Path(RUNTIME_ROOT) / 'datasets')
MIREPNET_WEIGHTS = _path('GRID_MI_MIREPNET_WEIGHTS', REPO_ROOT / 'checkpoints' / 'mirepnet.pth')
CBRAMOD_WEIGHTS = _path('GRID_MI_CBRAMOD_WEIGHTS', REPO_ROOT / 'checkpoints' / 'cbramod.pth')


def feature_root(model):
    """Return the shared frozen-feature directory for a canonical backbone ID."""
    if model not in {'cbramod', 'mirepnet'}:
        raise ValueError(f'Unknown backbone: {model}')
    return Path(RUNTIME_ROOT) / 'features' / model
