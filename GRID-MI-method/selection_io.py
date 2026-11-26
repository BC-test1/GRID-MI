"""Shared names and index-file contracts for GRID-MI and manuscript baselines."""
import json
from pathlib import Path
import paths

# Public CLI name: (training identifier, index directory).
METHODS = {
    'grid_mi': ('grid_mi', 'grid_mi'),
    'random': ('random', None),
    'margin': ('margin', 'margin'),
    'core_set': ('core_set', 'core_set'),
    'learning_loss': ('learning_loss', 'learning_loss'),
    'badge': ('badge', 'badge'),
    'ta_vaal': ('ta_vaal', 'ta_vaal'),
    'alfa_mix': ('alfa_mix', 'alfa_mix'),
    'activeft': ('activeft', 'activeft'),
    'bilaf': ('bilaf', 'bilaf'),
}
BASELINES = tuple(name for name in METHODS if name != 'grid_mi')
TRAINING_METHODS = [entry[0] for entry in METHODS.values()]


def index_root(model, method):
    """Resolve a method's runtime index root; Random samples inside fine-tuning."""
    folder = METHODS[method][1]
    if folder is None:
        raise ValueError('Random does not use saved selection indices')
    model_folder = {'cbramod': 'cbramod', 'mirepnet': 'mirepnet'}[model]
    return Path(paths.RUNTIME_ROOT) / 'indices' / model_folder / folder


def index_path(model, training_method, mode, dataset, subject, percent, seed, temperature=0.04):
    """Build the canonical selection filename, including ActiveFT temperature."""
    method = next((key for key, value in METHODS.items() if value[0] == training_method), None)
    if method is None:
        raise ValueError(f'Unknown selection method: {training_method}')
    percent_text = format(float(percent), 'g')
    suffix = f'_temperature{temperature}' if method == 'activeft' else ''
    filename = (
        f'{training_method}_{dataset}_{subject}_idx_percent_{percent_text}{suffix}_seed{seed}.json'
    )
    return index_root(model, method) / mode / dataset / filename


def load_selected_indices(
    model, method, mode, dataset, subject, percent, seed, pool_size, temperature=0.04
):
    """Read unique zero-based D_train indices and check the requested budget."""
    path = index_path(model, method, mode, dataset, subject, percent, seed, temperature)
    with path.open(encoding='utf-8') as stream:
        indices = json.load(stream)
    classes = 4 if dataset == 'BNCI2014_001-4' else 2
    expected = min(pool_size, max(classes, int(pool_size * float(percent) * 0.01)))
    if not isinstance(indices, list) or any(
        type(i) is not int or not 0 <= i < pool_size for i in indices
    ):
        raise ValueError(f'Invalid candidate-row indices: {path}')
    if len(indices) != expected or len(set(indices)) != expected:
        raise ValueError(f'Expected {expected} unique candidate indices: {path}')
    return indices
