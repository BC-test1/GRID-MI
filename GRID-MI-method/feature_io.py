"""Validate the common frozen-feature format before candidate selection."""
import numpy as np


def load_candidate_features(path):
    """Return finite float32 features and nonnegative integer training labels.

    Each row is one candidate trial; the final column is its known class label.
    Row order is preserved so selected indices also address the training pool.
    """
    data = np.load(path, mmap_mode='r', allow_pickle=False)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] < 2:
        raise ValueError(f'Expected a nonempty (trials, features + label) array: {path}')
    if not np.issubdtype(data.dtype, np.number) or np.iscomplexobj(data):
        raise ValueError(f'Feature arrays must contain real numeric values: {path}')
    features = np.ascontiguousarray(data[:, :-1], dtype=np.float32)
    raw_labels = np.asarray(data[:, -1])
    if not np.isfinite(features).all() or not np.isfinite(raw_labels).all():
        raise ValueError(f'Features and labels must be finite: {path}')
    if (raw_labels < 0).any() or (raw_labels >= 2 ** 63).any():
        raise ValueError(f'Labels must be nonnegative int64 class IDs: {path}')
    labels = raw_labels.astype(np.int64)
    if not np.equal(raw_labels, labels).all():
        raise ValueError(f'Labels must be integers; fractional labels cannot be truncated: {path}')
    return features, labels
