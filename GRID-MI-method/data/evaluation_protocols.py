"""Temporal partitions and Euclidean alignment for within-subject evaluation.

A contiguous circular 80% block forms D_train; the remainder forms D_test.
The EA transform fitted on the complete D_train is applied to both partitions."""

import numpy as np

WITHIN_TRAIN_RATIO = 0.8


def circular_chronological_indices(num_samples, seed, train_ratio=WITHIN_TRAIN_RATIO):
    """Return disjoint candidate/test indices from a circular contiguous temporal split."""
    if num_samples < 2:
        raise ValueError(f'within split needs at least 2 samples, got {num_samples}')
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f'train_ratio must be in (0, 1), got {train_ratio}')
    train_size = int(np.floor(num_samples * train_ratio))
    train_size = min(max(train_size, 1), num_samples - 1)
    start = int(np.random.RandomState(int(seed)).randint(0, num_samples))
    circular_order = (start + np.arange(num_samples, dtype=np.int64)) % num_samples
    train_indices = circular_order[:train_size]
    test_indices = circular_order[train_size:]
    return (train_indices, test_indices, start)


def circular_chronological_split(dataset, seed, train_ratio=WITHIN_TRAIN_RATIO, context=''):
    """Split a time-ordered session without shuffling individual trials."""
    from torch.utils.data import Subset

    (train_indices, test_indices, start) = circular_chronological_indices(
        len(dataset), seed, train_ratio
    )
    prefix = f'{context} ' if context else ''
    print(
        f'[WITHIN_SPLIT] {prefix}seed={seed}, total={len(dataset)}, start={start}, train={len(train_indices)}, test={len(test_indices)}, train_range={train_indices[0]}->{train_indices[-1]}, test_range={test_indices[0]}->{test_indices[-1]}',
        flush=True,
    )
    return (Subset(dataset, train_indices.tolist()), Subset(dataset, test_indices.tolist()))


def dataset_to_numpy(dataset):
    """Materialize a dataset in its current index order."""
    import torch

    samples = []
    labels = []
    for index in range(len(dataset)):
        (sample, label) = dataset[index]
        samples.append(
            sample.detach().cpu().numpy() if torch.is_tensor(sample) else np.asarray(sample)
        )
        labels.append(label.detach().cpu() if torch.is_tensor(label) else torch.as_tensor(label))
    return (np.stack(samples).astype(np.float32, copy=False), torch.stack(labels))


def fit_ea_matrix(data):
    """Estimate the EA transform from the supplied fitting population.
    
    Within-subject callers pass the complete candidate pool, not the selected
    fine-tuning subset and not the test partition."""
    from scipy.linalg import fractional_matrix_power

    data = np.asarray(data)
    if data.ndim != 3:
        raise ValueError(f'EA expects (samples, channels, time), got {data.shape}')
    covariances = np.stack([np.cov(sample) for sample in data], axis=0)
    reference_covariance = covariances.mean(axis=0)
    matrix = fractional_matrix_power(reference_covariance, -0.5)
    matrix = np.real_if_close(matrix)
    matrix += 1e-08 * np.eye(matrix.shape[0])
    return matrix.astype(np.float32)


def apply_ea_matrix(data, matrix):
    """Apply a fixed channel transform to (trials, channels, time), without refitting."""
    data = np.asarray(data, dtype=np.float32)
    return np.einsum('ij,njt->nit', matrix, data, optimize=True).astype(np.float32)


def ea_align_train_test(train_dataset, test_dataset):
    """Fit EA on the complete D_train and apply the same transform to both partitions."""
    import torch
    from torch.utils.data import TensorDataset

    (train_data, train_labels) = dataset_to_numpy(train_dataset)
    (test_data, test_labels) = dataset_to_numpy(test_dataset)
    matrix = fit_ea_matrix(train_data)
    train_data = apply_ea_matrix(train_data, matrix)
    test_data = apply_ea_matrix(test_data, matrix)
    return (
        TensorDataset(torch.from_numpy(train_data), train_labels),
        TensorDataset(torch.from_numpy(test_data), test_labels),
        matrix,
    )
