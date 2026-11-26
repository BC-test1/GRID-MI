"""MIRepNet Euclidean alignment and channel-template interpolation.

Shared by frozen-feature extraction and fine-tuning. Callers choose the EA
fitting population: cross-subject extraction uses all source candidates,
whereas original cross-subject fine-tuning fits on the selected subset S.
Within-subject callers reuse the transform fitted on the complete training split.
"""
import numpy as np
import torch
from torch.utils.data import TensorDataset
from scipy.linalg import fractional_matrix_power
from scipy.spatial.distance import cdist
from data.channel_templates import (
    CHANNEL_POSITIONS,
    MIREPNET_CHANNEL_NAMES,
    BNCI2014001_CHANNEL_NAMES,
    BNCI2014004_CHANNEL_NAMES,
    BNCI2015001_CHANNEL_NAMES,
)
from data.evaluation_protocols import apply_ea_matrix, dataset_to_numpy, fit_ea_matrix


def pad_missing_channels_diff(x, target_channels, actual_channels):
    """Map (B, recorded_channels, time) trials to the MIRepNet channel template.

    Recorded channels are copied; missing channels use normalized inverse-distance
    weights from the fixed scalp coordinates. Trial order is unchanged.
    """
    (B, C, T) = x.shape
    num_target = len(target_channels)
    existing_pos = np.array([CHANNEL_POSITIONS[ch] for ch in actual_channels])
    target_pos = np.array([CHANNEL_POSITIONS[ch] for ch in target_channels])
    W = np.zeros((num_target, C))
    for (i, (target_ch, pos)) in enumerate(zip(target_channels, target_pos)):
        if target_ch in actual_channels:
            src_idx = actual_channels.index(target_ch)
            W[i, src_idx] = 1.0
        else:
            dist = cdist([pos], existing_pos)[0]
            weights = 1 / (dist + 1e-06)
            weights /= weights.sum()
            W[i] = weights
    padded = np.zeros((B, num_target, T))
    for b in range(B):
        padded[b] = W @ x[b]
    return padded


def euclidean_align(x):
    """
    Fit and apply the original MIRepNet inverse-square-root mean covariance.

    This historical routine has no diagonal offset, unlike the dataset-level
    CBraMod EA helper; keeping that difference preserves the original numerics.

    Parameters
    ----------
    x : numpy array
        data of shape (num_samples, num_channels, num_time_samples)

    Returns
    ----------
    XEA : numpy array
        data of shape (num_samples, num_channels, num_time_samples)
    """
    cov = np.zeros((x.shape[0], x.shape[1], x.shape[1]))
    for i in range(x.shape[0]):
        cov[i] = np.cov(x[i])
    refEA = np.mean(cov, 0)
    sqrtRefEA = fractional_matrix_power(refEA, -0.5)
    XEA = np.zeros(x.shape)
    for i in range(x.shape[0]):
        XEA[i] = np.dot(sqrtRefEA, x[i])
    return XEA


def process_and_replace_loader(
    loader, ischangechn, dataset, ea_matrix=None, return_ea_matrix=False
):
    """Apply EA and optional channel-template mapping while preserving sample order.
    
    A supplied ea_matrix is reused without refitting. Otherwise, covariance
    statistics are estimated from this loader's dataset; callers determine the
    fitting population. Labels are carried through without entering the EA fit."""
    (data_np, labels_tensor) = dataset_to_numpy(loader.dataset)
    if ea_matrix is None and (not return_ea_matrix):
        processed_data = euclidean_align(data_np).astype(np.float32)
    else:
        if ea_matrix is None:
            ea_matrix = fit_ea_matrix(data_np)
        processed_data = apply_ea_matrix(data_np, ea_matrix)
    if ischangechn:
        if dataset == 'BNCI2014_001':
            channels_names = BNCI2014001_CHANNEL_NAMES
        elif dataset == 'BNCI2014_004':
            channels_names = BNCI2014004_CHANNEL_NAMES
        elif dataset == 'BNCI2014_001-4':
            channels_names = BNCI2014001_CHANNEL_NAMES
        elif dataset == 'BNCI2015_001':
            channels_names = BNCI2015001_CHANNEL_NAMES
        else:
            raise ValueError(f'Unsupported MI dataset: {dataset}')
        processed_data = pad_missing_channels_diff(
            processed_data, MIREPNET_CHANNEL_NAMES, channels_names
        )
    new_dataset = TensorDataset(torch.from_numpy(processed_data).float(), labels_tensor)
    loader_args = {
        'batch_size': loader.batch_size,
        'num_workers': loader.num_workers,
        'pin_memory': loader.pin_memory,
        'drop_last': loader.drop_last,
        'shuffle': isinstance(loader.sampler, torch.utils.data.RandomSampler),
    }
    new_loader = torch.utils.data.DataLoader(new_dataset, **loader_args)
    if return_ea_matrix:
        return (new_loader, ea_matrix)
    return new_loader
