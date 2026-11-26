"""Retrieve public MI datasets through MOABB using the experiment defaults.

This stage exports recordings and labels; EEGDataset constructs each task and
applies the dataset-specific trial selection, cropping, and resampling."""
import sys as _sys
from pathlib import Path as _Path

_repo_root = _Path(__file__).resolve().parents[1]
if str(_repo_root) not in _sys.path:
    _sys.path.insert(0, str(_repo_root))
import paths as _paths
import os
import moabb
import numpy as np
from moabb.datasets import BNCI2014_001, BNCI2014_004, BNCI2015_001
from moabb.paradigms import MotorImagery


def dataset_to_file(dataset_name, data_save):
    """Export MOABB trials as X.npy, labels.npy and row-aligned meta.csv.

    Preserve MOABB subject/session/trial order because downstream task indexing
    assumes that layout. With data_save=False, return channel information only.
    """
    moabb.set_log_level('ERROR')
    if dataset_name == 'BNCI2014_001':
        dataset = BNCI2014_001()
        paradigm = MotorImagery(n_classes=4)
    elif dataset_name == 'BNCI2014_004':
        dataset = BNCI2014_004()
        paradigm = MotorImagery(n_classes=2)
    elif dataset_name == 'BNCI2015_001':
        dataset = BNCI2015_001()
        paradigm = MotorImagery(n_classes=2)
    else:
        raise ValueError(f'Unsupported MI dataset: {dataset_name}')
    if data_save:
        print('preparing data...')
        (X, labels, meta) = paradigm.get_data(dataset=dataset, subjects=dataset.subject_list[:])
        (ar_unique, cnts) = np.unique(labels, return_counts=True)
        print('labels:', ar_unique)
        print('Counts:', cnts)
        print(X.shape, labels.shape)
        save_dir = os.path.join(_paths.DATA_ROOT, dataset_name)
        os.makedirs(save_dir, exist_ok=True)
        X_path = os.path.join(save_dir, 'X.npy')
        labels_path = os.path.join(save_dir, 'labels.npy')
        meta_path = os.path.join(save_dir, 'meta.csv')
        np.save(X_path, X)
        np.save(labels_path, labels)
        meta.to_csv(meta_path)
    elif isinstance(paradigm, MotorImagery):
        (X, labels, meta) = paradigm.get_data(
            dataset=dataset, subjects=dataset.subject_list[:], return_epochs=True
        )
        return X.info
