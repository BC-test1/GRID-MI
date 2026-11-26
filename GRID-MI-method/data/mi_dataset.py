"""Construct MI tasks from public recordings while preserving trial order.

Dataset-specific indexing defines the trials available to the evaluation
protocol. Temporal splitting and subset selection occur downstream. EA denotes
Euclidean alignment; its fitting population is determined by the caller."""
import sys as _sys
from pathlib import Path as _Path

_repo_root = _Path(__file__).resolve().parents[1]
if str(_repo_root) not in _sys.path:
    _sys.path.insert(0, str(_repo_root))
import paths as _paths
import numpy as np
import mne
from sklearn import preprocessing
from torch.utils.data import Dataset
import torch
import warnings
from scipy.linalg import fractional_matrix_power

mne.set_log_level('CRITICAL', return_old_level=False)
warnings.filterwarnings('ignore', category=UserWarning, module='mne')
warnings.filterwarnings('ignore', category=FutureWarning, module='mne')


def euclidean_align(x, ref=False):
    """Fit an EA transform from the supplied trials and align those same trials.
    
    The caller controls whether these are source-subject or target-subject data."""
    cov = np.zeros((x.shape[0], x.shape[1], x.shape[1]))
    for i in range(x.shape[0]):
        cov[i] = np.cov(x[i])
    refEA = np.mean(cov, 0)
    sqrtRefEA = fractional_matrix_power(refEA, -0.5) + 1e-08 * np.eye(x.shape[1])
    XEA = np.zeros(x.shape)
    for i in range(x.shape[0]):
        XEA[i] = np.dot(sqrtRefEA, x[i])
    if ref:
        return (XEA, sqrtRefEA)
    else:
        return XEA


class EEGDataset(Dataset):

    """Materialize an ordered MI task for the subject IDs in args.sub.
    
    Returns tensors shaped (channels, time) with integer class labels. This
    class does not select the fine-tuning subset or define the held-out split.
    Subject IDs are zero-based positions in the prepared recordings; the
    caller's subject order determines the concatenated candidate-row order.
    All supported tasks return 1000 time samples per trial at 250 Hz.
    """

    def __init__(self, args=None):
        self.dataset_name = args.dataset_name
        self.args = args
        if self.dataset_name == 'BNCI2014_001-4':
            X = np.load(_paths.DATA_ROOT + '/' + 'BNCI2014_001' + '/X.npy')
            y = np.load(_paths.DATA_ROOT + '/' + 'BNCI2014_001' + '/labels.npy')
        else:
            X = np.load(_paths.DATA_ROOT + '/' + self.dataset_name + '/X.npy')
            y = np.load(_paths.DATA_ROOT + '/' + self.dataset_name + '/labels.npy')
        print('original data shape:', X.shape, 'labels shape:', y.shape)
        # Preserve the original row-order assumption: the first 120 trials per subject.
        if self.dataset_name == 'BNCI2014_004':
            self.paradigm = 'MI'
            self.num_subjects = len(self.args.sub)
            self.sample_rate = 250
            trials_arr = np.array(
                [
                    [120, 120, 160, 160, 160],
                    [120, 120, 160, 120, 160],
                    [120, 120, 160, 160, 160],
                    [120, 140, 160, 160, 160],
                    [120, 140, 160, 160, 160],
                    [120, 120, 160, 160, 160],
                    [120, 120, 160, 160, 160],
                    [160, 120, 160, 160, 160],
                    [120, 120, 160, 160, 160],
                ]
            )
            subject_indices = {
                0: np.arange(120) + np.sum(trials_arr[:0, :]),
                1: np.arange(120) + np.sum(trials_arr[:1, :]),
                2: np.arange(120) + np.sum(trials_arr[:2, :]),
                3: np.arange(120) + np.sum(trials_arr[:3, :]),
                4: np.arange(120) + np.sum(trials_arr[:4, :]),
                5: np.arange(120) + np.sum(trials_arr[:5, :]),
                6: np.arange(120) + np.sum(trials_arr[:6, :]),
                7: np.arange(120) + np.sum(trials_arr[:7, :]),
                8: np.arange(120) + np.sum(trials_arr[:8, :]),
            }
            indices = []
            for subject_id in self.args.sub:
                indices.append(subject_indices[subject_id])
            indices = np.concatenate(indices, axis=0)
            X = X[indices]
            y = y[indices]
            X_resampled = X[:, :, :1000]
            self.sample_rate = 250
            X = X_resampled
        # Construct the left-/right-hand task from the four-class source recordings.
        elif self.dataset_name == 'BNCI2014_001':
            self.paradigm = 'MI'
            self.num_subjects = len(self.args.sub)
            self.sample_rate = 250
            subject_indices = {
                0: np.arange(288) + 576 * 0,
                1: np.arange(288) + 576 * 1,
                2: np.arange(288) + 576 * 2,
                3: np.arange(288) + 576 * 3,
                4: np.arange(288) + 576 * 4,
                5: np.arange(288) + 576 * 5,
                6: np.arange(288) + 576 * 6,
                7: np.arange(288) + 576 * 7,
                8: np.arange(288) + 576 * 8,
            }
            indices = []
            for subject_id in self.args.sub:
                indices.append(subject_indices[subject_id])
            indices = np.concatenate(indices, axis=0)
            X = X[indices]
            y = y[indices]
            indices = []
            for i in range(len(y)):
                if y[i] in ['left_hand', 'right_hand']:
                    indices.append(i)
            X = X[indices]
            y = y[indices]
            X_resampled = X[:, :, :1000]
            X = X_resampled
            y[np.where(y == 'left_hand')] = 0
            y[np.where(y == 'right_hand')] = 1
            y = y.astype(int)
        # Keep all four MI classes from the same source-session trial block.
        elif self.dataset_name == 'BNCI2014_001-4':
            self.paradigm = 'MI'
            self.num_subjects = len(self.args.sub)
            self.sample_rate = 250
            subject_indices = {
                0: np.arange(288) + 576 * 0,
                1: np.arange(288) + 576 * 1,
                2: np.arange(288) + 576 * 2,
                3: np.arange(288) + 576 * 3,
                4: np.arange(288) + 576 * 4,
                5: np.arange(288) + 576 * 5,
                6: np.arange(288) + 576 * 6,
                7: np.arange(288) + 576 * 7,
                8: np.arange(288) + 576 * 8,
            }
            indices = []
            for subject_id in self.args.sub:
                indices.append(subject_indices[subject_id])
            indices = np.concatenate(indices, axis=0)
            X = X[indices]
            y = y[indices]
            X_resampled = X[:, :, :1000]
            X = X_resampled
        elif self.dataset_name == 'BNCI2015_001':
            self.paradigm = 'MI'
            self.num_subjects = len(self.args.sub)
            sample_rate = 512
            subject_indices = {
                0: np.arange(200) + 400 * 0,
                1: np.arange(200) + 400 * 1,
                2: np.arange(200) + 400 * 2,
                3: np.arange(200) + 400 * 3,
                4: np.arange(200) + 400 * 4,
                5: np.arange(200) + 400 * 5,
                6: np.arange(200) + 400 * 6,
                7: np.arange(200) + 400 * 7 + 600 * 0,
                8: np.arange(200) + 400 * 7 + 600 * 1,
                9: np.arange(200) + 400 * 7 + 600 * 2,
                10: np.arange(200) + 400 * 7 + 600 * 3,
                11: np.arange(200) + 400 * 7 + 600 * 4,
            }
            indices = []
            for subject_id in self.args.sub:
                indices.append(subject_indices[subject_id])
            indices = np.concatenate(indices, axis=0)
            X = X[indices]
            y = y[indices]
            target_sample_rate = 250
            X_resampled = np.zeros(
                (X.shape[0], X.shape[1], int(X.shape[2] * target_sample_rate / sample_rate))
            )
            for i in range(X.shape[0]):
                trial_data = X[i]
                info = mne.create_info(
                    ch_names=[f'ch{j}' for j in range(X.shape[1])],
                    sfreq=sample_rate,
                    ch_types='eeg',
                    verbose=False,
                )
                raw = mne.io.RawArray(trial_data, info)
                raw.resample(target_sample_rate, npad='auto')
                X_resampled[i] = raw.get_data()
            # Preserve the original 250-Hz, 1000-sample MI window after resampling.
            X = X_resampled[:, :, 125:1125]
        else:
            raise ValueError(f'Unsupported MI dataset: {self.dataset_name}')
        le = preprocessing.LabelEncoder()
        y = le.fit_transform(y)
        print('preprocessed data shape:', X.shape, 'preprocessed labels shape:', y.shape)
        if args.model == 'cbramod':
            X = X / 100
            # Within-subject EA must wait until D_train and D_test are separated.
            if getattr(args, 'defer_ea', False):
                print('Scaled by 1/100; defer EA until after the within-subject split.')
            else:
                X = euclidean_align(X)
                print('Scaled by 1/100 and aligned using the supplied subject pool.')
        else:
            print('MIRepNet alignment and channel mapping are applied by the caller.')
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        sample = self.X[idx]
        label = self.y[idx]
        sample = torch.from_numpy(sample).float()
        label = torch.tensor(label).long()
        return (sample, label)
