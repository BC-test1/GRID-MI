"""GRID-MI: global-label-guided active fine-tuning for labeled MI data.

Terminology follows Section III of the manuscript: global-label reference
model, dynamic model, representativeness, informativeness, diversity, and
class-proportional quotas. Only the candidate pool D_train enters selection;
the held-out test set D_test is reserved for downstream evaluation.
SelectionMLP is used for both reference and dynamic models; its training
population determines its role.
"""
import argparse
from feature_io import load_candidate_features


import gc


import json


import os


import re


import warnings


import numpy as np


from sklearn import set_config


from sklearn.linear_model import SGDClassifier


from sklearn.model_selection import StratifiedKFold


from sklearn.preprocessing import StandardScaler


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None


try:
    from random_utils import set_seed
except ImportError:

    def set_seed(seed, device=None):
        np.random.seed(seed)


try:
    import threadpoolctl
except ImportError:
    threadpoolctl = None


EPS = 1e-10


REFERENCE_EPOCHS = 80


MLP_LR = 1e-3


MLP_WEIGHT_DECAY = 1e-4


MLP_BATCH_SIZE = 64


MLP_HIDDEN_DIM = 128


DYNAMIC_INITIAL_EPOCHS = 40


DYNAMIC_UPDATE_EPOCHS = 8


SELECTION_SEED = 0


DATASET_SUBJECT_COUNTS = {
    "BNCI2014_001": 9,
    "BNCI2014_001-4": 9,
    "BNCI2014_004": 9,
    "BNCI2015_001": 12,
}


DATASET_SAMPLES_PER_SUBJECT = {
    "BNCI2014_001": 144,
    "BNCI2014_001-4": 288,
    "BNCI2014_004": 120,
    "BNCI2015_001": 200,
}


def setup_cpu_environment(cpu_threads=4, max_processes=1, memory_mb=1024):
    global _THREADPOOL_LIMITER
    os.environ.update(
        {
            "OMP_NUM_THREADS": str(cpu_threads),
            "MKL_NUM_THREADS": str(cpu_threads),
            "OPENBLAS_NUM_THREADS": str(cpu_threads),
            "VECLIB_MAXIMUM_THREADS": str(cpu_threads),
            "NUMEXPR_NUM_THREADS": str(cpu_threads),
            "LOKY_MAX_CPU_COUNT": str(max_processes),
            "JOBLIB_START_METHOD": "spawn",
            "SKLEARN_WORKING_MEMORY": str(memory_mb),
            "TF_NUM_INTRAOP_THREADS": str(cpu_threads),
            "TF_NUM_INTEROP_THREADS": "1",
            "TF_CPP_MIN_LOG_LEVEL": "2",
        }
    )
    if torch is not None and hasattr(torch, "set_num_threads"):
        try:
            torch.set_num_threads(cpu_threads)
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    set_config(assume_finite=True, working_memory=memory_mb, display="text")
    if threadpoolctl is not None:
        try:
            if hasattr(threadpoolctl, "ThreadpoolController"):
                controller = threadpoolctl.ThreadpoolController()
                controller.limit(limits=cpu_threads, user_api="blas")
                controller.limit(limits=cpu_threads, user_api="openmp")
            else:
                _THREADPOOL_LIMITER = threadpoolctl.threadpool_limits(limits=cpu_threads)
        except Exception as error:
            print(
                f"threadpoolctl limit unavailable ({type(error).__name__}); "
                "using environment thread limits",
                flush=True,
            )
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)


def release_memory():
    gc.collect()
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def _resolve_torch_device(args):
    if getattr(args, "force_cpu_dynamic", False):
        return torch.device("cpu")
    if getattr(args, "selection_device", "auto") == "cpu":
        return torch.device("cpu")
    device_arg = args.device if hasattr(args, "device") else "cuda:0"
    if isinstance(device_arg, (list, tuple)):
        device_arg = device_arg[0] if device_arg else "cuda:0"
    device_arg = str(device_arg)

    if not torch.cuda.is_available():
        if getattr(args, 'selection_device', 'auto') == 'cuda':
            raise RuntimeError('CUDA selection was requested but is unavailable; use cpu or auto.')
        return torch.device("cpu")
    if device_arg.startswith("cuda"):
        return torch.device(device_arg)
    return torch.device(f"cuda:{device_arg}")


def _true_label_margin(probs, labels):
    """Return true-class confidence minus the strongest competing-class confidence."""
    probs = np.asarray(probs, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if probs.ndim != 2 or len(probs) != len(labels):
        raise ValueError(f"probs shape {probs.shape} is incompatible with {len(labels)} labels")
    if probs.shape[1] < 2:
        return np.zeros(len(labels), dtype=np.float32)

    row_ids = np.arange(len(labels), dtype=np.int64)
    true_prob = probs[row_ids, labels]
    other_probs = probs.copy()
    other_probs[row_ids, labels] = -np.inf
    strongest_other = np.max(other_probs, axis=1)
    return np.clip(true_prob - strongest_other, -1.0, 1.0).astype(np.float32)


def _true_label_symmetric_margin_score(probs, labels):
    """Compute I_i^(0) = 1 - |q_i - max_{c != y_i} q_{i,c}|, Eq. (7).

    This reference-based initialization score precedes the first dynamic model.
    """
    true_margin = _true_label_margin(probs, labels)
    return np.clip(1.0 - np.abs(true_margin), 0.0, 1.0).astype(np.float32)


def _compute_class_centers(features, labels, num_classes):
    """Compute l2-normalized global class centroids from the candidate pool."""
    labels = np.asarray(labels, dtype=np.int64)
    centers = np.zeros((num_classes, features.shape[1]), dtype=np.float32)
    global_center = np.mean(features, axis=0)

    for cls in range(num_classes):
        cls_ids = np.where(labels == cls)[0]
        if cls_ids.size == 0:
            centers[cls] = global_center
        else:
            centers[cls] = np.mean(features[cls_ids], axis=0)

    return centers.astype(np.float32)


def _leave_group_out_class_center_representativeness(features, labels, groups, num_classes):
    """Return shifted similarities to global and other-subject class centroids.
    
    The caller takes their geometric mean to obtain R_i in Eq. (2). With one
    subject, both terms use the global class centroid. Missing other-subject
    class support also falls back to that centroid."""
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups, dtype=np.int64).reshape(-1)
    if len(groups) != len(labels):
        raise ValueError(f"groups has {len(groups)} entries, expected {len(labels)}")

    global_centers = _compute_class_centers(features, labels, num_classes)
    global_centers /= np.linalg.norm(global_centers, axis=1, keepdims=True) + EPS
    global_similarity = np.einsum("ij,ij->i", features, global_centers[labels], optimize=True)
    global_repr = np.clip(0.5 * (1.0 + global_similarity), 0.0, 1.0).astype(np.float32)

    unique_groups = np.unique(groups)
    if unique_groups.size <= 1:
        return global_repr, global_repr.copy(), global_centers

    class_sums = np.zeros((num_classes, features.shape[1]), dtype=np.float64)
    class_counts = np.bincount(labels, minlength=num_classes).astype(np.int64)
    for cls in range(num_classes):
        cls_ids = np.flatnonzero(labels == cls)
        if cls_ids.size:
            class_sums[cls] = np.sum(features[cls_ids], axis=0, dtype=np.float64)

    leave_group_out_repr = np.empty(len(labels), dtype=np.float32)
    for group_id in unique_groups:
        group_ids = np.flatnonzero(groups == group_id).astype(np.int64)
        group_labels = labels[group_ids]
        for cls in range(num_classes):
            local_ids = group_ids[group_labels == cls]
            if local_ids.size == 0:
                continue
            other_count = int(class_counts[cls] - local_ids.size)
            if other_count > 0:
                local_sum = np.sum(features[local_ids], axis=0, dtype=np.float64)
                center = (class_sums[cls] - local_sum) / other_count
            else:
                center = global_centers[cls]
            center = np.asarray(center, dtype=np.float32)
            center /= np.linalg.norm(center) + EPS
            similarity = features[local_ids] @ center
            leave_group_out_repr[local_ids] = np.clip(0.5 * (1.0 + similarity), 0.0, 1.0).astype(
                np.float32
            )

    return leave_group_out_repr, global_repr, global_centers


def _initialize_same_class_coverage(features, labels, selected_ids, num_classes):
    """Cache each candidate's maximum similarity to selected same-class samples.
    
    Diversity is D_i = (1 - coverage_i) / 2, as in Eq. (4)."""
    labels = np.asarray(labels, dtype=np.int64)
    selected_ids = np.asarray(selected_ids, dtype=np.int64)
    coverage = np.full(len(labels), -1.0, dtype=np.float32)

    for cls in range(num_classes):
        cls_ids = np.where(labels == cls)[0]
        if cls_ids.size == 0:
            continue
        cls_selected = selected_ids[labels[selected_ids] == cls]
        if cls_selected.size == 0:
            continue
        sim = features[cls_ids] @ features[cls_selected].T
        coverage[cls_ids] = np.max(sim, axis=1).astype(np.float32)

    coverage[selected_ids] = 1.0
    return coverage


def _update_same_class_coverage(features, labels, coverage, sample_id):
    """Update same-class similarities after adding one sample to the selected subset."""
    cls = int(labels[sample_id])
    cls_ids = np.where(labels == cls)[0]
    if cls_ids.size == 0:
        return coverage
    sim = (features[cls_ids] @ features[sample_id]).astype(np.float32)
    coverage[cls_ids] = np.maximum(coverage[cls_ids], sim)
    coverage[sample_id] = 1.0
    return coverage


def _simple_ird_utility(information, representativeness, diversity):
    """Compute the composite score A_i = R_i * (1 + I_i + D_i), Eq. (1)."""
    information = np.asarray(information, dtype=np.float32)
    representativeness = np.asarray(representativeness, dtype=np.float32)
    diversity = np.asarray(diversity, dtype=np.float32)
    return representativeness * (1.0 + information + diversity)


def _candidate_percentile(values, chosen_value):
    """Return a deterministic mid-rank percentile within one candidate set."""
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0 or not np.isfinite(chosen_value):
        return np.nan
    lower = float(np.sum(values < chosen_value))
    equal = float(np.sum(np.isclose(values, chosen_value, rtol=1e-6, atol=1e-8)))
    return (lower + 0.5 * equal) / float(values.size)


def _fit_full_label_linear_probe(features, labels, num_classes, seed):
    """Fit the legacy linear fallback; this is not the paper's reference MLP."""
    labels = np.asarray(labels, dtype=np.int64)
    observed = np.unique(labels)
    if observed.size < 2:
        probs = np.ones((len(labels), num_classes), dtype=np.float32)
        return probs

    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-3,
        class_weight="balanced",
        max_iter=300,
        tol=1e-3,
        random_state=seed,
        n_jobs=1,
        average=True,
    )
    model.fit(features, labels)

    probs_observed = model.predict_proba(features).astype(np.float32)
    probs = np.full((len(labels), num_classes), EPS, dtype=np.float32)
    for local_id, cls in enumerate(model.classes_.astype(np.int64)):
        if 0 <= cls < num_classes:
            probs[:, cls] = probs_observed[:, local_id]
    probs /= np.sum(probs, axis=1, keepdims=True) + EPS
    return probs


def _predict_full_proba(model, features, num_classes):
    probs_observed = model.predict_proba(features).astype(np.float32)
    probs = np.full((len(features), num_classes), EPS, dtype=np.float32)
    for local_id, cls in enumerate(model.classes_.astype(np.int64)):
        if 0 <= cls < num_classes:
            probs[:, cls] = probs_observed[:, local_id]
    probs /= np.sum(probs, axis=1, keepdims=True) + EPS
    return probs


if nn is not None:

    class SelectionMLP(nn.Module):
        """Lightweight d_f -> 128 -> C MLP for reference and dynamic models.
        
        Its role depends on the training population: OOF training folds for the
        reference model, or the current selected subset for the dynamic model."""

        def __init__(self, input_dim, num_classes):
            super().__init__()
            self._device = torch.device("cpu")
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, MLP_HIDDEN_DIM), nn.LayerNorm(MLP_HIDDEN_DIM), nn.GELU(),
            )
            self.classifier = nn.Linear(MLP_HIDDEN_DIM, num_classes)

        def forward(self, x):
            return self.classifier(self.encoder(x))

        def to_device(self, device):
            self._device = device
            self.to(device)

        @torch.no_grad()
        def predict_outputs(self, features, batch_size=4096):
            self.eval()
            features = np.asarray(features, dtype=np.float32)
            probabilities = []
            hidden = []
            for start in range(0, len(features), batch_size):
                x = torch.as_tensor(
                    features[start : start + batch_size], dtype=torch.float32, device=self._device,
                )
                encoded = self.encoder(x)
                probabilities.append(F.softmax(self.classifier(encoded), dim=-1).cpu().numpy())
                hidden.append(encoded.cpu().numpy())
            return (
                np.concatenate(probabilities, axis=0).astype(np.float32),
                np.concatenate(hidden, axis=0).astype(np.float32),
            )

        @torch.no_grad()
        def predict_proba(self, features):
            probabilities, _ = self.predict_outputs(features)
            return probabilities

        @torch.no_grad()
        def predict_hidden(self, features, batch_size=4096):
            _, hidden = self.predict_outputs(features, batch_size=batch_size)
            return hidden


else:
    SelectionMLP = None


def _fit_or_update_dynamic_model(
    model, features, labels, sample_ids, num_classes, args, seed, initial_encoder_state=None,
):
    """Train or update the dynamic model using only the current selected subset.
    
    Retain model parameters and AdamW state across updates: 40 initial epochs
    and eight epochs per subsequent update in the default configuration."""
    if torch is None or nn is None or SelectionMLP is None:
        return None

    sample_ids = np.asarray(sample_ids, dtype=np.int64)
    if sample_ids.size < 2 or np.unique(labels[sample_ids]).size < 2:
        return model

    device = _resolve_torch_device(args)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    if model is None:
        model = SelectionMLP(features.shape[1], num_classes)
        if initial_encoder_state is not None:
            model.encoder.load_state_dict(initial_encoder_state)
            model.classifier.reset_parameters()
        model.to_device(device)
        epochs = DYNAMIC_INITIAL_EPOCHS
    else:
        if getattr(model, "_selected_optimizer", None) is not None and model._device != device:
            raise ValueError(
                "A dynamic model with persistent optimizer state must stay on its original device"
            )
        model.to_device(device)
        epochs = DYNAMIC_UPDATE_EPOCHS

    train_ids = sample_ids
    x_tensor = torch.as_tensor(features[train_ids], dtype=torch.float32, device=device)
    y_tensor = torch.as_tensor(labels[train_ids], dtype=torch.long, device=device)

    counts = np.bincount(labels[train_ids], minlength=num_classes).astype(np.float32)
    class_weights = np.zeros(num_classes, dtype=np.float32)
    observed = counts > 0
    if np.any(observed):
        class_weights[observed] = 1.0 / np.sqrt(counts[observed])
        class_weights[observed] /= np.mean(class_weights[observed]) + EPS
    class_weight_tensor = torch.as_tensor(class_weights, dtype=torch.float32, device=device)

    # Keep Adam moments local to this selected-set model across pool expansions.
    optimizer = getattr(model, "_selected_optimizer", None)
    optimizer_is_new = optimizer is None
    if optimizer_is_new:
        optimizer = torch.optim.AdamW(model.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
        model._selected_optimizer = optimizer
        model._selected_optimizer_steps = 0
    steps_before = model._selected_optimizer_steps
    batch_size = min(MLP_BATCH_SIZE, max(1, len(train_ids)))
    model.train()

    for _ in range(epochs):
        perm = torch.randperm(len(x_tensor), device=device)
        for start in range(0, len(x_tensor), batch_size):
            idx = perm[start : start + batch_size]
            logits = model(x_tensor[idx])
            loss = F.cross_entropy(logits, y_tensor[idx], weight=class_weight_tensor)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model._selected_optimizer_steps += 1

    print(
        f"Dynamic model optimizer: state={'new' if optimizer_is_new else 'reused'}, "
        f"steps={steps_before}->{model._selected_optimizer_steps}, "
        f"epochs={epochs}, train_samples={len(train_ids)}",
        flush=True,
    )
    return model


def _fit_reference_model(
    features, labels, sample_ids, num_classes, args, seed, bootstrap=False,
):
    """Fit a reference MLP on the supplied training-fold indices.
    
    The default reference-model fit uses 80 epochs and a maximum batch size of 64."""
    if torch is None or nn is None or SelectionMLP is None:
        return None
    sample_ids = np.asarray(sample_ids, dtype=np.int64)
    if len(sample_ids) < 2 or np.unique(labels[sample_ids]).size < 2:
        return None

    train_ids = sample_ids
    if bootstrap and len(sample_ids) > num_classes:
        rng = np.random.default_rng(seed)
        boot_ids = rng.choice(sample_ids, size=len(sample_ids), replace=True)
        if np.unique(labels[boot_ids]).size >= 2:
            train_ids = boot_ids.astype(np.int64)

    device = _resolve_torch_device(args)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)

    model = SelectionMLP(features.shape[1], num_classes)
    model.to_device(device)

    x_tensor = torch.as_tensor(features[train_ids], dtype=torch.float32, device=device)
    y_tensor = torch.as_tensor(labels[train_ids], dtype=torch.long, device=device)

    counts = np.bincount(labels[train_ids], minlength=num_classes).astype(np.float32)
    class_weights = np.zeros(num_classes, dtype=np.float32)
    observed = counts > 0
    if np.any(observed):
        class_weights[observed] = 1.0 / np.sqrt(counts[observed])
        class_weights[observed] /= class_weights[observed].mean() + EPS
    class_weight_tensor = torch.as_tensor(class_weights, dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
    bs = min(MLP_BATCH_SIZE, max(1, len(x_tensor)))
    model.train()

    for _ in range(REFERENCE_EPOCHS):
        perm = torch.randperm(len(x_tensor), device=device)
        for i in range(0, len(x_tensor), bs):
            idx = perm[i : i + bs]
            if len(idx) < 2:
                continue
            logits = model(x_tensor[idx])
            loss = F.cross_entropy(logits, y_tensor[idx], weight=class_weight_tensor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


def _load_sample_groups(args, subject, n_samples):
    """Load source-subject ids, or infer the known contiguous BNCI layout safely."""
    explicit_path = getattr(args, "train_group_path", None)
    candidate_paths = []
    if explicit_path:
        if not os.path.isfile(explicit_path):
            raise FileNotFoundError(f'Subject-group metadata not found: {explicit_path}')
        candidate_paths.append(explicit_path)
    feature_path = getattr(args, "train_feature_path", None)
    if feature_path:
        stem, _ = os.path.splitext(feature_path)
        candidate_paths.append(f"{stem}_subject_ids.npy")
        replaced_path = feature_path.replace("_train_feature_", "_train_subject_ids_")
        if replaced_path != feature_path:
            candidate_paths.append(replaced_path)

    for group_path in dict.fromkeys(candidate_paths):
        if group_path and os.path.exists(group_path):
            groups = np.asarray(np.load(group_path), dtype=np.int64).reshape(-1)
            if len(groups) != n_samples:
                raise ValueError(
                    f"Group metadata length mismatch: {group_path} has {len(groups)}, "
                    f"expected {n_samples}"
                )
            return groups, f"sidecar:{group_path}"

    if getattr(args, "subject_mode", "within") == "within":
        return np.full(n_samples, int(subject), dtype=np.int64), "within-single-subject"

    dataset_name = getattr(args, "dataset_name", "")
    total_subjects = DATASET_SUBJECT_COUNTS.get(dataset_name)
    per_subject = DATASET_SAMPLES_PER_SUBJECT.get(dataset_name)
    if total_subjects is not None and per_subject is not None:
        if not 0 <= int(subject) < total_subjects:
            raise ValueError(
                f"Target subject {subject} is outside [0, {total_subjects - 1}] "
                f"for {dataset_name}"
            )
        source_subjects = [idx for idx in range(total_subjects) if idx != int(subject)]
        if len(source_subjects) * per_subject == n_samples:
            groups = np.repeat(np.asarray(source_subjects, dtype=np.int64), per_subject)
            return groups, f"inferred-contiguous:{per_subject}-per-subject"

    print(
        "Warning: source-subject ids are unavailable or cannot be inferred exactly; "
        "falling back to stratified OOF without subject alignment.",
        flush=True,
    )
    return np.zeros(n_samples, dtype=np.int64), "fallback-single-group"


def _reference_splits(features, labels, groups, num_classes, seed, n_splits=3):
    """Construct reference-model OOF folds grouped by subject or stratified by class.
    
    Use subject-held-out folds when possible. A single-subject pool uses class
    stratification. Small pools can activate explicitly labeled fallback paths."""
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups, dtype=np.int64)
    unique_groups = np.unique(groups)
    all_ids = np.arange(len(labels), dtype=np.int64)

    if unique_groups.size >= 2:
        folds = min(int(n_splits), int(unique_groups.size))
        rng = np.random.default_rng(seed)
        shuffled_groups = unique_groups.copy()
        rng.shuffle(shuffled_groups)
        splits = []
        for held_out_groups in np.array_split(shuffled_groups, folds):
            valid_mask = np.isin(groups, held_out_groups)
            valid_ids = all_ids[valid_mask]
            train_ids = all_ids[~valid_mask]
            if valid_ids.size and train_ids.size and np.unique(labels[train_ids]).size >= 2:
                splits.append((train_ids, valid_ids))
        if len(splits) >= 2:
            return splits, f"group-oof-{len(splits)}fold"

    counts = np.bincount(labels, minlength=num_classes)
    observed_counts = counts[counts > 0]
    folds = min(int(n_splits), int(observed_counts.min())) if observed_counts.size else 0
    if folds < 2:
        return [], "full-fit-fallback"
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = [
        (all_ids[train_local], all_ids[valid_local])
        for train_local, valid_local in splitter.split(features, labels)
    ]
    return splits, f"stratified-oof-{folds}fold"


def _standardize_l2(features, scaler=None, fit=False):
    """Standardize features and project each sample onto the unit sphere."""
    features = np.asarray(features, dtype=np.float32)
    if scaler is None:
        scaler = StandardScaler()
        fit = True
    transformed = scaler.fit_transform(features) if fit else scaler.transform(features)
    transformed = np.asarray(transformed, dtype=np.float32)
    transformed /= np.linalg.norm(transformed, axis=1, keepdims=True) + EPS
    return transformed.astype(np.float32), scaler


def _fit_fold_safe_reference_probs(raw_features, labels, groups, num_classes, args, seed):
    """Estimate global-label reference probabilities q using out-of-fold predictions.
    
    Fit standardization and the reference MLP on each training fold only. The
    held-out fold supplies prediction rows; D_test is never passed to this function."""
    raw_features = np.asarray(raw_features, dtype=np.float32)
    splits, split_source = _reference_splits(
        raw_features, labels, groups, num_classes, seed, n_splits=3
    )
    if not splits:
        features, _ = _standardize_l2(raw_features, fit=True)
        return (
            _fit_full_label_linear_probe(features, labels, num_classes, seed),
            "linear-full-fallback",
        )

    probs = np.full((len(labels), num_classes), 1.0 / num_classes, dtype=np.float32)
    model_source = "mlp"
    for fold_id, (train_ids, valid_ids) in enumerate(splits):
        scaler = StandardScaler().fit(raw_features[train_ids])
        fold_features, _ = _standardize_l2(raw_features, scaler=scaler, fit=False)
        fold_seed = seed + fold_id * 1009
        model = _fit_reference_model(
            fold_features, labels, train_ids, num_classes, args, fold_seed, bootstrap=False,
        )
        if model is not None:
            probs[valid_ids] = model.predict_proba(fold_features[valid_ids]).astype(np.float32)
            continue

        model_source = "linear"
        classifier = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-3,
            class_weight="balanced",
            max_iter=300,
            tol=1e-3,
            random_state=fold_seed,
            n_jobs=1,
            average=True,
        )
        classifier.fit(fold_features[train_ids], labels[train_ids])
        probs[valid_ids] = _predict_full_proba(classifier, fold_features[valid_ids], num_classes)

    probs = np.clip(probs, EPS, 1.0)
    probs /= probs.sum(axis=1, keepdims=True) + EPS
    return probs.astype(np.float32), f"{model_source}-fold-safe-{split_source}"


def _dynamic_model_outputs(
    model, features, labels, sample_ids, num_classes, args, seed, initial_encoder_state=None,
):
    """Return probabilities p and hidden features h from the selected-set dynamic model."""
    initializing = model is None
    warm_start = initializing and initial_encoder_state is not None
    model = _fit_or_update_dynamic_model(
        model,
        features,
        labels,
        sample_ids,
        num_classes,
        args,
        seed,
        initial_encoder_state=initial_encoder_state,
    )
    if model is not None:
        probs, hidden = model.predict_outputs(features)
        if warm_start:
            source = "mlp-selected-teacher-warmstart"
        elif initializing:
            source = "mlp-selected-initial"
        else:
            source = "mlp-selected-update"
        return model, probs, hidden, source

    sample_ids = np.asarray(sample_ids, dtype=np.int64)
    if np.unique(labels[sample_ids]).size < 2:
        probs = np.full((len(labels), num_classes), 1.0 / num_classes, dtype=np.float32)
        return None, probs, None, "uniform-selected"
    classifier = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-3,
        class_weight="balanced",
        max_iter=300,
        tol=1e-3,
        random_state=seed,
        n_jobs=1,
        average=True,
    )
    classifier.fit(features[sample_ids], labels[sample_ids])
    return (
        None,
        _predict_full_proba(classifier, features, num_classes),
        None,
        "linear-selected",
    )


def _task_adaptive_embedding(frozen_features, hidden_features):
    """Construct joint features e from frozen features z and dynamic features h.
    
    This implementation l2-normalizes h, concatenates [z, h], and normalizes
    the result for same-class diversity. A missing h uses frozen features only."""
    frozen_features = np.asarray(frozen_features, dtype=np.float32)
    if hidden_features is None:
        return frozen_features.copy()

    hidden_features = np.asarray(hidden_features, dtype=np.float32)
    if hidden_features.ndim != 2 or len(hidden_features) != len(frozen_features):
        raise ValueError(
            f"hidden feature shape {hidden_features.shape} is incompatible with "
            f"frozen feature shape {frozen_features.shape}"
        )
    hidden_features = hidden_features / (
        np.linalg.norm(hidden_features, axis=1, keepdims=True) + EPS
    )
    combined = np.concatenate([frozen_features, hidden_features], axis=1)
    combined /= np.linalg.norm(combined, axis=1, keepdims=True) + EPS
    return combined.astype(np.float32)


def _next_power_of_two_strictly_above(value):
    value = max(int(value), 1)
    return 1 << value.bit_length()


def _proportional_class_schedule(labels, sample_num, num_classes):
    """Allocate integer class-proportional quotas for the requested subset budget.
    
    Start with one sample per observed class where the budget permits, then
    allocate by the largest class-proportion deficit without exceeding class counts."""
    labels = np.asarray(labels, dtype=np.int64)
    class_counts = np.bincount(labels, minlength=num_classes).astype(np.int64)
    present_classes = np.flatnonzero(class_counts > 0).astype(np.int64)
    sample_num = min(int(sample_num), len(labels))

    schedule = []
    selected_counts = np.zeros(num_classes, dtype=np.int64)
    for cls in present_classes:
        if len(schedule) >= sample_num:
            break
        schedule.append(int(cls))
        selected_counts[cls] += 1

    class_ratio = class_counts.astype(np.float64) / max(float(len(labels)), 1.0)
    while len(schedule) < sample_num:
        target_size = len(schedule) + 1
        available = present_classes[
            selected_counts[present_classes] < class_counts[present_classes]
        ]
        if available.size == 0:
            break
        deficit = target_size * class_ratio[available] - selected_counts[available]
        chosen_class = int(available[int(np.argmax(deficit))])
        schedule.append(chosen_class)
        selected_counts[chosen_class] += 1

    if len(schedule) != sample_num:
        raise RuntimeError(
            f"Class schedule contains {len(schedule)} entries, expected {sample_num}"
        )
    return schedule, selected_counts, class_counts


def select_grid_mi(
    args, train_features, train_labels, sample_num, seed, sample_groups=None,
):
    """Select a GRID-MI subset from an already labeled candidate pool.
    
    Parameters
    ----------
    train_features : array-like, shape (N, d_f)
        Frozen encoder features for D_train, before standardization.
    train_labels : array-like, shape (N,)
        Known class labels of all candidate samples; never test labels.
    sample_num : int
        Fine-tuning budget B. The manuscript assumes C <= B <= N.
    seed : int
        Experiment identifier; the internal selection seed remains fixed at zero.
    sample_groups : array-like, shape (N,), optional
        Anonymous subject identities aligned with candidate rows.
    
    Returns
    -------
    list of int
        Zero-based candidate-row indices in selection order. The CLI saves sorted
        indices for each requested budget, preserving membership of nested subsets.
    
    The procedure comprises class-wise subset initialization and quota-guided
    iterative selection. R is fixed; I and D are refreshed after dynamic-model
    updates, while D is updated incrementally after each selected sample."""
    if torch is None:
        raise RuntimeError('GRID-MI requires PyTorch for its reference and dynamic models.')
    if torch is not None and torch.is_tensor(train_features):
        raw_features = train_features.detach().cpu().numpy()
    else:
        raw_features = np.asarray(train_features, dtype=np.float32)
    if torch is not None and torch.is_tensor(train_labels):
        labels = train_labels.detach().cpu().numpy().astype(np.int64)
    else:
        labels = np.asarray(train_labels, dtype=np.int64)
    raw_features = np.asarray(raw_features, dtype=np.float32)
    unique_labels = np.unique(labels)
    if unique_labels.size > 0 and (unique_labels[0] != 0 or unique_labels[-1] >= args.num_classes):
        if unique_labels.size <= args.num_classes:
            label_map = {
                int(old_label): int(new_label) for new_label, old_label in enumerate(unique_labels)
            }
            labels = np.asarray([label_map[int(label)] for label in labels], dtype=np.int64)
            print(
                f"Remapped labels to 0..{unique_labels.size - 1}: {label_map}", flush=True,
            )
        else:
            raise ValueError(
                f"Label values {unique_labels.tolist()} exceed " f"num_classes={args.num_classes}"
            )

    n_samples = len(raw_features)
    if sample_num >= n_samples:
        return [int(idx) for idx in range(n_samples)]

    if sample_groups is None:
        groups = np.zeros(n_samples, dtype=np.int64)
    else:
        groups = np.asarray(sample_groups, dtype=np.int64).reshape(-1)
        if len(groups) != n_samples:
            raise ValueError(f"sample_groups has {len(groups)} entries, expected {n_samples}")

    features, _ = _standardize_l2(raw_features, fit=True)
    selection_seed = SELECTION_SEED

    method_desc = (
        f"grid_mi-GRID-MI target={sample_num}, "
        f"eval_seed={seed}, selection_seed={selection_seed}, "
        f"groups={np.unique(groups).size}, alignment=none, "
        "initialization=frozen-representative-anchor+interaction-free-ird-anchor, "
        "global_reference=fold-safe-3fold-oof-label-probability, "
        "dynamic_model=single-persistent-selected-label-mlp, "
        "information=normalized-reducible-gap, "
        "global_labels=oof-true-label-probability, "
        "representativeness=frozen-geometric(global-class,leave-group-out-class), "
        "diversity=joint-frozen-dynamic-hidden-same-class-nearest-neighbor, "
        "hidden_normalization=l2, "
        "score=representativeness*(1+information+diversity), "
        "selection=class-proportional-nested-greedy, "
        "dynamic_updates=powers-of-two, "
        "dynamic_optimizer=single-persistent-adamw-per-selection"
    )
    print(method_desc, flush=True)

    trace_enabled = bool(getattr(args, "trace_dir", None))
    trace_rows = []
    trace_snapshot_selected_counts = []
    trace_snapshot_information = []
    trace_snapshot_diversity = []
    trace_snapshot_score = []
    trace_final_dynamic_hidden = None

    def record_trace_step(
        sample_id,
        stage,
        information,
        representativeness,
        diversity,
        score,
        candidate_information=None,
        candidate_representativeness=None,
        candidate_diversity=None,
        candidate_score=None,
        dynamic_update=-1,
    ):
        if not trace_enabled:
            return
        trace_rows.append(
            {
                "step": len(trace_rows) + 1,
                "sample_id": int(sample_id),
                "class_id": int(labels[int(sample_id)]),
                "stage": str(stage),
                "information": float(information),
                "representativeness": float(representativeness),
                "diversity": float(diversity),
                "score": float(score),
                "information_percentile": _candidate_percentile(candidate_information, information)
                if candidate_information is not None
                else np.nan,
                "representativeness_percentile": _candidate_percentile(
                    candidate_representativeness, representativeness
                )
                if candidate_representativeness is not None
                else np.nan,
                "diversity_percentile": _candidate_percentile(candidate_diversity, diversity)
                if candidate_diversity is not None
                else np.nan,
                "score_percentile": _candidate_percentile(candidate_score, score)
                if candidate_score is not None
                else np.nan,
                "dynamic_update": int(dynamic_update),
            }
        )

    # Global-label reference model: OOF predictions use only D_train (Section III-B).
    reference_probs, reference_source = _fit_fold_safe_reference_probs(
        raw_features, labels, groups, args.num_classes, args, selection_seed,
    )
    row_ids = np.arange(n_samples, dtype=np.int64)
    reference_true_prob = np.clip(reference_probs[row_ids, labels], EPS, 1.0).astype(np.float32)
    reference_margin = _true_label_margin(reference_probs, labels)
    initial_boundary = _true_label_symmetric_margin_score(reference_probs, labels)
    initial_information = initial_boundary.astype(np.float32)
    frozen_loo_repr, frozen_global_repr, _ = _leave_group_out_class_center_representativeness(
        features, labels, groups, args.num_classes
    )
    # Eq. (2): geometric mean of global and other-subject class similarities.
    fixed_repr = np.sqrt(
        np.clip(frozen_loo_repr, 0.0, 1.0) * np.clip(frozen_global_repr, 0.0, 1.0)
    ).astype(np.float32)

    _, final_class_counts, class_counts = _proportional_class_schedule(
        labels, sample_num, args.num_classes
    )
    print(
        f"Reference ready: source={reference_source}, "
        f"OOF_acc={np.mean(np.argmax(reference_probs, axis=1) == labels):.4f}, "
        f"frozen_embedding_dim={features.shape[1]}, "
        f"class_counts={class_counts.tolist()}, "
        f"reference_true_prob_mean={float(np.mean(reference_true_prob)):.4f}, "
        f"reference_margin_mean={float(np.mean(reference_margin)):.4f}, "
        f"initial_boundary_mean={float(np.mean(initial_boundary)):.4f}, "
        f"initial_information_mean={float(np.mean(initial_information)):.4f}, "
        f"frozen_global_repr_mean={float(np.mean(frozen_global_repr)):.4f}, "
        f"frozen_loo_repr_mean={float(np.mean(frozen_loo_repr)):.4f}, "
        f"fixed_repr_mean={float(np.mean(fixed_repr)):.4f}, "
        f"target_class_counts={final_class_counts.tolist()}",
        flush=True,
    )

    selected = []
    selected_mask = np.zeros(n_samples, dtype=bool)
    selected_counts = np.zeros(args.num_classes, dtype=np.int64)
    present_classes = np.flatnonzero(final_class_counts > 0).astype(np.int64)

    # Class-wise initialization: first choose the most representative anchor.
    representative_anchors = {}
    for cls in present_classes:
        if len(selected) >= sample_num or final_class_counts[cls] < 1:
            break
        cls_ids = np.flatnonzero(labels == cls).astype(np.int64)
        anchor_id = int(cls_ids[int(np.argmax(fixed_repr[cls_ids]))])
        representative_anchors[int(cls)] = anchor_id
        selected.append(anchor_id)
        selected_mask[anchor_id] = True
        selected_counts[cls] += 1
        record_trace_step(
            anchor_id,
            "representative_anchor",
            initial_information[anchor_id],
            fixed_repr[anchor_id],
            np.nan,
            np.nan,
            candidate_information=initial_information[cls_ids],
            candidate_representativeness=fixed_repr[cls_ids],
        )

    fixed_coverage = _initialize_same_class_coverage(features, labels, selected, args.num_classes)
    # Add a second anchor, where the quota permits, using the initialization score.
    information_anchors = {}
    for cls in present_classes:
        if len(selected) >= sample_num or final_class_counts[cls] < 2:
            continue
        cls_ids = np.flatnonzero((labels == cls) & (~selected_mask)).astype(np.int64)
        if cls_ids.size == 0:
            continue
        anchor_diversity = np.clip(0.5 * (1.0 - fixed_coverage[cls_ids]), 0.0, 1.0)
        anchor_score = _simple_ird_utility(
            initial_information[cls_ids], fixed_repr[cls_ids], anchor_diversity,
        )
        anchor_id = int(cls_ids[int(np.argmax(anchor_score))])
        information_anchors[int(cls)] = anchor_id
        selected.append(anchor_id)
        selected_mask[anchor_id] = True
        selected_counts[cls] += 1
        record_trace_step(
            anchor_id,
            "information_anchor",
            initial_information[anchor_id],
            fixed_repr[anchor_id],
            anchor_diversity[int(np.argmax(anchor_score))],
            anchor_score[int(np.argmax(anchor_score))],
            candidate_information=initial_information[cls_ids],
            candidate_representativeness=fixed_repr[cls_ids],
            candidate_diversity=anchor_diversity,
            candidate_score=anchor_score,
        )
        fixed_coverage = _update_same_class_coverage(features, labels, fixed_coverage, anchor_id)

    print(
        f"Dual anchors ready: selected={len(selected)}, "
        f"representative={representative_anchors}, "
        f"information={information_anchors}, "
        f"class_counts={selected_counts.tolist()}",
        flush=True,
    )

    dynamic_model = None
    current_information = initial_information.copy()
    diversity_features = features
    coverage = fixed_coverage
    next_dynamic_update = len(selected)
    class_ratio = class_counts.astype(np.float64) / max(float(n_samples), 1.0)
    dynamic_update_id = 0

    while len(selected) < sample_num:
        if len(selected) >= next_dynamic_update:
            dynamic_seed = selection_seed + dynamic_update_id * 1009
            (
                dynamic_model,
                dynamic_probs,
                dynamic_hidden,
                dynamic_source,
            ) = _dynamic_model_outputs(
                dynamic_model,
                features,
                labels,
                selected,
                args.num_classes,
                args,
                dynamic_seed,
                initial_encoder_state=None,
            )
            selected_true_prob = np.clip(dynamic_probs[row_ids, labels], EPS, 1.0).astype(
                np.float32
            )
            # Eq. (3): I_i = max(q_i - p_i, 0) / sqrt(q_i).
            raw_information = np.clip(reference_true_prob - selected_true_prob, 0.0, 1.0) / np.sqrt(
                reference_true_prob
            )
            unselected_mask = ~selected_mask
            current_information = np.clip(raw_information, 0.0, 1.0).astype(np.float32)
            diversity_features = _task_adaptive_embedding(features, dynamic_hidden)
            if trace_enabled:
                trace_final_dynamic_hidden = (
                    None
                    if dynamic_hidden is None
                    else np.asarray(dynamic_hidden, dtype=np.float32).copy()
                )
            coverage = _initialize_same_class_coverage(
                diversity_features, labels, selected, args.num_classes
            )
            if trace_enabled:
                snapshot_diversity = np.clip(0.5 * (1.0 - coverage), 0.0, 1.0).astype(np.float32)
                trace_snapshot_selected_counts.append(len(selected))
                trace_snapshot_information.append(current_information.copy())
                trace_snapshot_diversity.append(snapshot_diversity)
                trace_snapshot_score.append(
                    _simple_ird_utility(current_information, fixed_repr, snapshot_diversity).astype(
                        np.float32
                    )
                )
            print(
                f"Dynamic-model update: selected={len(selected)}, "
                f"source={dynamic_source}, "
                "dynamic_models=1, "
                f"selected_true_prob_mean={float(np.mean(selected_true_prob)):.4f}, "
                f"reference_true_prob_mean={float(np.mean(reference_true_prob)):.4f}, "
                "information=normalized-reducible-gap, "
                f"information_mean={float(np.mean(current_information[unselected_mask])):.4f}, "
                f"fixed_repr_mean={float(np.mean(fixed_repr)):.4f}, "
                f"diversity_embedding_dim={diversity_features.shape[1]}, "
                "diversity_source=class-nearest-neighbor, "
                f"geometry_source={'frozen-only-fallback' if dynamic_hidden is None else 'joint-frozen-dynamic-hidden'}",
                flush=True,
            )
            dynamic_update_id += 1
            # Refresh the dynamic model at power-of-two subset sizes.
            next_dynamic_update = _next_power_of_two_strictly_above(len(selected))

        available_classes = present_classes[
            selected_counts[present_classes] < final_class_counts[present_classes]
        ]
        if available_classes.size == 0:
            break
        target_size = len(selected) + 1
        # Eqs. (9)-(10): choose the largest-deficit class with an unfilled quota.
        deficit = target_size * class_ratio[available_classes] - selected_counts[available_classes]
        cls = int(available_classes[int(np.argmax(deficit))])
        candidate_ids = np.flatnonzero((labels == cls) & (~selected_mask)).astype(np.int64)
        if candidate_ids.size == 0:
            raise RuntimeError(f"Class {cls} has no remaining candidate before reaching its quota")
        # Eq. (4): distance from the nearest selected same-class sample.
        diversity = np.clip(0.5 * (1.0 - coverage[candidate_ids]), 0.0, 1.0)
        score = _simple_ird_utility(
            current_information[candidate_ids], fixed_repr[candidate_ids], diversity,
        )
        # Eq. (11): add the highest-scoring candidate in the chosen class.
        best_local = int(np.argmax(score))
        best_id = int(candidate_ids[best_local])
        selected.append(best_id)
        selected_mask[best_id] = True
        selected_counts[cls] += 1
        record_trace_step(
            best_id,
            "greedy",
            current_information[best_id],
            fixed_repr[best_id],
            diversity[best_local],
            score[best_local],
            candidate_information=current_information[candidate_ids],
            candidate_representativeness=fixed_repr[candidate_ids],
            candidate_diversity=diversity,
            candidate_score=score,
            dynamic_update=max(dynamic_update_id - 1, -1),
        )
        coverage = _update_same_class_coverage(diversity_features, labels, coverage, best_id)
    selected = list(dict.fromkeys(int(idx) for idx in selected))[:sample_num]
    if len(selected) != sample_num:
        raise RuntimeError(
            f"GRID-MI produced {len(selected)} unique samples, expected {sample_num}"
        )

    actual_class_counts = np.bincount(
        labels[np.asarray(selected, dtype=np.int64)], minlength=args.num_classes
    )
    if not np.array_equal(actual_class_counts, final_class_counts):
        raise RuntimeError(
            f"GRID-MI class counts {actual_class_counts.tolist()} do not match target "
            f"{final_class_counts.tolist()}"
        )
    selected_groups, selected_group_counts = np.unique(
        groups[np.asarray(selected, dtype=np.int64)], return_counts=True
    )
    group_summary = {
        int(group_id): int(count) for group_id, count in zip(selected_groups, selected_group_counts)
    }
    print(
        f"Selected {len(selected)}/{sample_num}; "
        f"class_counts={actual_class_counts.tolist()}, "
        f"selected_group_counts={group_summary}",
        flush=True,
    )
    if trace_enabled:
        trace_dir = os.path.abspath(os.path.expanduser(str(args.trace_dir)))
        os.makedirs(trace_dir, exist_ok=True)
        trace_subject = int(getattr(args, "trace_subject", getattr(args, "subject", -1) or -1))
        trace_percent = float(getattr(args, "trace_percent", getattr(args, "percent", 0.0)))
        trace_dataset = str(getattr(args, "dataset_name", "dataset"))
        trace_mode = str(getattr(args, "subject_mode", "mode"))
        trace_name = (
            f"grid_mi_{trace_dataset}_{trace_subject}_{trace_mode}_"
            f"percent_{_format_percent(trace_percent)}_seed{seed}.npz"
        )
        trace_path = os.path.join(trace_dir, trace_name)
        snapshot_shape = (0, n_samples)
        snapshot_information = (
            np.stack(trace_snapshot_information).astype(np.float32)
            if trace_snapshot_information
            else np.empty(snapshot_shape, dtype=np.float32)
        )
        snapshot_diversity = (
            np.stack(trace_snapshot_diversity).astype(np.float32)
            if trace_snapshot_diversity
            else np.empty(snapshot_shape, dtype=np.float32)
        )
        snapshot_score = (
            np.stack(trace_snapshot_score).astype(np.float32)
            if trace_snapshot_score
            else np.empty(snapshot_shape, dtype=np.float32)
        )
        dynamic_hidden_array = (
            np.asarray(trace_final_dynamic_hidden, dtype=np.float32)
            if trace_final_dynamic_hidden is not None
            else np.empty((n_samples, 0), dtype=np.float32)
        )
        trace_fields = (
            {key: np.asarray([row[key] for row in trace_rows]) for key in trace_rows[0]}
            if trace_rows
            else {}
        )
        np.savez_compressed(
            trace_path,
            labels=labels.astype(np.int64),
            groups=groups.astype(np.int64),
            selection_order=np.asarray(selected, dtype=np.int64),
            fixed_representativeness=fixed_repr.astype(np.float32),
            reference_true_probability=reference_true_prob.astype(np.float32),
            initial_information=initial_information.astype(np.float32),
            dynamic_hidden=dynamic_hidden_array,
            snapshot_selected_count=np.asarray(trace_snapshot_selected_counts, dtype=np.int64),
            snapshot_information=snapshot_information,
            snapshot_diversity=snapshot_diversity,
            snapshot_score=snapshot_score,
            **trace_fields,
        )
        print(f"Saved GRID-MI diagnostic trace: {trace_path}", flush=True)
    return selected


def infer_num_classes(dataset_name):
    if dataset_name in {"BNCI2014_001", "BNCI2014_004", "BNCI2015_001"}:
        return 2
    if dataset_name == "BNCI2014_001-4":
        return 4
    raise NotImplementedError(f"Unknown dataset: {dataset_name}")


def _sample_count(total_num, percent, num_classes):
    return min(total_num, max(num_classes, int(total_num * float(percent) * 0.01)))


def _format_percent(percent):
    percent = float(percent)
    return str(int(percent)) if percent.is_integer() else str(percent)


def main(args, subject, seed, percents=None):
    """Load candidate-pool features, select once, and save nested fine-tuning subsets."""
    if torch is None:
        raise RuntimeError('GRID-MI requires PyTorch for its reference and dynamic models.')
    train_features, train_labels = load_candidate_features(args.train_feature_path)
    args.num_classes = infer_num_classes(args.dataset_name)
    unique_labels = np.unique(train_labels)
    if unique_labels.size == 0:
        raise ValueError(f"Feature file contains no samples: {args.train_feature_path}")
    if unique_labels.size > args.num_classes:
        raise ValueError(
            f"Observed {unique_labels.size} labels {unique_labels.tolist()}, but "
            f"dataset {args.dataset_name} expects {args.num_classes} classes"
        )

    total_num = train_features.shape[0]
    expected_within_sizes = {
        "BNCI2014_001": 115,
        "BNCI2014_001-4": 230,
        "BNCI2015_001": 160,
        "BNCI2014_004": 96,
    }
    if args.subject_mode == "within":
        expected_size = expected_within_sizes.get(args.dataset_name)
        if expected_size is not None and total_num != expected_size:
            raise ValueError(
                f"Within feature has {total_num} rows, expected {expected_size} "
                "for the circular 80/20 protocol. Re-run feature extraction: "
                f"{args.train_feature_path}"
            )
    requested_percents = [args.percent] if percents is None else list(percents)
    requested_percents = sorted(set(float(pct) for pct in requested_percents))
    if not requested_percents or any(not 0 < p <= 100 for p in requested_percents):
        raise ValueError(f"Percent values must be in (0, 100], got {requested_percents}")
    max_sample_num = _sample_count(total_num, max(requested_percents), args.num_classes)
    sample_groups, group_source = _load_sample_groups(args, subject, total_num)
    print(f"Sample group metadata: {group_source}", flush=True)

    output_dir = os.path.join(args.output_dir, args.subject_mode, args.dataset_name)
    os.makedirs(output_dir, exist_ok=True)

    # Diagnostic metadata is consumed only when --trace_dir is provided.
    args.trace_subject = int(subject)
    args.trace_percent = float(max(requested_percents))

    selection_order = select_grid_mi(
        args,
        np.asarray(train_features, dtype=np.float32),
        train_labels,
        max_sample_num,
        seed,
        sample_groups=sample_groups,
    )
    selection_order = list(dict.fromkeys(int(idx) for idx in selection_order))
    if len(selection_order) != max_sample_num:
        raise RuntimeError(
            f"grid_mi returned {len(selection_order)} unique samples, " f"expected {max_sample_num}"
        )
    if min(selection_order) < 0 or max(selection_order) >= total_num:
        raise IndexError(
            f"Selected indices must be in [0, {total_num - 1}], got "
            f"[{min(selection_order)}, {max(selection_order)}]"
        )

    output_paths = []
    previous_ids = set()
    for percent in requested_percents:
        sample_num = _sample_count(total_num, percent, args.num_classes)
        prefix_ids = selection_order[:sample_num]
        sample_ids = sorted(prefix_ids)
        current_ids = set(sample_ids)
        if not previous_ids.issubset(current_ids):
            raise RuntimeError(f"Nested-prefix validation failed at percent={percent}")
        previous_ids = current_ids

        percent_text = _format_percent(percent)
        args.filename = (
            f"grid_mi_{args.dataset_name}_{subject}_idx_percent_" f"{percent_text}_seed{seed}.json"
        )
        output_path = os.path.join(output_dir, args.filename)
        print(
            f"Save nested prefix: percent={percent_text}, "
            f"samples={sample_num}, path={output_path}",
            flush=True,
        )
        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(sample_ids, file)
        output_paths.append(output_path)

    release_memory()
    return output_paths


def build_parser():
    parser = argparse.ArgumentParser("GRID-MI sample selection")
    parser.add_argument("--percent", default=30, type=float)
    parser.add_argument(
        "--device",
        type=int,
        nargs="+",
        default=[0],
        help="GPU ID(s). Tasks are parallelized by dataset and experiment seed",
    )

    parser.add_argument("--dataset_name", default="BNCI2014_001", type=str)
    parser.add_argument("--subject_mode", type=str, default="cross", choices=["within", "cross"])
    parser.add_argument("--feature_path", default="./features", type=str)
    parser.add_argument("--output_dir", default="./selected_indices", type=str)
    parser.add_argument("--train_feature_path", default=None, type=str)
    parser.add_argument("--train_group_path", default=None, type=str)
    parser.add_argument(
        "--trace_dir",
        default=None,
        type=str,
        help=(
            "Optional directory for GRID-MI internal I/R/D diagnostic traces. "
            "Disabled by default and does not affect sample selection."
        ),
    )
    parser.add_argument(
        "--subject",
        default=None,
        type=int,
        help="Target subject id for a direct feature file; inferred from its standard filename if omitted",
    )
    parser.add_argument(
        "--seed",
        default=666,
        type=int,
        help="Selection seed when --train_feature_path is supplied directly",
    )
    parser.add_argument("--num_exp", type=int, default=10)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument(
        "--selection_device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help=(
            "Compute device for the lightweight selection MLPs. auto tries the assigned "
            "GPU and falls back to CPU if the CUDA context cannot be initialized."
        ),
    )

    return parser


def _run_task_worker(gpu_id, args_dict, task_queue, dataset_subjects):
    setup_cpu_environment()
    selection_device = args_dict.get("selection_device", "auto")
    force_cpu_dynamic = selection_device == "cpu"
    if not force_cpu_dynamic and torch is not None and torch.cuda.is_available():
        visible_devices = torch.cuda.device_count()
        if gpu_id < 0 or gpu_id >= visible_devices:
            error = ValueError(
                f"GPU id {gpu_id} is invalid for {visible_devices} visible CUDA devices; "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}"
            )
            if selection_device == "cuda":
                raise error
            force_cpu_dynamic = True
            print(f"[Worker {gpu_id}] {error}; falling back to CPU", flush=True)
        else:
            try:
                torch.cuda.set_device(gpu_id)
                free_bytes, total_bytes = torch.cuda.mem_get_info(gpu_id)
            except RuntimeError as error:
                if selection_device == "cuda":
                    raise RuntimeError(
                        f"CUDA worker initialization failed for GPU {gpu_id}; "
                        f"visible_devices={visible_devices}, "
                        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}"
                    ) from error
                force_cpu_dynamic = True
                print(
                    f"[Worker {gpu_id}] CUDA initialization failed "
                    f"({type(error).__name__}: {error}); falling back to CPU",
                    flush=True,
                )
            else:
                print(
                    f"[GPU {gpu_id}] worker pid={os.getpid()} initialized with spawn; "
                    f"free_memory={free_bytes / 2**30:.2f}/{total_bytes / 2**30:.2f} GiB",
                    flush=True,
                )
    elif force_cpu_dynamic:
        print(
            f"[Worker {gpu_id}] worker pid={os.getpid()} uses CPU selection MLPs", flush=True,
        )

    for dataset_name, seed in iter(task_queue.get, None):
        args = argparse.Namespace(**args_dict)
        args.device = [gpu_id]
        args.force_cpu_dynamic = force_cpu_dynamic
        args.dataset_name = dataset_name
        percents = [1, 2, 5, 10, 30] if args.subject_mode == "cross" else [5, 10, 30]

        print(
            f"[GPU {gpu_id}] start dataset={dataset_name}, seed={seed}, "
            f"nested_percents={percents}",
            flush=True,
        )

        subject_ids = dataset_subjects.get(dataset_name, [])
        seed_device = (
            f"cuda:{gpu_id}"
            if not force_cpu_dynamic and torch is not None and torch.cuda.is_available()
            else None
        )
        set_seed(seed, seed_device)
        for subject in subject_ids:
            feature_path = os.path.join(args.feature_path, args.subject_mode)
            args.train_feature_path = os.path.join(
                feature_path,
                f"{dataset_name}/{dataset_name}_{subject}_train_feature_seed{seed}.npy",
            )
            if not os.path.exists(args.train_feature_path):
                if args.subject_mode == "within":
                    raise FileNotFoundError(
                        "Within-subject selection requires the feature file from the "
                        f"same temporal split seed: {args.train_feature_path}"
                    )
                seed666_feature_path = os.path.join(
                    feature_path,
                    f"{dataset_name}/{dataset_name}_{subject}_train_feature_seed666.npy",
                )
                if not os.path.exists(seed666_feature_path):
                    raise FileNotFoundError(args.train_feature_path)
                print(
                    f"reuse seed666 cross feature for selection seed={seed}: "
                    f"{seed666_feature_path}",
                    flush=True,
                )
                args.train_feature_path = seed666_feature_path
            main(args, subject, seed, percents=percents)

        print(f"[GPU {gpu_id}] finish dataset={dataset_name}, seed={seed}", flush=True)


if __name__ == "__main__":
    args = build_parser().parse_args()
    setup_cpu_environment()

    dataset_subjects = {
        "BNCI2014_001": list(range(9)),
        "BNCI2015_001": list(range(12)),
        "BNCI2014_004": list(range(9)),
        "BNCI2014_001-4": list(range(9)),
    }
    datasets = ["BNCI2014_001", "BNCI2014_001-4", "BNCI2015_001", "BNCI2014_004"]
    gpu_ids = args.device if isinstance(args.device, list) else [args.device]

    if args.train_feature_path:
        seed = int(args.seed)
        subject = args.subject
        if subject is None:
            filename = os.path.basename(args.train_feature_path)
            pattern = rf"^{re.escape(args.dataset_name)}_(\d+)_train_feature_"
            match = re.match(pattern, filename)
            if match is None:
                raise ValueError(
                    "Cannot infer the target subject from --train_feature_path. "
                    "Use the standard '<dataset>_<subject>_train_feature_...' filename "
                    "or pass --subject explicitly."
                )
            subject = int(match.group(1))
        direct_gpu = gpu_ids[0]
        direct_cpu = args.selection_device == "cpu"
        direct_seed_device = None
        if not direct_cpu and torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_device(direct_gpu)
            except RuntimeError as error:
                if args.selection_device == "cuda":
                    raise
                direct_cpu = True
                print(
                    f"Direct CUDA initialization failed ({type(error).__name__}: {error}); "
                    "falling back to CPU",
                    flush=True,
                )
            else:
                direct_seed_device = f"cuda:{direct_gpu}"
        args.force_cpu_dynamic = direct_cpu
        set_seed(seed, direct_seed_device)
        direct_percents = (
            [1, 2, 5, 10, 30]
            if args.subject_mode == "cross" and float(args.percent) == 30.0
            else [5, 10, 30]
            if args.subject_mode == "within" and float(args.percent) == 30.0
            else None
        )
        main(args, subject=int(subject), seed=seed, percents=direct_percents)
    else:
        if args.train_group_path:
            raise ValueError(
                "--train_group_path is only valid together with --train_feature_path; "
                "batch mode resolves subject groups separately for every feature file"
            )
        import multiprocessing

        # CUDA workers must not inherit the parent's runtime state through Linux fork.
        # A spawn context mirrors the other parallel selection scripts in this project.
        mp_context = multiprocessing.get_context("spawn")

        seeds = [666 + offset for offset in range(args.num_exp)]
        tasks = [(dataset_name, seed) for dataset_name in datasets for seed in seeds]
        task_queue = mp_context.Queue()
        for task in tasks:
            task_queue.put(task)
        for _ in range(len(gpu_ids)):
            task_queue.put(None)

        print(f"Total tasks: {len(tasks)}", flush=True)
        print(f"GPUs: {gpu_ids}", flush=True)
        for dataset_name, seed in tasks:
            print(f"Queued dataset={dataset_name}, seed={seed}", flush=True)

        if len(gpu_ids) > 1:
            procs = []
            for gpu in gpu_ids:
                p = mp_context.Process(
                    target=_run_task_worker,
                    args=(gpu, vars(args).copy(), task_queue, dataset_subjects),
                )
                p.start()
                procs.append(p)
            for p in procs:
                p.join()
            failed = [p.exitcode for p in procs if p.exitcode != 0]
            if failed:
                raise RuntimeError(f"{len(failed)} worker process(es) failed, exit codes: {failed}")
        else:
            _run_task_worker(gpu_ids[0], vars(args).copy(), task_queue, dataset_subjects)
