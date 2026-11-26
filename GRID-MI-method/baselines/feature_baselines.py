"""Feature-level implementations of the manuscript baseline selection methods.

Includes Margin, Core-Set, Learning Loss, BADGE, TA-VAAL, ALFA-Mix and BiLAF.
These are the working project's adaptations to frozen EEG representations,
not vendored official implementations. Each operates on D_train only. The
same downstream fine-tuning pipeline evaluates the resulting subsets.
VAAL components support the task-aware TA-VAAL selector.
"""
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths as _paths
from feature_io import load_candidate_features
import argparse
import gc
import json
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


try:
    import threadpoolctl
except ImportError:
    threadpoolctl = None


eps = 1e-10

_DATA_CACHE = {}


# Model-specific feature and index roots for the shared MI evaluation protocol.
DEFAULT_MODEL_NAME = "cbramod"
MODEL_FEATURE_PATHS = {
    "cbramod": _paths.RUNTIME_ROOT + '/features/cbramod',
    "mirepnet": _paths.RUNTIME_ROOT + '/features/mirepnet',
}
WITHIN_TRAIN_SIZES = {
    "BNCI2014_001": 115,
    "BNCI2014_001-4": 230,
    "BNCI2015_001": 160,
    "BNCI2014_004": 96,
}


def load_train_data(feature_path):
    """Load and standardize one feature file once for all related tasks."""
    cached = _DATA_CACHE.get(feature_path)
    if cached is not None:
        return cached
    features, labels = load_candidate_features(feature_path)
    # Every baseline uses the same StandardScaler transform.  Doing it here
    # lets the existing per-worker cache reuse the exact transform across
    # methods, percents, and seeds for this feature file.
    StandardScaler(copy=False).fit_transform(features)
    _DATA_CACHE.clear()
    _DATA_CACHE[feature_path] = (features, labels)
    print(
        f"[Baseline][CACHE] loaded and standardized features {features.shape} from {feature_path}",
        flush=True,
    )
    return features, labels


def release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def to_numpy(features, labels):
    if torch.is_tensor(features):
        features = features.detach().cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.detach().cpu().numpy()
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    return features, labels


def normalize_scores(values):
    values = np.asarray(values, dtype=np.float32)
    v_min = np.min(values)
    v_max = np.max(values)
    if v_max - v_min < 1e-10:
        return np.zeros_like(values, dtype=np.float32)
    return (values - v_min) / (v_max - v_min + 1e-10)


def init_class_centers(features, labels, num_classes):
    """Initialize one representative sample per observed class in D_train.
    
    This local feature-level adaptation uses candidate-pool labels for class-wise
    initialization. It does not access held-out test labels."""
    sample_ids = []
    for cls in range(num_classes):
        cls_indices = np.where(labels == cls)[0]
        if len(cls_indices) == 0:
            continue
        cls_features = features[cls_indices]
        cls_center = np.mean(cls_features, axis=0)
        distances = np.linalg.norm(cls_features - cls_center, axis=1)
        sample_ids.append(int(cls_indices[np.argmin(distances)]))
    return np.array(sample_ids, dtype=np.int64)


def get_batch_size(args, sample_num, ratio=None):
    requested = int(getattr(args, "selection_batch_size", 0))
    if requested > 0:
        return max(1, requested)
    if ratio is None:
        ratio = float(getattr(args, "selection_batch_ratio", 0.02))
    return max(1, round(sample_num * ratio))


def ensure_sample_budget(sample_ids, features, sample_num, seed):
    sample_ids = [int(idx) for idx in sample_ids]
    if len(sample_ids) >= sample_num:
        return sample_ids[:sample_num]
    rng = np.random.default_rng(seed)
    selected = set(sample_ids)
    remaining = np.array(
        [idx for idx in range(len(features)) if idx not in selected], dtype=np.int64
    )
    extra_num = min(sample_num - len(sample_ids), len(remaining))
    if extra_num > 0:
        extra = rng.choice(remaining, size=extra_num, replace=False).tolist()
        sample_ids.extend(int(idx) for idx in extra)
    return sample_ids


class FeatureClassifier(nn.Module):
    """Lightweight classifier trained on the current selected candidate subset."""

    def __init__(self, input_dim, num_classes, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward_features(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.classifier(self.forward_features(x))


class LossPredictionNet(nn.Module):
    """Auxiliary regressor for candidate loss prediction and task-aware ranking."""

    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class FeatureVAE(nn.Module):
    """Encode frozen features into a latent distribution, optionally conditioned on ranks."""

    def __init__(self, input_dim, latent_dim=32, hidden_dim=128, condition_dim=0):
        super().__init__()
        self.condition_dim = condition_dim
        encoder_in = input_dim + condition_dim
        decoder_in = latent_dim + condition_dim
        self.encoder = nn.Sequential(
            nn.Linear(encoder_in, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(decoder_in, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x, cond=None):
        if self.condition_dim > 0:
            x = torch.cat([x, cond], dim=1)
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z, cond=None):
        if self.condition_dim > 0:
            z = torch.cat([z, cond], dim=1)
        return self.decoder(z)

    def forward(self, x, cond=None):
        mu, logvar = self.encode(x, cond)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, cond)
        return recon, mu, logvar, z


class Discriminator(nn.Module):
    """Predict selected-set membership from latent features and optional task ranks."""

    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_classifier(features, labels, sample_ids, args, device):
    """Fit the auxiliary classifier using labels of the currently selected rows only."""
    input_dim = features.shape[1]
    model = FeatureClassifier(
        input_dim=input_dim,
        num_classes=args.num_classes,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    x = torch.from_numpy(features[sample_ids]).float()
    y = torch.from_numpy(labels[sample_ids]).long()
    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=min(args.train_batch_size, max(1, len(sample_ids))),
        shuffle=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    for _ in range(args.classifier_epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            loss = F.cross_entropy(model(bx), by)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


@torch.no_grad()
def predict_entropy(model, features, ids, device, batch_size=512):
    model.eval()
    if len(ids) == 0:
        return np.array([], dtype=np.float32), np.empty((0, 0), dtype=np.float32)
    entropies = []
    logits_list = []
    for start in range(0, len(ids), batch_size):
        end = min(start + batch_size, len(ids))
        x = torch.from_numpy(features[ids[start:end]]).float().to(device)
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)
        entropies.append(entropy.detach().cpu())
        logits_list.append(logits.detach().cpu())
        del x, logits, probs, entropy
    return torch.cat(entropies).numpy(), torch.cat(logits_list).numpy()


@torch.no_grad()
def predict_probabilities_and_embeddings(model, features, ids, device, batch_size=512):
    """Return classifier probabilities and penultimate embeddings."""
    model.eval()
    if len(ids) == 0:
        return (
            np.empty((0, model.classifier.out_features), dtype=np.float32),
            np.empty((0, model.classifier.in_features), dtype=np.float32),
        )
    probabilities = []
    embeddings = []
    for start in range(0, len(ids), batch_size):
        end = min(start + batch_size, len(ids))
        x = torch.from_numpy(features[ids[start:end]]).float().to(device)
        embedding = model.forward_features(x)
        probabilities.append(F.softmax(model.classifier(embedding), dim=1).cpu())
        embeddings.append(embedding.cpu())
        del x, embedding
    return torch.cat(probabilities).numpy(), torch.cat(embeddings).numpy()


def squared_distances_to_point(features, point):
    diff = features - point
    return np.einsum("ij,ij->i", diff, diff, optimize=True)


def kcenter_greedy(features, budget, initial_ids=None):
    """Farthest-first k-center selection used by the Core-Set baseline."""
    total = len(features)
    budget = min(max(0, int(budget)), total)
    selected = [] if initial_ids is None else list(dict.fromkeys(int(i) for i in initial_ids))
    selected = [idx for idx in selected if 0 <= idx < total][:budget]
    selected_mask = np.zeros(total, dtype=bool)
    if selected:
        selected_mask[selected] = True
        min_dist = np.full(total, np.inf, dtype=np.float32)
        for idx in selected:
            min_dist = np.minimum(min_dist, squared_distances_to_point(features, features[idx]))
    else:
        center = np.mean(features, axis=0)
        first = int(np.argmax(squared_distances_to_point(features, center)))
        selected = [first]
        selected_mask[first] = True
        min_dist = squared_distances_to_point(features, features[first]).astype(np.float32)
    min_dist[selected_mask] = -np.inf

    while len(selected) < budget:
        idx = int(np.argmax(min_dist))
        if not np.isfinite(min_dist[idx]):
            break
        selected.append(idx)
        selected_mask[idx] = True
        min_dist = np.minimum(min_dist, squared_distances_to_point(features, features[idx]))
        min_dist[selected_mask] = -np.inf
    return selected


def kmeans_plus_plus_indices(embeddings, count, seed):
    """BADGE k-means++ seeding, with the first center at maximum gradient norm."""
    count = min(max(0, int(count)), len(embeddings))
    if count == 0:
        return []
    rng = np.random.default_rng(seed)
    norms = np.einsum("ij,ij->i", embeddings, embeddings, optimize=True)
    first = int(np.argmax(norms))
    chosen = [first]
    chosen_mask = np.zeros(len(embeddings), dtype=bool)
    chosen_mask[first] = True
    min_dist = squared_distances_to_point(embeddings, embeddings[first]).astype(np.float64)
    min_dist[first] = 0.0

    while len(chosen) < count:
        weights = np.maximum(min_dist, 0.0)
        weights[chosen_mask] = 0.0
        weight_sum = float(weights.sum())
        if not np.isfinite(weight_sum) or weight_sum <= eps:
            remaining = np.flatnonzero(~chosen_mask)
            if len(remaining) == 0:
                break
            next_idx = int(remaining[0])
        else:
            next_idx = int(rng.choice(len(embeddings), p=weights / weight_sum))
            if chosen_mask[next_idx]:
                next_idx = int(np.flatnonzero(~chosen_mask)[0])
        chosen.append(next_idx)
        chosen_mask[next_idx] = True
        min_dist = np.minimum(
            min_dist, squared_distances_to_point(embeddings, embeddings[next_idx])
        )
        min_dist[chosen_mask] = 0.0
    return chosen


@torch.no_grad()
def predict_scalar_batched(model, features, ids, device, batch_size=512):
    model.eval()
    if len(ids) == 0:
        return np.array([], dtype=np.float32)
    outputs = []
    for start in range(0, len(ids), batch_size):
        end = min(start + batch_size, len(ids))
        x = torch.from_numpy(features[ids[start:end]]).float().to(device)
        outputs.append(model(x).detach().cpu())
        del x
    return torch.cat(outputs).numpy()


def pairwise_ranking_loss(pred_loss, true_loss):
    """Rank adjacent sample pairs by observed loss with a unit-margin objective."""
    if pred_loss.shape[0] < 2:
        return pred_loss.sum() * 0.0
    left = pred_loss[0::2]
    right = pred_loss[1::2]
    true_left = true_loss[0::2]
    true_right = true_loss[1::2]
    pair_num = min(left.shape[0], right.shape[0])
    if pair_num == 0:
        return pred_loss.sum() * 0.0
    left = left[:pair_num]
    right = right[:pair_num]
    target = torch.where(true_left[:pair_num] > true_right[:pair_num], 1.0, -1.0)
    return F.margin_ranking_loss(left, right, target, margin=1.0)


def train_loss_predictor(features, labels, sample_ids, args, device, smooth_ranking=False):
    """Learn selected-sample loss rankings for Learning Loss or TA-VAAL.

    Targets come from a fixed auxiliary classifier. TA-VAAL requests the smooth
    pairwise logistic objective; Learning Loss uses margin ranking.
    """
    classifier = train_classifier(features, labels, sample_ids, args, device)
    predictor = LossPredictionNet(features.shape[1], args.hidden_dim).to(device)
    x = torch.from_numpy(features[sample_ids]).float()
    y = torch.from_numpy(labels[sample_ids]).long()
    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=min(args.train_batch_size, max(2, len(sample_ids))),
        shuffle=True,
        drop_last=False,
    )
    optimizer = torch.optim.AdamW(
        predictor.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    classifier.eval()
    for _ in range(args.loss_predictor_epochs):
        predictor.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            with torch.no_grad():
                true_loss = F.cross_entropy(classifier(bx), by, reduction="none")
            pred_loss = predictor(bx)
            if smooth_ranking:
                if pred_loss.shape[0] < 2:
                    loss = F.smooth_l1_loss(pred_loss, true_loss)
                else:
                    left = pred_loss[0::2]
                    right = pred_loss[1::2]
                    true_left = true_loss[0::2]
                    true_right = true_loss[1::2]
                    pair_num = min(left.shape[0], right.shape[0])
                    labels_pair = (true_left[:pair_num] > true_right[:pair_num]).float()
                    logits_pair = left[:pair_num] - right[:pair_num]
                    loss = F.binary_cross_entropy_with_logits(logits_pair, labels_pair)
            else:
                loss = pairwise_ranking_loss(pred_loss, true_loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return classifier, predictor


def select_by_top_scores(scores, unselected_ids, batch_size):
    top_k = min(batch_size, len(unselected_ids))
    if top_k <= 0:
        return []
    top_local = np.argpartition(-scores, top_k - 1)[:top_k]
    top_local = top_local[np.argsort(-scores[top_local])]
    return [int(unselected_ids[idx]) for idx in top_local]


def select_margin(args, train_features, train_labels, sample_num, seed):
    """Best-versus-second-best margin sampling with iterative label feedback."""
    features, labels = to_numpy(train_features, train_labels)
    sample_ids = init_class_centers(features, labels, args.num_classes)
    if len(sample_ids) >= sample_num:
        return sample_ids[:sample_num].astype(int).tolist()
    all_ids = np.arange(len(labels), dtype=np.int64)
    unselected_mask = np.ones(len(labels), dtype=bool)
    unselected_mask[sample_ids] = False
    batch_size = get_batch_size(args, sample_num)
    device = torch.device(
        args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu"
    )
    print(f"Margin: init={len(sample_ids)}, target={sample_num}, batch_size={batch_size}")

    while len(sample_ids) < sample_num:
        model = train_classifier(features, labels, sample_ids, args, device)
        unselected_ids = all_ids[unselected_mask]
        current_batch = min(batch_size, sample_num - len(sample_ids), len(unselected_ids))
        probabilities, _ = predict_probabilities_and_embeddings(
            model, features, unselected_ids, device, args.inference_batch_size
        )
        sorted_probabilities = np.sort(probabilities, axis=1)
        if probabilities.shape[1] >= 2:
            margins = sorted_probabilities[:, -1] - sorted_probabilities[:, -2]
        else:
            margins = sorted_probabilities[:, -1]
        chosen = select_by_top_scores(-margins, unselected_ids, current_batch)
        sample_ids = np.concatenate([sample_ids, np.asarray(chosen, dtype=np.int64)])
        unselected_mask[chosen] = False
        del model, probabilities, sorted_probabilities, margins
        release_memory()
        print(f"Margin selected {len(sample_ids)}/{sample_num}")
    return [int(idx) for idx in sample_ids[:sample_num]]


def select_core_set(args, train_features, train_labels, sample_num, seed):
    """ICLR 2018 Core-Set using greedy k-center in the pretrained feature space."""
    features, labels = to_numpy(train_features, train_labels)
    initial_ids = init_class_centers(features, labels, args.num_classes)
    selected = kcenter_greedy(features, sample_num, initial_ids)
    print(f"Core-Set selected {len(selected)}/{sample_num}")
    return selected


def select_badge(args, train_features, train_labels, sample_num, seed):
    """ICLR 2020 BADGE using pseudo-label gradient embeddings and k-means++ seeding."""
    features, labels = to_numpy(train_features, train_labels)
    sample_ids = init_class_centers(features, labels, args.num_classes)
    if len(sample_ids) >= sample_num:
        return sample_ids[:sample_num].astype(int).tolist()
    all_ids = np.arange(len(labels), dtype=np.int64)
    unselected_mask = np.ones(len(labels), dtype=bool)
    unselected_mask[sample_ids] = False
    batch_size = get_batch_size(args, sample_num)
    device = torch.device(
        args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu"
    )
    round_id = 0
    print(f"BADGE: init={len(sample_ids)}, target={sample_num}, batch_size={batch_size}")

    while len(sample_ids) < sample_num:
        model = train_classifier(features, labels, sample_ids, args, device)
        unselected_ids = all_ids[unselected_mask]
        current_batch = min(batch_size, sample_num - len(sample_ids), len(unselected_ids))
        probabilities, embeddings = predict_probabilities_and_embeddings(
            model, features, unselected_ids, device, args.inference_batch_size
        )
        pseudo_labels = np.argmax(probabilities, axis=1)
        residual = probabilities.copy()
        residual[np.arange(len(residual)), pseudo_labels] -= 1.0
        gradient_embeddings = np.einsum("nc,nh->nch", residual, embeddings, optimize=True).reshape(
            len(unselected_ids), -1
        )
        local_ids = kmeans_plus_plus_indices(gradient_embeddings, current_batch, seed + round_id)
        chosen = [int(unselected_ids[idx]) for idx in local_ids]
        sample_ids = np.concatenate([sample_ids, np.asarray(chosen, dtype=np.int64)])
        unselected_mask[chosen] = False
        round_id += 1
        del model, probabilities, embeddings, residual, gradient_embeddings
        release_memory()
        print(f"BADGE selected {len(sample_ids)}/{sample_num}")
    return [int(idx) for idx in sample_ids[:sample_num]]


def allocate_capacity_budget(capacities, budget):
    """Proportional allocation with one retained core per non-empty pseudo-class."""
    capacities = np.asarray(capacities, dtype=np.int64)
    allocation = np.zeros_like(capacities)
    nonempty = np.flatnonzero(capacities > 0)
    budget = min(int(budget), int(capacities.sum()))
    if budget <= 0 or len(nonempty) == 0:
        return allocation
    if budget >= len(nonempty):
        allocation[nonempty] = 1
    remaining = budget - int(allocation.sum())
    if remaining <= 0:
        return allocation

    weights = capacities.astype(np.float64) / capacities.sum()
    ideal_extra = weights * remaining
    extra = np.minimum(np.floor(ideal_extra).astype(np.int64), capacities - allocation)
    allocation += extra
    remaining = budget - int(allocation.sum())
    while remaining > 0:
        available = np.flatnonzero(allocation < capacities)
        if len(available) == 0:
            break
        priority = ideal_extra[available] - (allocation[available] - (capacities[available] > 0))
        idx = int(available[np.argmax(priority)])
        allocation[idx] += 1
        remaining -= 1
    return allocation


def pairwise_euclidean(left, right=None):
    """Compute Euclidean distances without materializing an n x m x d tensor."""
    symmetric = right is None
    left = np.ascontiguousarray(left, dtype=np.float32)
    right = left if symmetric else np.ascontiguousarray(right, dtype=np.float32)

    left_norm = np.einsum("ij,ij->i", left, left, optimize=True)
    right_norm = left_norm if symmetric else np.einsum("ij,ij->i", right, right, optimize=True)
    distances = np.matmul(left, right.T)
    distances *= -2.0
    distances += left_norm[:, None]
    distances += right_norm[None, :]
    np.maximum(distances, 0.0, out=distances)
    np.sqrt(distances, out=distances)
    if symmetric:
        np.fill_diagonal(distances, 0.0)
    return distances


def bilaf_density_denoise(features, clusters, core_ids, args):
    """BiLAF density expansion followed by removal of the outermost samples."""
    denoised = []
    for cluster_id, cluster in enumerate(clusters):
        cluster = list(dict.fromkeys(int(idx) for idx in cluster))
        core_id = int(core_ids[cluster_id])
        if core_id not in cluster:
            cluster.insert(0, core_id)
        if len(cluster) < 5 or args.bilaf_remove_percentage <= 0:
            denoised.append(cluster)
            continue

        cluster_features = features[cluster]
        distances = pairwise_euclidean(cluster_features)
        core_local = cluster.index(core_id)
        cycle_size = max(1, int(len(cluster) * args.bilaf_cycle_percentage))
        ordered = np.argsort(distances[core_local])[:cycle_size].astype(int).tolist()
        included = np.zeros(len(cluster), dtype=bool)
        included[ordered] = True

        while not np.all(included):
            candidate_ids = np.flatnonzero(~included)
            included_ids = np.flatnonzero(included)
            density_scores = []
            for local_idx in candidate_ids:
                nearest = np.partition(
                    distances[local_idx, included_ids],
                    min(args.bilaf_density_neighbors, len(included_ids)) - 1,
                )[: min(args.bilaf_density_neighbors, len(included_ids))]
                density_scores.append((float(np.mean(nearest)), int(local_idx)))
            density_scores.sort()
            new_ids = [idx for _, idx in density_scores[:cycle_size]]
            included[new_ids] = True
            ordered.extend(new_ids)

        keep_count = max(1, int(len(ordered) * (1.0 - args.bilaf_remove_percentage)))
        kept_local = ordered[:keep_count]
        if core_local not in kept_local:
            kept_local[-1] = core_local
        denoised.append([cluster[idx] for idx in dict.fromkeys(kept_local)])
    return denoised


def bilaf_boundary_selection(features, clusters, core_ids, budget, opponent_penalty):
    """Boundary selection from the official BiLAF score and opponent penalty."""
    core_ids = [int(idx) for idx in core_ids]
    core_features = features[core_ids]
    allocation = allocate_capacity_budget([len(cluster) for cluster in clusters], budget)
    selected = []

    for cluster_id, (cluster, class_budget) in enumerate(zip(clusters, allocation)):
        cluster = list(dict.fromkeys(int(idx) for idx in cluster))
        class_budget = min(int(class_budget), len(cluster))
        if class_budget <= 0:
            continue
        core_id = core_ids[cluster_id]
        if core_id not in cluster:
            cluster.insert(0, core_id)
            class_budget = min(class_budget, len(cluster))
        if class_budget >= len(cluster) or len(core_ids) == 1:
            chosen = kcenter_greedy(features[cluster], class_budget, [cluster.index(core_id)])
            selected.extend(cluster[idx] for idx in chosen)
            continue

        cluster_features = features[cluster]
        inner_dist = pairwise_euclidean(cluster_features)
        inner_score = inner_dist.mean(axis=1)
        outer_dist = pairwise_euclidean(cluster_features, core_features)
        outer_dist[:, cluster_id] = np.inf
        outer_score = outer_dist.min(axis=1)
        opponent = outer_dist.argmin(axis=1)
        penalties = np.ones(len(core_ids), dtype=np.float64)
        core_local = cluster.index(core_id)
        chosen_local = [core_local]
        candidates = set(range(len(cluster))) - {core_local}
        invalid_per_node = max(1, len(cluster) // max(1, class_budget))

        while len(chosen_local) < class_budget and candidates:
            last = chosen_local[-1]
            remaining_needed = class_budget - len(chosen_local)
            ordered_near = sorted(candidates, key=lambda idx: inner_dist[last, idx])
            removable = min(invalid_per_node, max(0, len(candidates) - remaining_needed))
            candidates.difference_update(ordered_near[:removable])
            if last != core_local:
                penalties[opponent[last]] *= opponent_penalty
            if not candidates:
                break
            best = min(
                candidates,
                key=lambda idx: (
                    (outer_score[idx] * penalties[opponent[idx]] - inner_score[idx])
                    / max(outer_score[idx], inner_score[idx], eps),
                    idx,
                ),
            )
            chosen_local.append(int(best))
            candidates.remove(best)
        selected.extend(cluster[idx] for idx in chosen_local)

    selected = list(dict.fromkeys(selected))
    if len(selected) < budget:
        selected = kcenter_greedy(features, budget, selected)
    return selected[:budget]


def select_bilaf(args, train_features, train_labels, sample_num, seed):
    """NeurIPS 2024 BiLAF: ActiveFT cores, density denoising, boundary selection."""
    features, _ = to_numpy(train_features, train_labels)
    core_num = max(2, int(round(sample_num * args.bilaf_core_ratio)))
    core_num = min(sample_num, len(features), core_num)
    if core_num >= sample_num:
        return select_core_set(args, train_features, train_labels, sample_num, seed)

    # Reuse the repository's ActiveFT optimizer for BiLAF's first-stage cores.
    from baselines.activeft import select_activeft as optimize_activeft_dist

    activeft_args = argparse.Namespace(
        device=args.device,
        temperature=args.bilaf_activeft_temperature,
        init=args.bilaf_activeft_init,
        distance="euclidean",
        balance=1.0,
        optimizer=args.bilaf_activeft_optimizer,
        lr=args.bilaf_activeft_lr,
        scheduler="none",
        max_iter=args.bilaf_activeft_iterations,
        cache_features_gpu=False,
        loss_sample_size=args.bilaf_activeft_loss_sample_size,
        loss_batch_size=args.bilaf_activeft_loss_batch_size,
        centroid_batch_size=args.bilaf_activeft_centroid_batch_size,
        feature_batch_size=args.bilaf_activeft_feature_batch_size,
        selection_topk=args.bilaf_activeft_selection_topk,
        threshold=args.bilaf_activeft_threshold,
        early_stop_patience=args.bilaf_activeft_early_stop_patience,
    )
    normalized = F.normalize(torch.from_numpy(features).float(), dim=1)
    core_ids = optimize_activeft_dist(normalized, core_num, activeft_args)
    core_ids = list(dict.fromkeys(int(idx) for idx in core_ids))
    if len(core_ids) < core_num:
        core_ids = kcenter_greedy(features, core_num, core_ids)

    core_features = features[core_ids]
    nearest_core = np.empty(len(features), dtype=np.int64)
    chunk_size = max(1, args.bilaf_distance_chunk_size)
    for start in range(0, len(features), chunk_size):
        end = min(start + chunk_size, len(features))
        distances = pairwise_euclidean(features[start:end], core_features)
        nearest_core[start:end] = np.argmin(distances, axis=1)
    clusters = [np.flatnonzero(nearest_core == idx).astype(int).tolist() for idx in range(core_num)]
    for cluster_id, core_id in enumerate(core_ids):
        if core_id not in clusters[cluster_id]:
            clusters[cluster_id].append(core_id)
    clusters = bilaf_density_denoise(features, clusters, core_ids, args)
    selected = bilaf_boundary_selection(
        features, clusters, core_ids, sample_num, args.bilaf_opponent_penalty
    )
    print(
        f"BiLAF selected {len(selected)}/{sample_num}, cores={core_num}, "
        f"clusters={[len(cluster) for cluster in clusters]}"
    )
    return selected


def select_learning_loss(args, train_features, train_labels, sample_num, seed):
    """Learning Loss: rank candidates by predicted loss and expand the selected subset."""
    features, labels = to_numpy(train_features, train_labels)
    sample_ids = init_class_centers(features, labels, args.num_classes)
    if len(sample_ids) >= sample_num:
        return sample_ids[:sample_num].astype(int).tolist()
    all_ids = np.arange(len(labels))
    unselected_mask = np.ones(len(labels), dtype=bool)
    unselected_mask[sample_ids] = False
    batch_size = get_batch_size(args, sample_num)
    device = torch.device(
        args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu"
    )
    iter_times = sample_num - len(sample_ids)
    print(f"LearningLoss: init={len(sample_ids)}, target={sample_num}, batch_size={batch_size}")
    for batch_start in range(0, iter_times, batch_size):
        batch_end = min(batch_start + batch_size, iter_times)
        current_batch = batch_end - batch_start
        classifier, predictor = train_loss_predictor(features, labels, sample_ids, args, device)
        unselected_ids = all_ids[unselected_mask]
        scores = predict_scalar_batched(
            predictor, features, unselected_ids, device, args.inference_batch_size
        )
        chosen = select_by_top_scores(scores, unselected_ids, current_batch)
        sample_ids = np.concatenate([sample_ids, np.asarray(chosen, dtype=np.int64)])
        unselected_mask[chosen] = False
        del classifier, predictor, scores
        release_memory()
        print(f"LearningLoss selected {len(sample_ids)}/{sample_num}")
    return [int(idx) for idx in sample_ids[:sample_num]]


def train_vaal_models(features, sample_ids, unselected_ids, args, device, rank_scores=None):
    """Fit the feature VAE and discriminator on selected/unselected candidate partitions."""
    input_dim = features.shape[1]
    cond_dim = 1 if rank_scores is not None else 0
    vae = FeatureVAE(input_dim, args.vae_latent_dim, args.hidden_dim, cond_dim).to(device)
    disc_input_dim = args.vae_latent_dim + cond_dim
    discriminator = Discriminator(disc_input_dim, args.hidden_dim).to(device)
    opt_vae = torch.optim.AdamW(vae.parameters(), lr=args.vae_lr, weight_decay=args.weight_decay)
    opt_disc = torch.optim.AdamW(
        discriminator.parameters(), lr=args.vae_lr, weight_decay=args.weight_decay
    )

    labeled = torch.from_numpy(features[sample_ids]).float()
    unlabeled = torch.from_numpy(features[unselected_ids]).float()
    labeled_ids = torch.from_numpy(np.asarray(sample_ids, dtype=np.int64))
    unlabeled_ids = torch.from_numpy(np.asarray(unselected_ids, dtype=np.int64))
    min_len = min(len(labeled), len(unlabeled))
    if min_len == 0:
        return vae, discriminator
    label_loader = DataLoader(
        TensorDataset(labeled, labeled_ids),
        batch_size=min(args.train_batch_size, len(labeled)),
        shuffle=True,
        drop_last=True,
    )
    unlabel_loader = DataLoader(
        TensorDataset(unlabeled, unlabeled_ids),
        batch_size=min(args.train_batch_size, len(unlabeled)),
        shuffle=True,
        drop_last=True,
    )
    bce = nn.BCEWithLogitsLoss()

    for _ in range(args.vaal_epochs):
        for (xl, id_l), (xu, id_u) in zip(label_loader, unlabel_loader):
            xl = xl.to(device)
            xu = xu.to(device)
            if cond_dim:
                rl = rank_scores[id_l.numpy()]
                ru = rank_scores[id_u.numpy()]
                cl = torch.from_numpy(rl.reshape(-1, 1)).float().to(device)
                cu = torch.from_numpy(ru.reshape(-1, 1)).float().to(device)
            else:
                cl = cu = None

            recon_l, mu_l, logvar_l, z_l = vae(xl, cl)
            recon_u, mu_u, logvar_u, z_u = vae(xu, cu)
            recon_loss = F.mse_loss(recon_l, xl) + F.mse_loss(recon_u, xu)
            kl_loss = -0.5 * torch.mean(1 + logvar_l - mu_l.pow(2) - logvar_l.exp())
            kl_loss = kl_loss - 0.5 * torch.mean(1 + logvar_u - mu_u.pow(2) - logvar_u.exp())
            if cond_dim:
                d_l_in = torch.cat([z_l, cl], dim=1)
                d_u_in = torch.cat([z_u, cu], dim=1)
            else:
                d_l_in = z_l
                d_u_in = z_u
            adv_loss = bce(discriminator(d_l_in), torch.ones(len(d_l_in), device=device))
            adv_loss = adv_loss + bce(discriminator(d_u_in), torch.ones(len(d_u_in), device=device))
            vae_loss = recon_loss + args.vae_beta * kl_loss + args.vae_adv_weight * adv_loss
            opt_vae.zero_grad()
            vae_loss.backward()
            opt_vae.step()

            with torch.no_grad():
                _, _, _, z_l = vae(xl, cl)
                _, _, _, z_u = vae(xu, cu)
            if cond_dim:
                d_l_in = torch.cat([z_l, cl], dim=1)
                d_u_in = torch.cat([z_u, cu], dim=1)
            else:
                d_l_in = z_l
                d_u_in = z_u
            disc_loss = bce(discriminator(d_l_in), torch.ones(len(d_l_in), device=device))
            disc_loss = disc_loss + bce(
                discriminator(d_u_in), torch.zeros(len(d_u_in), device=device)
            )
            opt_disc.zero_grad()
            disc_loss.backward()
            opt_disc.step()
    return vae, discriminator


def select_vaal(args, train_features, train_labels, sample_num, seed, task_aware=False):
    """Run variational adversarial selection, optionally conditioned on task ranks.
    
    The manuscript TA-VAAL baseline sets task_aware=True. The unconditioned
    VAAL branch is retained as shared implementation support."""
    features, labels = to_numpy(train_features, train_labels)
    sample_ids = init_class_centers(features, labels, args.num_classes)
    if len(sample_ids) >= sample_num:
        return sample_ids[:sample_num].astype(int).tolist()
    all_ids = np.arange(len(labels))
    unselected_mask = np.ones(len(labels), dtype=bool)
    unselected_mask[sample_ids] = False
    batch_size = get_batch_size(args, sample_num)
    device = torch.device(
        args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu"
    )
    iter_times = sample_num - len(sample_ids)
    method_name = "TA-VAAL" if task_aware else "VAAL"
    print(f"{method_name}: init={len(sample_ids)}, target={sample_num}, batch_size={batch_size}")

    for batch_start in range(0, iter_times, batch_size):
        batch_end = min(batch_start + batch_size, iter_times)
        current_batch = batch_end - batch_start
        unselected_ids = all_ids[unselected_mask]
        rank_scores = None
        if task_aware:
            classifier, ranker = train_loss_predictor(
                features, labels, sample_ids, args, device, smooth_ranking=True
            )
            rank_scores = predict_scalar_batched(
                ranker,
                features,
                np.arange(len(features), dtype=np.int64),
                device,
                args.inference_batch_size,
            )
            rank_scores = normalize_scores(rank_scores).astype(np.float32)
            del classifier, ranker
            release_memory()
        vae, discriminator = train_vaal_models(
            features, sample_ids, unselected_ids, args, device, rank_scores
        )
        vae.eval()
        discriminator.eval()
        score_chunks = []
        with torch.no_grad():
            for score_start in range(0, len(unselected_ids), args.inference_batch_size):
                score_end = min(score_start + args.inference_batch_size, len(unselected_ids))
                ids_chunk = unselected_ids[score_start:score_end]
                x_un = torch.from_numpy(features[ids_chunk]).float().to(device)
                if task_aware:
                    cond = (
                        torch.from_numpy(rank_scores[ids_chunk].reshape(-1, 1)).float().to(device)
                    )
                else:
                    cond = None
                mu, _ = vae.encode(x_un, cond)
                d_in = torch.cat([mu, cond], dim=1) if task_aware else mu
                score_chunks.append(torch.sigmoid(discriminator(d_in)).detach().cpu())
                del x_un, cond, mu, d_in
        labeled_prob = torch.cat(score_chunks).numpy()
        scores = -labeled_prob
        chosen = select_by_top_scores(scores, unselected_ids, current_batch)
        sample_ids = np.concatenate([sample_ids, np.asarray(chosen, dtype=np.int64)])
        unselected_mask[chosen] = False
        del vae, discriminator, labeled_prob, scores
        release_memory()
        print(f"{method_name} selected {len(sample_ids)}/{sample_num}")
    return [int(idx) for idx in sample_ids[:sample_num]]


def select_diverse_by_kmeans(features, candidate_ids, batch_size, seed):
    """Choose cluster representatives from ALFA-Mix's prediction-changing candidates."""
    candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
    if len(candidate_ids) <= batch_size:
        return [int(idx) for idx in candidate_ids]
    candidate_features = features[candidate_ids]
    kmeans = KMeans(n_clusters=batch_size, n_init=10, random_state=seed)
    cluster_ids = kmeans.fit_predict(candidate_features)
    chosen = []
    for cluster in range(batch_size):
        local = np.where(cluster_ids == cluster)[0]
        if len(local) == 0:
            continue
        center = kmeans.cluster_centers_[cluster]
        distances = np.linalg.norm(candidate_features[local] - center, axis=1)
        chosen.append(int(candidate_ids[local[np.argmin(distances)]]))
    if len(chosen) < batch_size:
        remaining = [idx for idx in candidate_ids.tolist() if idx not in set(chosen)]
        chosen.extend(remaining[: batch_size - len(chosen)])
    return chosen[:batch_size]


def select_alfa_mix(args, train_features, train_labels, sample_num, seed):
    """ALFA-Mix: identify feature mixtures that change predictions, then select diverse candidates."""
    features, labels = to_numpy(train_features, train_labels)
    sample_ids = init_class_centers(features, labels, args.num_classes)
    if len(sample_ids) >= sample_num:
        return sample_ids[:sample_num].astype(int).tolist()
    all_ids = np.arange(len(labels))
    unselected_mask = np.ones(len(labels), dtype=bool)
    unselected_mask[sample_ids] = False
    batch_size = get_batch_size(args, sample_num)
    device = torch.device(
        args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu"
    )
    iter_times = sample_num - len(sample_ids)
    print(f"ALFA-Mix: init={len(sample_ids)}, target={sample_num}, batch_size={batch_size}")

    for batch_start in range(0, iter_times, batch_size):
        batch_end = min(batch_start + batch_size, iter_times)
        current_batch = batch_end - batch_start
        model = train_classifier(features, labels, sample_ids, args, device)
        unselected_ids = all_ids[unselected_mask]
        entropy_un, logits_un = predict_entropy(
            model, features, unselected_ids, device, args.inference_batch_size
        )
        pred_un = np.argmax(logits_un, axis=1)

        anchors = []
        for cls in range(args.num_classes):
            cls_selected = [idx for idx in sample_ids if labels[idx] == cls]
            if len(cls_selected) == 0:
                continue
            anchors.append(np.mean(features[cls_selected], axis=0))
        anchors = np.asarray(anchors, dtype=np.float32)
        candidates = []
        alpha_grid = np.linspace(
            args.alfa_alpha_min, args.alfa_alpha_max, args.alfa_steps, dtype=np.float32
        )
        model.eval()
        feature_dim = features.shape[1]
        # Vectorized ALFA-Mix: build all (anchor, alpha) mixes for a chunk of
        # unselected samples and run a single batched forward pass. A sample is a
        # candidate if any mix flips its prediction, matching the per-sample loop.
        if len(anchors) > 0 and len(unselected_ids) > 0:
            num_anchors = anchors.shape[0]
            num_alphas = alpha_grid.shape[0]
            mix_chunk = int(getattr(args, "alfa_mix_chunk", 0))
            if mix_chunk <= 0:
                memory_budget_mb = max(16, int(getattr(args, "alfa_mix_memory_mb", 128)))
                bytes_per_sample = max(1, num_anchors * num_alphas * feature_dim * 4)
                mix_chunk = max(1, int(memory_budget_mb * 1024 * 1024 // bytes_per_sample))
                mix_chunk = min(mix_chunk, 256)
            anchors_t = torch.from_numpy(anchors).float().to(device)
            alphas_t = torch.from_numpy(alpha_grid).float().to(device)
            term1 = alphas_t.view(1, num_alphas, 1) * anchors_t.view(num_anchors, 1, feature_dim)
            with torch.no_grad():
                for chunk_start in range(0, len(unselected_ids), mix_chunk):
                    chunk_end = min(chunk_start + mix_chunk, len(unselected_ids))
                    chunk_ids = unselected_ids[chunk_start:chunk_end]
                    c = len(chunk_ids)
                    base = torch.from_numpy(features[chunk_ids]).float().to(device)
                    term2 = (1.0 - alphas_t).view(1, num_alphas, 1) * base.view(c, 1, feature_dim)
                    mixed = term1.unsqueeze(0) + term2.view(c, 1, num_alphas, feature_dim)
                    mixed = mixed.reshape(c * num_anchors * num_alphas, feature_dim)
                    preds = torch.argmax(model(mixed), dim=1).view(c, num_anchors, num_alphas)
                    pred_un_chunk = (
                        torch.from_numpy(pred_un[chunk_start:chunk_end]).to(device).view(c, 1, 1)
                    )
                    flipped_mask = (preds != pred_un_chunk).any(dim=1).any(dim=1)
                    for local_idx in torch.nonzero(flipped_mask, as_tuple=False).flatten().tolist():
                        candidates.append(int(chunk_ids[local_idx]))
                    del base, term2, mixed, preds, pred_un_chunk, flipped_mask
            del anchors_t, alphas_t, term1

        if len(candidates) < current_batch:
            fallback = select_by_top_scores(entropy_un, unselected_ids, current_batch)
            candidates = list(dict.fromkeys(candidates + fallback))
        chosen = select_diverse_by_kmeans(features, candidates, current_batch, seed + batch_start)
        sample_ids = np.concatenate([sample_ids, np.asarray(chosen, dtype=np.int64)])
        unselected_mask[chosen] = False
        del model, logits_un, pred_un, entropy_un
        release_memory()
        print(f"ALFA-Mix selected {len(sample_ids)}/{sample_num}, candidates={len(candidates)}")
    return [int(idx) for idx in sample_ids[:sample_num]]


def select_feature_baseline(args, train_features, train_labels, sample_num, seed):
    """Dispatch feature-level baseline selection without using D_test.
"""
    method = args.baseline_method.lower()
    if method == "learning_loss":
        return select_learning_loss(args, train_features, train_labels, sample_num, seed)
    if method == "ta_vaal":
        return select_vaal(args, train_features, train_labels, sample_num, seed, task_aware=True)
    if method == "alfa_mix":
        return select_alfa_mix(args, train_features, train_labels, sample_num, seed)
    if method == "margin":
        return select_margin(args, train_features, train_labels, sample_num, seed)
    if method == "core_set":
        return select_core_set(args, train_features, train_labels, sample_num, seed)
    if method == "badge":
        return select_badge(args, train_features, train_labels, sample_num, seed)
    if method == "bilaf":
        return select_bilaf(args, train_features, train_labels, sample_num, seed)
    raise ValueError(f"Unknown baseline_method: {args.baseline_method}")


def infer_num_classes(dataset_name):
    if dataset_name in {"BNCI2014_001", "BNCI2014_004", "BNCI2015_001"}:
        return 2
    if dataset_name == "BNCI2014_001-4":
        return 4
    raise NotImplementedError(f"Unknown dataset: {dataset_name}")


def main(args, subject, seed):
    print(
        f"[{args.baseline_method}][LOAD] dataset={args.dataset_name}, percent={args.percent}, "
        f"seed={seed}, subject={subject}, feature={args.train_feature_path}",
        flush=True,
    )
    if not 0 < args.percent <= 100:
        raise ValueError("Selection percentage must be in (0, 100]")
    train_features, train_labels = load_train_data(args.train_feature_path)
    args.num_classes = infer_num_classes(args.dataset_name)
    total_num = train_features.shape[0]
    if args.subject_mode == "within":
        expected_size = WITHIN_TRAIN_SIZES.get(args.dataset_name)
        if expected_size is not None and total_num != expected_size:
            raise ValueError(
                f"Within feature has {total_num} rows, expected {expected_size} "
                "from the circular 80/20 protocol. Re-run feature extraction: "
                f"{args.train_feature_path}"
            )
    sample_num = max(args.num_classes, int(total_num * args.percent * 0.01))
    sample_num = min(sample_num, total_num)

    output_path = resolve_output_path(args, subject, seed)
    print(
        f"[{args.baseline_method}][INFO] dataset={args.dataset_name}, subject={subject}, "
        f"total={total_num}, classes={args.num_classes}, select={sample_num}, output={output_path}",
        flush=True,
    )

    sample_ids = select_feature_baseline(args, train_features, train_labels, sample_num, seed)
    sample_ids = list(dict.fromkeys(int(idx) for idx in sample_ids))
    sample_ids = ensure_sample_budget(sample_ids, train_features, sample_num, seed)
    sample_ids = sorted(sample_ids[:sample_num])
    if len(sample_ids) != sample_num or len(set(sample_ids)) != sample_num:
        raise RuntimeError(
            f"{args.baseline_method} returned an invalid selection: "
            f"expected {sample_num} unique ids, got {len(set(sample_ids))}"
        )
    print(f"[{args.baseline_method}][SAVE] save {len(sample_ids)} ids -> {output_path}", flush=True)
    with open(output_path, "w") as file:
        json.dump(sample_ids, file)
    release_memory()
    print(
        f"[{args.baseline_method}][DONE] dataset={args.dataset_name}, percent={args.percent}, seed={seed}, subject={subject}",
        flush=True,
    )


BASELINE_OUTPUT_DIRS = {
    "cbramod": {
        "learning_loss": _paths.RUNTIME_ROOT + '/indices/cbramod/learning_loss',
        "ta_vaal": _paths.RUNTIME_ROOT + '/indices/cbramod/ta_vaal',
        "alfa_mix": _paths.RUNTIME_ROOT + '/indices/cbramod/alfa_mix',
        "margin": _paths.RUNTIME_ROOT + '/indices/cbramod/margin',
        "core_set": _paths.RUNTIME_ROOT + '/indices/cbramod/core_set',
        "badge": _paths.RUNTIME_ROOT + '/indices/cbramod/badge',
        "bilaf": _paths.RUNTIME_ROOT + '/indices/cbramod/bilaf',
    },
    "mirepnet": {
        "learning_loss": _paths.RUNTIME_ROOT + '/indices/mirepnet/learning_loss',
        "ta_vaal": _paths.RUNTIME_ROOT + '/indices/mirepnet/ta_vaal',
        "alfa_mix": _paths.RUNTIME_ROOT + '/indices/mirepnet/alfa_mix',
        "margin": _paths.RUNTIME_ROOT + '/indices/mirepnet/margin',
        "core_set": _paths.RUNTIME_ROOT + '/indices/mirepnet/core_set',
        "badge": _paths.RUNTIME_ROOT + '/indices/mirepnet/badge',
        "bilaf": _paths.RUNTIME_ROOT + '/indices/mirepnet/bilaf',
    },
}


def resolve_output_dir(args):
    if args.output_dir:
        return args.output_dir
    return BASELINE_OUTPUT_DIRS[args.model][args.baseline_method]


def resolve_output_path(args, subject, seed):
    filename = (
        f"{args.baseline_method}_{args.dataset_name}_{subject}_idx_percent_"
        f"{format(float(args.percent), 'g')}_seed{seed}.json"
    )
    output_dir = os.path.join(resolve_output_dir(args), args.subject_mode, args.dataset_name)
    os.makedirs(output_dir, exist_ok=True)
    return os.path.join(output_dir, filename)


def build_arg_parser():
    parser = argparse.ArgumentParser("Feature-level active learning baselines")
    parser.add_argument(
        "--baseline_method",
        default="margin",
        choices=["margin", "core_set", "learning_loss", "badge", "ta_vaal", "alfa_mix", "bilaf"],
        help="Manuscript feature-level selection method",
    )
    parser.add_argument("--percent", default=30, type=float, help="Sample percent.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model", choices=sorted(MODEL_FEATURE_PATHS), default=DEFAULT_MODEL_NAME)
    parser.add_argument("--dataset_name", default="BNCI2014_001", type=str)
    parser.add_argument("--subject_mode", type=str, default="cross", choices=["within", "cross"])
    parser.add_argument("--output_dir", default=None, type=str)
    parser.add_argument("--train_feature_path", default=None, type=str)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--vae_lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--classifier_epochs", type=int, default=10)
    parser.add_argument("--loss_predictor_epochs", type=int, default=10)
    parser.add_argument("--vaal_epochs", type=int, default=10)
    parser.add_argument("--train_batch_size", type=int, default=64)
    parser.add_argument(
        "--selection_batch_size",
        type=int,
        default=0,
        help="Fixed samples added per active-selection round. Use 0 to derive it from selection_batch_ratio.",
    )
    parser.add_argument(
        "--selection_batch_ratio",
        type=float,
        default=0.05,
        help="Samples added per active-selection round as a ratio of the final selected sample count.",
    )
    parser.add_argument("--inference_batch_size", type=int, default=256)
    parser.add_argument("--vae_latent_dim", type=int, default=32)
    parser.add_argument("--vae_beta", type=float, default=1.0)
    parser.add_argument("--vae_adv_weight", type=float, default=1.0)
    parser.add_argument("--alfa_alpha_min", type=float, default=0.05)
    parser.add_argument("--alfa_alpha_max", type=float, default=0.5)
    parser.add_argument("--alfa_steps", type=int, default=5)
    parser.add_argument(
        "--alfa_mix_chunk",
        type=int,
        default=0,
        help="Unselected samples per vectorized ALFA-Mix batch. Use 0 to size it automatically from alfa_mix_memory_mb.",
    )
    parser.add_argument("--alfa_mix_memory_mb", type=int, default=128)
    parser.add_argument("--bilaf_core_ratio", type=float, default=0.25)
    parser.add_argument("--bilaf_density_neighbors", type=int, default=10)
    parser.add_argument("--bilaf_remove_percentage", type=float, default=0.1)
    parser.add_argument("--bilaf_cycle_percentage", type=float, default=0.1)
    parser.add_argument("--bilaf_opponent_penalty", type=float, default=1.1)
    parser.add_argument("--bilaf_distance_chunk_size", type=int, default=1024)
    parser.add_argument("--bilaf_activeft_temperature", type=float, default=0.04)
    parser.add_argument("--bilaf_activeft_init", choices=["random", "fps"], default="random")
    parser.add_argument("--bilaf_activeft_optimizer", choices=["sgd", "adam"], default="sgd")
    parser.add_argument("--bilaf_activeft_lr", type=float, default=0.01)
    parser.add_argument("--bilaf_activeft_iterations", type=int, default=30)
    parser.add_argument("--bilaf_activeft_loss_sample_size", type=int, default=2048)
    parser.add_argument("--bilaf_activeft_loss_batch_size", type=int, default=1024)
    parser.add_argument("--bilaf_activeft_centroid_batch_size", type=int, default=256)
    parser.add_argument("--bilaf_activeft_feature_batch_size", type=int, default=1024)
    parser.add_argument("--bilaf_activeft_selection_topk", type=int, default=8)
    parser.add_argument("--bilaf_activeft_threshold", type=float, default=1e-4)
    parser.add_argument("--bilaf_activeft_early_stop_patience", type=int, default=5)
    return parser
