"""ActiveFT distribution matching in the normalized frozen-feature space.

Learn continuous centroids and map them to distinct candidate-pool samples.
The optimizer is also reused for BiLAF's global core-set stage. Hyperparameters
and objective are retained from the working project. No test labels are used.
"""
# Third-party source and license: see THIRD_PARTY_NOTICES.txt.
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import paths as _paths
from feature_io import load_candidate_features
import gc
import json
import os

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import random
import argparse
import functools

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from baselines.distance_utils import get_distance, farthest_distance_sample


_FEATURE_CACHE = {}

# Model-specific feature and index roots for the shared MI evaluation protocol.
DEFAULT_MODEL_NAME = 'cbramod'
MODEL_CONFIGS = {
    'cbramod': {
        'feature_path': _paths.RUNTIME_ROOT + '/features/cbramod',
        'output_dir': _paths.RUNTIME_ROOT + '/indices/cbramod/activeft',
    },
    'mirepnet': {
        'feature_path': _paths.RUNTIME_ROOT + '/features/mirepnet',
        'output_dir': _paths.RUNTIME_ROOT + '/indices/mirepnet/activeft',
    },
}
WITHIN_TRAIN_SIZES = {
    'BNCI2014_001': 115,
    'BNCI2014_001-4': 230,
    'BNCI2015_001': 160,
    'BNCI2014_004': 96,
}


def load_normalized_features(feature_path):
    """Load features once per subject and reuse them across seeds/percents."""
    cached = _FEATURE_CACHE.get(feature_path)
    if cached is not None:
        return cached
    features, _ = load_candidate_features(feature_path)
    features = torch.from_numpy(features)
    features = F.normalize(features, dim=1)
    _FEATURE_CACHE.clear()
    _FEATURE_CACHE[feature_path] = features
    print(
        f"[ActiveFT][CACHE] loaded normalized features {tuple(features.shape)} from {feature_path}",
        flush=True,
    )
    return features


class ActiveFTCentroids(nn.Module):
    """Trainable centroids for ActiveFT distribution matching in frozen-feature space."""

    def __init__(self, features, sample_num, temperature, init, distance, device, balance=1.0):
        super(ActiveFTCentroids, self).__init__()
        self.total_num = features.shape[0]
        self.temperature = temperature
        self.sample_num = sample_num
        self.balance = balance
        self.device = device

        self.init = init
        self.distance = distance

        centroids = self.init_centroids(features)
        self.centroids = nn.Parameter(centroids.to(device))
        print(
            f"centroids shape: {self.centroids.shape}, device={self.centroids.device}", flush=True
        )

    def init_centroids(self, features):
        if self.init == "random":
            sample_ids = list(range(self.total_num))
            sample_ids = random.sample(sample_ids, self.sample_num)
        elif self.init == "fps":
            dist_func = functools.partial(get_distance, type=self.distance)
            sample_ids = farthest_distance_sample(features, self.sample_num, dist_func)

        centroids = features[sample_ids].clone()
        return centroids

    def get_cent_prob_exp_sum(self, chunk_size=256):
        centroids = F.normalize(self.centroids, dim=1)
        centroids_detached = centroids.detach()
        cent_prob_exp_sum = []
        for start in range(0, centroids.shape[0], chunk_size):
            end = min(start + chunk_size, centroids.shape[0])
            cent_prod = torch.matmul(centroids_detached, centroids[start:end].transpose(1, 0))
            cent_prod = cent_prod / self.temperature
            cent_prob_exp_sum.append(torch.sum(torch.exp(cent_prod), dim=0))
            del cent_prod
        return torch.cat(cent_prob_exp_sum, dim=0), centroids

    def get_loss(self, sampled_features, feature_chunk_size, centroid_chunk_size):
        """Evaluate distribution matching in chunks to limit pairwise tensor memory."""
        cent_prob_exp_sum, centroids = self.get_cent_prob_exp_sum(centroid_chunk_size)
        prod_exp_pos = []
        pos_k = []
        for start in range(0, sampled_features.shape[0], feature_chunk_size):
            end = min(start + feature_chunk_size, sampled_features.shape[0])
            batch_features = sampled_features[start:end].to(self.device, non_blocking=True)
            # Features are normalized once when loaded, so normalizing every
            # loss chunk only repeats the same expensive operation.
            prod = torch.matmul(batch_features, centroids.transpose(1, 0))
            prod = prod / self.temperature
            # exp is strictly monotonic, so max(exp(x)) == exp(max(x)) and the
            # argmax is unchanged; this avoids an exp over the whole (chunk, K) map.
            max_prod, pos_k_cur = torch.max(prod, dim=1)
            prod_exp_pos_cur = torch.exp(max_prod)
            prod_exp_pos.append(prod_exp_pos_cur)
            pos_k.append(pos_k_cur)
            del batch_features, prod
        prod_exp_pos = torch.cat(prod_exp_pos, dim=0)
        pos_k = torch.cat(pos_k, dim=0)
        loss = torch.log(prod_exp_pos) - torch.log(
            prod_exp_pos + cent_prob_exp_sum[pos_k] * self.balance
        )
        return -torch.mean(loss)


def select_activeft(features, sample_num, args):
    """Optimize continuous centroids and map them to distinct candidate samples.
    
    features is an (N, d) tensor with L2-normalized rows. Return zero-based
    candidate-row indices. This is also BiLAF's global core-set stage.
    """
    device = torch.device(
        args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu"
    )
    sample_model = ActiveFTCentroids(
        features, sample_num, args.temperature, args.init, args.distance, device, args.balance
    )
    sample_model = sample_model.to(device)

    if args.optimizer == "sgd":
        optimizer = optim.SGD(sample_model.parameters(), lr=args.lr)
    elif args.optimizer == "adam":
        optimizer = optim.Adam(sample_model.parameters(), lr=args.lr)
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")
    if args.scheduler != "none":
        if args.scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, args.max_iter, eta_min=1e-6
            )
        else:
            raise NotImplementedError

    if args.cache_features_gpu and device.type == "cuda":
        need_bytes = features.numel() * features.element_size()
        free_bytes, _ = torch.cuda.mem_get_info()
        if need_bytes * 2 > free_bytes:
            print(
                f"[ActiveFT][WARN] skip GPU feature cache: need ~{need_bytes / 2**30:.2f}GiB, "
                f"free {free_bytes / 2**30:.2f}GiB",
                flush=True,
            )
            features_for_loss = features
        else:
            features_for_loss = features.to(device)
            print(f"[ActiveFT][INFO] cached normalized features on {device}", flush=True)
    else:
        features_for_loss = features
    loss_sample_size = int(args.loss_sample_size)
    if loss_sample_size <= 0 or loss_sample_size >= features.shape[0]:
        loss_sample_size = features.shape[0]

    best_loss = None
    stale_iters = 0
    for i in range(args.max_iter):
        optimizer.zero_grad()
        if loss_sample_size < features.shape[0]:
            sample_ids = torch.randperm(features.shape[0])[:loss_sample_size]
            sampled_features = features_for_loss.index_select(
                0, sample_ids.to(features_for_loss.device)
            )
            del sample_ids
        else:
            sampled_features = features_for_loss
        loss = sample_model.get_loss(
            sampled_features, args.loss_batch_size, args.centroid_batch_size
        )
        loss.backward()
        optimizer.step()
        if args.scheduler != "none":
            scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        current_loss = loss.item()
        print(
            "Iter: %d, lr: %.6f, loss: %f, loss_samples: %d/%d"
            % (i, lr, current_loss, loss_sample_size, features.shape[0]),
            flush=True,
        )
        if best_loss is not None and abs(best_loss - current_loss) <= args.threshold:
            stale_iters += 1
        else:
            stale_iters = 0
        best_loss = current_loss
        if sampled_features is not features_for_loss:
            del sampled_features
        del loss
        if args.early_stop_patience > 0 and stale_iters >= args.early_stop_patience:
            print(f"[ActiveFT][EARLY STOP] iter={i}, stale_iters={stale_iters}", flush=True)
            break

    centroids = F.normalize(sample_model.centroids.detach(), dim=1)
    sample_ids = set()
    topk = min(args.selection_topk, features.shape[0])
    for start in range(0, centroids.shape[0], args.centroid_batch_size):
        end = min(start + args.centroid_batch_size, centroids.shape[0])
        centroid_chunk = centroids[start:end]
        best_scores = None
        best_ids = None
        for feature_start in range(0, features.shape[0], args.feature_batch_size):
            feature_end = min(feature_start + args.feature_batch_size, features.shape[0])
            feature_chunk = features[feature_start:feature_end].to(device)
            dist = torch.matmul(centroid_chunk, feature_chunk.transpose(1, 0))
            local_topk = min(topk, dist.shape[1])
            scores, ids = torch.topk(dist, k=local_topk, dim=1)
            ids = ids + feature_start
            if best_scores is None:
                best_scores = scores
                best_ids = ids
            else:
                merged_scores = torch.cat([best_scores, scores], dim=1)
                merged_ids = torch.cat([best_ids, ids], dim=1)
                best_scores, merge_idx = torch.topk(merged_scores, k=topk, dim=1)
                best_ids = torch.gather(merged_ids, 1, merge_idx)
                del merged_scores, merged_ids, merge_idx
            del feature_chunk, dist, scores, ids
        top_ids = best_ids.cpu().numpy()
        for row in top_ids:
            for idx in row:
                idx = int(idx)
                if idx not in sample_ids:
                    sample_ids.add(idx)
                    break
        del centroid_chunk, best_scores, best_ids, top_ids
    if len(sample_ids) < sample_num:
        remaining = [idx for idx in range(features.shape[0]) if idx not in sample_ids]
        sample_ids.update(remaining[: sample_num - len(sample_ids)])
    print(f"selected unique ids: {len(sample_ids)}/{sample_num}", flush=True)
    sample_ids = list(sample_ids)[:sample_num]

    # Release temporary GPU objects created in this function.
    del sample_model, optimizer, centroids, features_for_loss
    torch.cuda.empty_cache()
    gc.collect()

    return sample_ids


def main(args, subject, seed):
    print(
        f"[ActiveFT][LOAD] dataset={args.dataset_name}, percent={args.percent}, "
        f"seed={seed}, subject={subject}, feature={args.train_feature_path}",
        flush=True,
    )
    device = torch.device(
        args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu"
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    train_features = load_normalized_features(args.train_feature_path)

    if args.dataset_name == "BNCI2014_001":
        args.num_classes = 2
    elif args.dataset_name == "BNCI2014_001-4":
        args.num_classes = 4
    elif args.dataset_name == "BNCI2014_004":
        args.num_classes = 2
    elif args.dataset_name == "BNCI2015_001":
        args.num_classes = 2
    else:
        raise NotImplementedError

    total_num = train_features.shape[0]
    if args.subject_mode == 'within':
        expected_size = WITHIN_TRAIN_SIZES.get(args.dataset_name)
        if expected_size is not None and total_num != expected_size:
            raise ValueError(
                f"Within feature has {total_num} rows, expected {expected_size} "
                "from the circular 80/20 protocol. Re-run feature extraction: "
                f"{args.train_feature_path}"
            )
    if not 0 < args.percent <= 100:
        raise ValueError("Selection percentage must be in (0, 100]")
    sample_num = max(args.num_classes, int(total_num * args.percent * 0.01))
    sample_num = min(sample_num, total_num)
    print(
        f"[ActiveFT][INFO] dataset={args.dataset_name}, subject={subject}, "
        f"total={total_num}, classes={args.num_classes}, select={sample_num}, device={device}",
        flush=True,
    )

    output_path = resolve_output_path(args, subject, seed)
    print(f"[ActiveFT][SELECT] output={output_path}", flush=True)
    sample_ids = select_activeft(train_features, sample_num, args)
    sample_ids.sort()
    selected_count = len(sample_ids)
    with open(output_path, "w") as file:
        json.dump(sample_ids, file)

    del train_features, sample_ids
    release_memory()
    print(f"[ActiveFT][DONE] saved {selected_count} ids -> {output_path}", flush=True)


def release_memory():
    """Release Python objects and unused CUDA allocator memory."""
    # Collect Python objects before releasing unused CUDA memory.
    gc.collect()
    # Release unused PyTorch CUDA cache blocks.
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_max_memory_allocated()
        torch.cuda.reset_max_memory_cached()


def resolve_output_path(args, subject, seed):
    filename = (
        f"activeft_{args.dataset_name}_{subject}_idx_percent_"
        f"{format(float(args.percent), 'g')}_temperature{args.temperature}_seed{seed}.json"
    )
    output_dir = os.path.join(args.output_dir, args.subject_mode, args.dataset_name)
    os.makedirs(output_dir, exist_ok=True)
    return os.path.join(output_dir, filename)


def build_arg_parser():
    parser = argparse.ArgumentParser('ActiveFT selection configuration')
    parser.add_argument('--model', choices=sorted(MODEL_CONFIGS), default=DEFAULT_MODEL_NAME)
    parser.add_argument('--train_feature_path', default=None, type=str)
    parser.add_argument('--output_dir', default=None, type=str, help='dir to save selected indices')
    parser.add_argument(
        '--temperature', default=0.04, type=float, help='Softmax temperature (default: 0.04)'
    )
    parser.add_argument('--threshold', default=0.0001, type=float, help='convergence threshold')
    parser.add_argument('--max_iter', default=30, type=int, help='max iterations')
    parser.add_argument(
        '--early_stop_patience',
        default=5,
        type=int,
        help='Stop if loss changes less than threshold for this many iterations. Use 0 to disable.',
    )
    parser.add_argument(
        '--loss_sample_size',
        default=2048,
        type=int,
        help='Random features used per ActiveFT iteration. Use 0 for all features.',
    )
    parser.add_argument(
        '--loss_batch_size', default=1024, type=int, help='Feature chunk size for ActiveFT loss'
    )
    parser.add_argument(
        '--centroid_batch_size',
        default=256,
        type=int,
        help='Centroid chunk size for ActiveFT similarity',
    )
    parser.add_argument(
        '--feature_batch_size',
        default=1024,
        type=int,
        help='Feature chunk size for final ActiveFT selection',
    )
    parser.add_argument(
        '--selection_topk',
        default=8,
        type=int,
        help='Top-k candidates per centroid during final selection',
    )
    parser.add_argument(
        '--optimizer',
        default='sgd',
        choices=['sgd', 'adam'],
        help='Optimizer for ActiveFT centroids',
    )
    parser.add_argument(
        '--cache_features_gpu',
        action='store_true',
        default=False,
        help='Cache normalized features on GPU for faster loss computation (default: off)',
    )
    parser.add_argument(
        '--no_cache_features_gpu',
        action='store_false',
        dest='cache_features_gpu',
        help='Disable caching normalized features on GPU',
    )
    parser.add_argument('--lr', default=0.01, type=float, help='learning rate')
    parser.add_argument('--percent', default=30, type=float, help='sample percent')
    parser.add_argument('--init', default='random', type=str, choices=['random', 'fps'])
    parser.add_argument('--distance', default='euclidean', type=str, help='euclidean or cosine')
    parser.add_argument('--scheduler', default='none', type=str, help='scheduler')
    parser.add_argument('--balance', default=1.0, type=float, help='balance ratio')
    parser.add_argument(
        '--dataset_name', default='BNCI2014_001', type=str, help='Dataset to select samples from'
    )
    parser.add_argument('--device', default='cuda:0', help='Selection device, e.g. cpu or cuda:0')
    parser.add_argument('--subject_mode', type=str, default='cross', choices=['within', 'cross'])
    return parser
