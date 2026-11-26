"""Distance and farthest-point initialization helpers for ActiveFT.

Distance calculations and optional farthest-point initialization use the
feature tensor's device. Both CPU and CUDA tensors are supported.
"""
# Third-party source and license: see THIRD_PARTY_NOTICES.txt.
import torch
import random
import math
import torch.nn.functional as F


def get_distance(p1, p2, type, slice=1000, temperature=None):
    eps = 1e-10
    if type == "dot_exp":
        assert temperature is not None
        dist = get_distance(p1, p2, "cosine", slice)
        dot = (1 - dist) / temperature
        return torch.exp(-dot)
    if len(p1.shape) > 1:
        if len(p2.shape) == 1:
            # p1 (n, dim)
            # p2 (dim)
            p2 = p2.unsqueeze(0)  # (1, dim)
            if type == "cosine":
                p1 = F.normalize(p1, p=2, dim=1)
                p2 = F.normalize(p2, p=2, dim=1)
                dist = []
                iter = math.ceil(1.0 * p1.shape[0] / slice)
                for i in range(iter):
                    dist_ = 1 - torch.sum(p1[slice * i : slice * (i + 1)] * p2, dim=1)  # (slice, )
                    dist.append(dist_)
                dist = torch.cat(dist, dim=0)
            elif type == "euclidean":
                dist = []
                iter = math.ceil(1.0 * p1.shape[0] / slice)
                for i in range(iter):
                    dist_ = torch.norm(
                        p1[slice * i : slice * (i + 1)] - p2, p=2, dim=1
                    )  # (slice, )
                    dist.append(dist_)
                dist = torch.cat(dist, dim=0)
            elif type == "product":
                dist = []
                iter = math.ceil(1.0 * p1.shape[0] / slice)
                for i in range(iter):
                    dist_ = torch.sum(p1[slice * i : slice * (i + 1)] * p2, dim=1)  # (slice, )
                    dist.append(dist_)
                dist = torch.cat(dist, dim=0)
            else:
                assert type == "KLDiv"
                dist = []
                iter = math.ceil(1.0 * p1.shape[0] / slice)
                for i in range(iter):
                    p1_ = p1[slice * i : slice * (i + 1)]
                    dist1 = p1_ * torch.log(p1_ / (p2 + eps) + eps)  # (slice, dim)
                    dist2 = p2 * torch.log(p2 / (p1_ + eps) + eps)  # (slice, dim)
                    dist_ = dist1 + dist2
                    dist_ = torch.sum(dist_, dim=1)
                    dist.append(dist_)
                dist = torch.cat(dist, dim=0)  # (n, dim)

        else:
            # p1 (n, dim)
            # p2 (m, dim)
            if type == "cosine":
                p1 = p1.unsqueeze(1)  # (n, 1, dim)
                p2 = p2.unsqueeze(0)  # (1, m, dim)
                p2 = F.normalize(p2, p=2, dim=2)
                dist = []
                iter = math.ceil(1.0 * p1.shape[0] / slice)
                for i in range(iter):
                    p1[slice * i : slice * (i + 1)] = F.normalize(
                        p1[slice * i : slice * (i + 1)], p=2, dim=2
                    )
                    dist_ = 1 - torch.sum(p1[slice * i : slice * (i + 1)] * p2, dim=2)  # (slice, m)
                    dist.append(dist_)
                dist = torch.cat(dist, dim=0)

            elif type == "euclidean":
                p1 = p1.unsqueeze(1)  # (n, 1, dim)
                p2 = p2.unsqueeze(0)  # (1, m, dim)
                dist = []
                iter = math.ceil(1.0 * p1.shape[0] / slice)
                for i in range(iter):
                    dist_ = torch.norm(
                        p1[slice * i : slice * (i + 1)] - p2, p=2, dim=2
                    )  # (slice, m)
                    dist.append(dist_)
                dist = torch.cat(dist, dim=0)

            elif type == "product":
                p1 = p1.unsqueeze(1)  # (n, 1, dim)
                p2 = p2.unsqueeze(0)  # (1, m, dim)
                dist = []
                iter = math.ceil(1.0 * p1.shape[0] / slice)
                for i in range(iter):
                    print(i)
                    dist_ = torch.sum(p1[slice * i : slice * (i + 1)] * p2, dim=2)  # (slice, m)
                    dist.append(dist_)
                dist = torch.cat(dist, dim=0)

            else:
                assert type == "KLDiv"
                p1 = p1.unsqueeze(1)  # (n, 1, dim)
                p2 = p2.unsqueeze(0)  # (1, m, dim)
                dist = []
                iter = math.ceil(1.0 * p1.shape[0] / slice)
                for i in range(iter):
                    p1_ = p1[slice * i : slice * (i + 1)]
                    dist1 = p1_ * torch.log(p1_ / (p2 + eps) + eps)  # (slice, m, dim)
                    dist2 = p2 * torch.log(p2 / (p1_ + eps) + eps)  # (slice, m, dim)
                    dist_ = dist1 + dist2
                    dist_ = torch.sum(dist_, dim=2)
                    dist.append(dist_)
                dist = torch.cat(dist, dim=0)
    else:
        # p1 (dim, )
        # p2 (dim, )
        if type == "cosine":
            dist = 1 - torch.sum(p1 * p2)
        elif type == "euclidean":
            dist = torch.norm(p1 - p2, p=2)
        elif type == "product":
            dist = torch.sum(p1 * p2)
        else:
            assert type == "KLDiv"
            dist1 = p1 * torch.log(p1 / (p2 + eps) + eps)
            dist2 = p2 * torch.log(p2 / (p1 + eps) + eps)
            dist = dist1 + dist2
            dist = torch.sum(dist, dim=0)  # (n, )

    return dist


def update_distance(distances, all_features, cfeature, dist_func):
    new_dist = dist_func(all_features, cfeature)
    distances = torch.where(distances < new_dist, distances, new_dist)
    return distances


def farthest_distance_sample(all_features, sample_num, dist_func, init_ids=None):
    """Choose distinct farthest-point anchors without mutating the caller's IDs."""
    init_ids = list(init_ids) if init_ids is not None else []
    if len(init_ids) >= sample_num:
        return init_ids[:sample_num]

    if all_features.shape[0] <= sample_num:
        return list(range(all_features.shape[0]))

    total_num = all_features.shape[0]
    if len(init_ids) == 0:
        sample_ids = random.sample(range(total_num), 1)
    else:
        sample_ids = init_ids

    distances = torch.full((total_num,), 1e20, dtype=all_features.dtype, device=all_features.device)

    for init_id in sample_ids:
        distances = update_distance(distances, all_features, all_features[init_id], dist_func)
    distances[sample_ids] = -torch.inf

    while len(sample_ids) < sample_num:
        new_id = torch.max(distances, dim=0)[1]
        distances = update_distance(distances, all_features, all_features[new_id], dist_func)
        sample_ids.append(new_id.item())
        # Exclude existing anchors even when multiple features are identical.
        distances[new_id] = -torch.inf

    return sample_ids
