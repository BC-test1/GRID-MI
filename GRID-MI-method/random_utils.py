"""Random-state helpers preserving the selection and MIRepNet seed conventions."""
import random
import numpy as np
import torch


def set_seed(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available() and device is not None:
        torch.cuda.set_device(device)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def set_mirepnet_seed(seed, device):
    """Preserve MIRepNet's CPU-generator seeding and optional GPU-ID list handling.

    Keep this separate from selector seeding: torch.manual_seed also seeds CUDA
    generators, while this original path uses torch.default_generator directly.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.default_generator.manual_seed(seed)
    if torch.cuda.is_available() and device is not None:
        did = device[0] if isinstance(device, list) else device
        torch.cuda.set_device(did)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
