import random
import numpy as np
import torch


def setup_seed(seed: int, gpu: int = 0) -> torch.device:
    """Set all random seeds for reproducibility and return the active device."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark     = False
    torch.backends.cudnn.deterministic = True
    return torch.device(f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu')
