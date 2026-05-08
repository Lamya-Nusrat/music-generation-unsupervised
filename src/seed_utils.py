import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    # Set random seeds for reproducible Python, NumPy, and PyTorch behavior.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Set CUDA seeds when a GPU is available.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Keep benchmark mode enabled for faster training on fixed input sizes.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True