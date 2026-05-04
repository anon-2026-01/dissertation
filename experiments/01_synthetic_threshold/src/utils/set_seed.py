"""
experiments/01_synthetic_threshold/src/utils/set_seed.py

Sets Python, NumPy, and PyTorch seeds for reproducible runs.

"""

import random
import numpy as np
import torch

def custom_set_seed(seed= 1098534):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
