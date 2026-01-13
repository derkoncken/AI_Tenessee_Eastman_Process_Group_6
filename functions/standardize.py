import numpy as np
from typing import Optional

class Standardizer:
    def __init__(self):
        self.mean = None
        self.std  = None
    def fit(self, X: np.ndarray):
        flat = X.reshape(-1, X.shape[-1])
        self.mean = flat.mean(0, keepdims=True).astype(np.float32)
        self.std  = (flat.std(0, keepdims=True) + 1e-8).astype(np.float32)
        return self
    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std