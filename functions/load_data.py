import os
from pathlib import Path
import glob
import numpy as np
from typing import Tuple, List
import pandas as pd

def _fault_from_name(p: Path) -> int:
    # d07_te.dat -> 7
    t = p.stem                      # "d07_te"
    t = t.split("_")[0]             # "d07"
    return int(t[1:])               # 7

def _load_dat(p: Path) -> np.ndarray:
    df = pd.read_csv(p, sep=r"\s+", header=None).dropna(axis=1, how="all")
    if df.shape[1] > df.shape[0]:   # transponiert
        df = df.T
    if df.shape[1] < 52:
        raise ValueError(f"{p} hat nur {df.shape[1]} Spalten (<52).")
    return df.iloc[:, :52].to_numpy(np.float32)   # [T, 52]

def _build_sequences(x: np.ndarray, y: int, L: int) -> Tuple[np.ndarray, np.ndarray]:
    T, d = x.shape
    idx = np.arange(L, T + 1)
    X = np.stack([x[i - L:i] for i in idx])       # [N, L, d]
    Y = np.full(len(idx), y, dtype=np.int64)      # [N]
    return X, Y

def load_dir(directory: Path, pattern: str, L: int) -> Tuple[np.ndarray, np.ndarray]:
    files = sorted(directory.glob(pattern))
    if not files:
        raise RuntimeError(f"Keine Dateien in {directory} mit Pattern {pattern}")
    xs, ys = [], []
    for f in files:
        arr = _load_dat(f)
        X, Y = _build_sequences(arr, _fault_from_name(f), L)
        xs.append(X); ys.append(Y)
    return np.concatenate(xs, 0), np.concatenate(ys, 0)