"""Read prepared MATLAB arrays without exposing target training labels."""

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import DataLoader, TensorDataset


def _samples(path, arrays, key):
    values = arrays[key]
    if values.ndim != 2 or values.shape[1] != 1024 or values.shape[0] == 0:
        raise ValueError(f"{path}: {key} must have shape (N, 1024) with N > 0")
    if np.iscomplexobj(values):
        raise ValueError(f"{path}: {key} must contain real values")
    samples = torch.from_numpy(values).float().reshape(-1, 1, 32, 32)
    if not torch.isfinite(samples).all():
        raise ValueError(f"{path}: {key} contains non-finite samples")
    return samples


def _labeled_split(path, arrays, key):
    samples = _samples(path, arrays, key)
    label_key = f"label_{key}"
    labels = arrays[label_key].reshape(-1)
    if (len(labels) != len(samples) or np.iscomplexobj(labels)
            or not np.isin(labels, np.arange(5)).all()):
        raise ValueError(f"{path}: {label_key} must contain one integer label in 0..4 per sample")
    return TensorDataset(samples, torch.from_numpy(labels).long())


def _read_arrays(path, names):
    arrays = loadmat(path, variable_names=names)
    missing = set(names) - arrays.keys()
    if missing:
        raise ValueError(f"{path}: missing MATLAB fields: {', '.join(sorted(missing))}")
    return arrays


def make_loaders(source_path, target_path, batch_size):
    """Create source-train, unlabeled target-train, and labeled target-test loaders."""
    source = _read_arrays(source_path, ("train", "label_train"))
    target = _read_arrays(target_path, ("train", "test", "label_test"))
    source_train = _labeled_split(source_path, source, "train")
    target_train = TensorDataset(_samples(target_path, target, "train"))
    target_test = _labeled_split(target_path, target, "test")
    if min(len(source_train), len(target_train)) < batch_size:
        raise ValueError("Each training split must contain at least one full batch")
    return (
        DataLoader(source_train, batch_size=batch_size, shuffle=True, drop_last=True),
        DataLoader(target_train, batch_size=batch_size, shuffle=True, drop_last=True),
        DataLoader(target_test, batch_size=batch_size, shuffle=False, drop_last=False),
    )
