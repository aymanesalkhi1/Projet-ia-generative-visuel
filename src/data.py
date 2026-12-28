from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

from medmnist import PneumoniaMNIST


CLASS_NAMES = {0: "normal", 1: "pneumonie"}


class NumpyImageDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray):
        images = images.astype(np.float32)
        if images.max() > 1.0:
            images = images / 255.0
        if images.ndim == 3:
            images = images[:, None, :, :]
        self.images = torch.from_numpy(images)
        self.labels = torch.from_numpy(labels.astype(np.int64).reshape(-1))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.images[idx], self.labels[idx]


def download_splits(size: int = 64, root: str | Path | None = None) -> dict:
    kwargs = {"download": True, "size": size}
    if root is not None:
        kwargs["root"] = str(root)
    splits = {}
    for split in ("train", "val", "test"):
        ds = PneumoniaMNIST(split=split, **kwargs)
        images = np.asarray(ds.imgs)
        labels = np.asarray(ds.labels).reshape(-1)
        splits[split] = (images, labels)
    return splits


def class_counts(labels: np.ndarray) -> dict:
    labels = np.asarray(labels).reshape(-1)
    return {int(k): int((labels == k).sum()) for k in np.unique(labels)}


def make_loader(images, labels, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = NumpyImageDataset(images, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def tensors_from_split(images, labels) -> tuple[torch.Tensor, torch.Tensor]:
    ds = NumpyImageDataset(images, labels)
    return ds.images, ds.labels


def concat_synthetic(real_images, real_labels, synth_images, synth_labels):
    real_x, real_y = tensors_from_split(real_images, real_labels)
    synth_x = torch.as_tensor(synth_images, dtype=torch.float32)
    if synth_x.ndim == 3:
        synth_x = synth_x[:, None]
    synth_y = torch.as_tensor(synth_labels, dtype=torch.int64).reshape(-1)
    images = torch.cat([real_x, synth_x], dim=0)
    labels = torch.cat([real_y, synth_y], dim=0)
    return TensorDataset(images, labels)


def loader_from_dataset(dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)
