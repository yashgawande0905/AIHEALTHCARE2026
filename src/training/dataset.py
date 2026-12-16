"""Volume dataset reading preprocessed images listed in a manifest (one row per scan).

Required manifest columns: scan_id, participant_id, cohort, label (CN/MCI/AD), image_path.
Intensity and augmentation follow the original repo (datasets/adni_3d.py): NaN -> 0, per-volume min-max,
Gaussian blur with sigma ~ U(0, sigma_max) (truncate 8) during training, random 96^3 crop for training,
centre crop for evaluation. Volumes are loaded lazily (one file per __getitem__).
"""
from __future__ import annotations

import nibabel as nib
import numpy as np
import pandas as pd
import scipy.ndimage
import torch
from torch.utils.data import Dataset

LABELS = {"CN": 0, "MCI": 1, "AD": 2}


def load_volume(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        img = np.load(path).astype(np.float32)
    else:
        img = np.asanyarray(nib.load(path).dataobj, dtype=np.float32).squeeze()
    img[~np.isfinite(img)] = 0.0
    return (img - img.min()) / (img.max() - img.min() + 1e-6)


def crop(img: np.ndarray, size: int, rng: np.random.Generator | None) -> np.ndarray:
    starts = []
    for dim in img.shape:
        if dim < size:
            raise ValueError(f"volume dimension {dim} smaller than crop {size}")
        starts.append(int(rng.integers(0, dim - size + 1)) if rng is not None else dim // 2 - size // 2)
    x, y, z = starts
    return img[x:x + size, y:y + size, z:z + size]


class VolumeDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, train: bool, crop_size: int = 96, sigma_max: float = 1.0,
                 truncate: float = 8.0, seed: int = 0, random_crop_eval: bool = False):
        self.m = manifest.reset_index(drop=True)
        self.train, self.crop, self.sigma_max, self.truncate = train, crop_size, sigma_max, truncate
        self.random_crop_eval = random_crop_eval
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.m)

    def __getitem__(self, i):
        r = self.m.iloc[i]
        rng = np.random.default_rng((self.seed, self.epoch, i))
        img = load_volume(r["image_path"])
        if self.train and self.sigma_max > 0:
            img = scipy.ndimage.gaussian_filter(img, rng.uniform(0.0, self.sigma_max), truncate=self.truncate)
        img = crop(img, self.crop, rng if (self.train or self.random_crop_eval) else None)
        return torch.from_numpy(np.ascontiguousarray(img)[None]), LABELS[r["label"]], i
