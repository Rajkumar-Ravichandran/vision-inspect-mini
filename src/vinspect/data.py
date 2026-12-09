"""Synthetic 64x64 defect patches (numpy only)."""

from __future__ import annotations

import numpy as np


def _validate_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")


def _disk_mask(h: int, w: int, cx: int, cy: int, radius: int) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2


def make_image(defect: bool, seed: int) -> np.ndarray:
    _validate_seed(seed)
    rng = np.random.default_rng(seed)
    img = np.full((64, 64), 0.75, dtype=np.float32)
    img += rng.normal(0, 0.02, img.shape)
    if defect:
        mask = _disk_mask(64, 64, 32, 32, 8)
        img[mask] = 0.35 + rng.normal(0, 0.03, size=int(mask.sum()))
    return np.clip(img, 0, 1)


def build_dataset(n_per_class: int = 120, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(n_per_class, bool) or not isinstance(n_per_class, int) or n_per_class <= 0:
        raise ValueError("n_per_class must be a positive integer")
    _validate_seed(seed)
    rng = np.random.default_rng(seed)
    x_list: list[np.ndarray] = []
    y_list: list[int] = []
    for label, defect in [(0, False), (1, True)]:
        for _ in range(n_per_class):
            s = int(rng.integers(0, 1_000_000))
            x_list.append(make_image(defect, s))
            y_list.append(label)
    return np.stack(x_list), np.array(y_list)
