"""Train HOG + linear SVM."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from vinspect.data import build_dataset

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"


def _hog_features(images: np.ndarray) -> np.ndarray:
    feats = [
        hog(im, orientations=8, pixels_per_cell=(8, 8), cells_per_block=(2, 2), channel_axis=None)
        for im in images
    ]
    return np.asarray(feats)


def train_and_save(seed: int = 0) -> dict:
    x, y = build_dataset(150, seed=seed)
    x_h = _hog_features(x)
    x_tr, x_te, y_tr, y_te = train_test_split(x_h, y, test_size=0.2, random_state=seed, stratify=y)
    pipe = Pipeline(
        [("scale", StandardScaler()), ("clf", LinearSVC(max_iter=5000, random_state=seed))]
    )
    pipe.fit(x_tr, y_tr)
    acc = float(pipe.score(x_te, y_te))
    ART.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, ART / "model.joblib")
    meta = {"val_accuracy": acc, "hog_orientations": 8}
    (ART / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
