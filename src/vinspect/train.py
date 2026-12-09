"""Train HOG + linear SVM."""

from __future__ import annotations

import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from skimage.feature import hog
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from vinspect.data import build_dataset

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
N_PER_CLASS = 150
VALIDATION_SIZE = 0.2


def _hog_features(images: np.ndarray) -> np.ndarray:
    feats = [
        hog(im, orientations=8, pixels_per_cell=(8, 8), cells_per_block=(2, 2), channel_axis=None)
        for im in images
    ]
    return np.asarray(feats)


def train_and_save(seed: int = 0) -> dict:
    x, y = build_dataset(N_PER_CLASS, seed=seed)
    x_h = _hog_features(x)
    x_tr, x_te, y_tr, y_te = train_test_split(
        x_h, y, test_size=VALIDATION_SIZE, random_state=seed, stratify=y
    )
    pipe = Pipeline(
        [("scale", StandardScaler()), ("clf", LinearSVC(max_iter=5000, random_state=seed))]
    )
    pipe.fit(x_tr, y_tr)
    predictions = pipe.predict(x_te)
    acc = float(pipe.score(x_te, y_te))
    confusion = confusion_matrix(y_te, predictions, labels=[0, 1])
    ART.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, ART / "model.joblib")
    meta = {
        "model": "LinearSVC",
        "feature_extractor": "HOG",
        "hog_orientations": 8,
        "seed": seed,
        "n_per_class": N_PER_CLASS,
        "split": {
            "validation_size": VALIDATION_SIZE,
            "stratified": True,
            "random_state": seed,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "scikit_image": version("scikit-image"),
            "scikit_learn": version("scikit-learn"),
        },
        "train_samples": len(y_tr),
        "validation_samples": len(y_te),
        "val_accuracy": acc,
        "val_balanced_accuracy": float(balanced_accuracy_score(y_te, predictions)),
        "val_precision": float(precision_score(y_te, predictions, zero_division=0)),
        "val_recall": float(recall_score(y_te, predictions, zero_division=0)),
        "val_f1": float(f1_score(y_te, predictions, zero_division=0)),
        "val_confusion_matrix": confusion.tolist(),
    }
    (ART / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
