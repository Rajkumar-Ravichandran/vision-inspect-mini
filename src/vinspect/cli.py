"""CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from skimage.color import rgb2gray, rgba2rgb
from skimage.io import imread
from skimage.transform import resize
from skimage.util import img_as_float32

from vinspect.data import make_image
from vinspect.train import ART, _hog_features, train_and_save


def predict_defect(seed: int, model_path: Path | None = None) -> dict:
    mp = model_path or ART / "model.joblib"
    pipe = joblib.load(mp)
    img = make_image(True, seed)
    feat = _hog_features(img[None, ...])
    pred = int(pipe.predict(feat)[0])
    return {"seed": seed, "predicted_defect": bool(pred)}


def predict_image(image_path: Path, model_path: Path | None = None) -> dict:
    image = img_as_float32(imread(image_path))
    if image.ndim == 3:
        if image.shape[2] == 1:
            image = image[:, :, 0]
        elif image.shape[2] == 4:
            image = rgba2rgb(image)
        if image.ndim == 3 and image.shape[2] != 3:
            raise ValueError("image must be grayscale, RGB, or RGBA")
        if image.ndim == 3:
            image = rgb2gray(image)
    if image.ndim != 2 or not image.shape[0] or not image.shape[1]:
        raise ValueError("image must have non-empty height and width")
    if not np.isfinite(image).all():
        raise ValueError("image must contain only finite pixel values")
    image = np.clip(image, 0.0, 1.0)
    image = resize(image, (64, 64), anti_aliasing=True).astype(np.float32)

    mp = model_path or ART / "model.joblib"
    pipe = joblib.load(mp)
    pred = int(pipe.predict(_hog_features(image[None, ...]))[0])
    return {"image": str(image_path), "predicted_defect": bool(pred)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    train_parser = sub.add_parser("train")
    train_parser.add_argument(
        "--seed", type=int, default=0, help="random seed for dataset generation and model training"
    )
    p = sub.add_parser("image")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("path", nargs="?", type=Path, help="optional grayscale, RGB, or RGBA image")
    args = parser.parse_args(argv)
    if args.cmd == "train":
        print(json.dumps(train_and_save(seed=args.seed), indent=2))
        return
    result = predict_image(args.path) if args.path else predict_defect(args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
