"""CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from vinspect.data import make_image
from vinspect.train import ART, _hog_features, train_and_save


def predict_defect(seed: int, model_path: Path | None = None) -> dict:
    mp = model_path or ART / "model.joblib"
    pipe = joblib.load(mp)
    img = make_image(True, seed)
    feat = _hog_features(img[None, ...])
    pred = int(pipe.predict(feat)[0])
    return {"seed": seed, "predicted_defect": bool(pred)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    p = sub.add_parser("image")
    p.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.cmd == "train":
        print(json.dumps(train_and_save(), indent=2))
        return
    print(json.dumps(predict_defect(args.seed), indent=2))


if __name__ == "__main__":
    main()
