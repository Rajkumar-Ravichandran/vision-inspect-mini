import json

import joblib
import numpy as np
import pytest
from skimage.io import imsave

from vinspect.cli import main, predict_image
from vinspect.data import build_dataset, make_image
from vinspect.train import ART, train_and_save, wilson_interval


@pytest.mark.parametrize("successes", [0, 5, 10])
def test_wilson_interval_bounds_accuracy(successes: int) -> None:
    lower, upper = wilson_interval(successes, 10)

    assert 0 <= lower <= successes / 10 <= upper <= 1


@pytest.mark.parametrize("successes,total", [(-1, 10), (11, 10), (0, 0), (True, 10)])
def test_wilson_interval_rejects_invalid_counts(successes, total) -> None:
    with pytest.raises(ValueError, match="0 <= successes <= total"):
        wilson_interval(successes, total)


def test_val_accuracy_above_bar() -> None:
    meta = train_and_save(seed=0)
    assert meta["val_accuracy"] >= 0.85
    lower, upper = meta["val_accuracy_ci95"]
    assert 0 <= lower <= meta["val_accuracy"] <= upper <= 1
    precision_interval = meta["val_precision_ci95"]
    assert precision_interval is not None
    assert precision_interval[0] <= meta["val_precision"] <= precision_interval[1]
    recall_lower, recall_upper = meta["val_recall_ci95"]
    assert recall_lower <= meta["val_recall"] <= recall_upper


def test_training_is_reproducible_for_a_fixed_seed() -> None:
    first_meta = train_and_save(seed=23)
    first_coef = joblib.load(ART / "model.joblib").named_steps["clf"].coef_.copy()

    second_meta = train_and_save(seed=23)
    second_coef = joblib.load(ART / "model.joblib").named_steps["clf"].coef_

    assert first_meta == second_meta
    np.testing.assert_array_equal(first_coef, second_coef)


def test_predict_image_loads_grayscale_rgb_and_rgba_files(tmp_path) -> None:
    train_and_save(seed=0)
    image = make_image(True, seed=4)
    grayscale = np.round(image * 255).astype(np.uint8)
    rgb = np.repeat(grayscale[:, :, None], 3, axis=2)
    rgba = np.concatenate([rgb, np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8)], axis=2)

    for name, pixels in [("gray", grayscale), ("rgb", rgb), ("rgba", rgba)]:
        image_path = tmp_path / f"{name}.png"
        imsave(image_path, pixels, check_contrast=False)
        result = predict_image(image_path, ART / "model.joblib")

        assert result["image"] == str(image_path)
        assert result["predicted_defect"] is True


def test_predict_image_accepts_singleton_grayscale_channel(tmp_path, monkeypatch) -> None:
    train_and_save(seed=0)
    image_path = tmp_path / "singleton-channel.tif"
    pixels = make_image(True, seed=4)[:, :, None]
    monkeypatch.setattr("vinspect.cli.imread", lambda _path: pixels)

    result = predict_image(image_path, ART / "model.joblib")

    assert result["image"] == str(image_path)
    assert result["predicted_defect"] is True


def test_dataset_builder_rejects_invalid_class_counts() -> None:
    import pytest

    for n_per_class in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="n_per_class must be a positive integer"):
            build_dataset(n_per_class=n_per_class)


def test_training_metadata_records_seed_split_and_model(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("vinspect.train.ART", tmp_path)

    meta = train_and_save(seed=17)
    stored = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))

    assert stored == meta
    assert meta["seed"] == 17
    assert meta["train_samples"] + meta["validation_samples"] == 300
    assert meta["model"] == "LinearSVC"
    assert meta["feature_extractor"] == "HOG"
    assert meta["split"] == {
        "validation_size": 0.2,
        "stratified": True,
        "random_state": 17,
    }
    assert set(meta["environment"]) == {"python", "numpy", "scikit_image", "scikit_learn"}
    assert all(meta["environment"].values())
    assert meta["val_accuracy"] >= 0.85
    assert 0 <= meta["val_balanced_accuracy"] <= 1
    assert 0 <= meta["val_precision"] <= 1
    assert 0 <= meta["val_recall"] <= 1
    assert meta["val_precision_ci95"] is not None
    assert meta["val_recall_ci95"][0] <= meta["val_recall"] <= meta["val_recall_ci95"][1]
    assert 0 <= meta["val_f1"] <= 1
    confusion = np.asarray(meta["val_confusion_matrix"])
    assert confusion.shape == (2, 2)
    assert confusion.sum() == meta["validation_samples"]


@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_data_generation_rejects_invalid_seeds(seed) -> None:
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        build_dataset(seed=seed)


def test_train_cli_passes_seed_to_training(monkeypatch, capsys) -> None:
    captured = {}

    def fake_train_and_save(seed):
        captured["seed"] = seed
        return {"seed": seed}

    monkeypatch.setattr("vinspect.cli.train_and_save", fake_train_and_save)
    main(["train", "--seed", "17"])

    assert captured["seed"] == 17
    assert json.loads(capsys.readouterr().out) == {"seed": 17}
