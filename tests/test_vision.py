import joblib
import numpy as np
from skimage.io import imsave

from vinspect.cli import predict_image
from vinspect.data import build_dataset, make_image
from vinspect.train import ART, train_and_save


def test_val_accuracy_above_bar() -> None:
    meta = train_and_save(seed=0)
    assert meta["val_accuracy"] >= 0.85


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


def test_dataset_builder_rejects_invalid_class_counts() -> None:
    import pytest

    for n_per_class in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="n_per_class must be a positive integer"):
            build_dataset(n_per_class=n_per_class)
