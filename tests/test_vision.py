import numpy as np
from skimage.io import imsave

from vinspect.cli import predict_image
from vinspect.data import make_image
from vinspect.train import ART, train_and_save


def test_val_accuracy_above_bar() -> None:
    meta = train_and_save(seed=0)
    assert meta["val_accuracy"] >= 0.85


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
