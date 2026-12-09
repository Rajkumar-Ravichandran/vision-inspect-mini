import numpy as np
from skimage.io import imsave

from vinspect.cli import predict_image
from vinspect.data import make_image
from vinspect.train import ART, train_and_save


def test_val_accuracy_above_bar() -> None:
    meta = train_and_save(seed=0)
    assert meta["val_accuracy"] >= 0.85


def test_predict_image_loads_rgb_files_and_resizes(tmp_path) -> None:
    train_and_save(seed=0)
    image_path = tmp_path / "defect.png"
    image = make_image(True, seed=4)
    rgb = np.repeat(image[:, :, None], 3, axis=2)
    imsave(image_path, np.round(rgb * 255).astype(np.uint8), check_contrast=False)

    result = predict_image(image_path, ART / "model.joblib")

    assert result["image"] == str(image_path)
    assert result["predicted_defect"] is True
