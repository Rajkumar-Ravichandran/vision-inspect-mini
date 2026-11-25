from vinspect.train import train_and_save


def test_val_accuracy_above_bar() -> None:
    meta = train_and_save(seed=0)
    assert meta["val_accuracy"] >= 0.85
