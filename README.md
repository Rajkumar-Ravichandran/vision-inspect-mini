# vision-inspect-mini

Synthetic 64×64 **defect blobs**; **HOG + LinearSVC**; target val accuracy ≥ **0.85**.

```bash
pip install -e ".[dev]"
make check
python -m vinspect.cli train --seed 99
python -m vinspect.cli image --seed 99
python -m vinspect.cli image path/to/inspection.png
```

Image inference accepts grayscale, RGB, and RGBA files and resizes them to the model's 64×64 input. The training command creates a model from synthetic centered-defect images; treat external-image predictions as a pipeline demo, not a validated inspection system.

Training metadata includes validation precision, recall, F1, balanced accuracy, and a confusion matrix in `[normal, defect]` order alongside accuracy.
It records two-sided 95% Wilson intervals for validation accuracy, defect precision, and defect recall. When the model predicts no defects, the precision interval is `null` because the denominator is zero.
It also records the Python and core library versions plus the stratified split settings for reproducibility.

See [PLAN.md](PLAN.md) and [CASE_STUDY.md](CASE_STUDY.md).
