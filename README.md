# vision-inspect-mini

Synthetic 64×64 **defect blobs**; **HOG + LinearSVC**; target val accuracy ≥ **0.85**.

```bash
pip install -e ".[dev]"
make check
python -m vinspect.cli image --seed 99
```

See [PLAN.md](PLAN.md) and [CASE_STUDY.md](CASE_STUDY.md).