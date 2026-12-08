# AVLite observer

Use the shared Python environment from the [OMR quickstart](../../README.md#quickstart).
The bridge displays OMR's state and actual commands. The OMR process owns the
physics, policy, and recovery. Use the headless runner when measuring native
execution time.

Check the SDK API with zero missions, then optionally observe one live mission.

```bash
.venv/bin/python -m omr observe --check-api
.venv/bin/python -m omr observe --live --kind feshfesh --seed 330000 \
  --config configs/repaired_default.json --horizon 160 --every 5
```

For an existing trace use `observe --trace PATH --headless`. For an exact
[matched experiment](../../docs/USAGE.md#matched-comparisons), pass its
`--case-file` and `--config`. Local GUI use requires Tkinter.

To register the plugin in AVLite Settings, generate the observer profile.

```bash
.venv/bin/python scripts/avlite_profile.py --out results/avlite/omr_observer.yaml
```
