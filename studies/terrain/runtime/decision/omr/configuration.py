"""The repaired controller profile, with explicit optional overrides.

Registry defaults remain available through parameters.resolve({}) for labelled
historical controls. Operational entry points use this module instead.
"""
import json
from pathlib import Path
from .parameters import resolve

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def load(path=None, overrides=None):
    cfg = json.loads((CONFIGS / "repaired_default.json").read_text())
    if path is not None:
        cfg.update(json.loads(Path(path).read_text()))
    cfg.update(overrides or {})
    return resolve(cfg)


def preset(name="repaired_default"):
    if name not in ("default", "repaired_default"):
        raise ValueError("Unknown controller preset; use repaired_default")
    return load()
