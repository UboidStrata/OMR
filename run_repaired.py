"""Compatibility launcher: same options as before, now without wrappers.

The four repairs live in the source and are switched on by
configs/repaired_default.json. This forwards to scripts/run_mission.py.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from run_mission import main  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--out" not in args and "--list" not in args:
        args += ["--out", str(ROOT / "results/repaired_demo")]
    raise SystemExit(main(args))
