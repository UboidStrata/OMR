#!/usr/bin/env python3
"""Reserve an organized experiment root and print its actual path for a shell variable."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omr.runtime import destination


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="results/session_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
    a = p.parse_args()
    path = destination(a.out).resolve()
    print(f"Session {path}", file=sys.stderr)
    print(path)


if __name__ == "__main__":
    main()
