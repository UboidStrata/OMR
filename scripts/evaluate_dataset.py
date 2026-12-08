#!/usr/bin/env python3
"""Score external semantic hazard predictions on a declared held-out dataset.

No simulation missions are run. Inputs are an explicit semantic label mapping,
sequence split manifest and saved probability arrays; see docs/REPRODUCIBILITY.md.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omr.dataset_evaluation import evaluate_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--out", required=True, help="New output JSON path; existing files are preserved")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    target = Path(args.out)
    if target.exists():
        raise ValueError(f"Output exists: {target}")
    result = evaluate_manifest(args.manifest, split=args.split, bootstrap=args.bootstrap, seed=args.seed)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(out=str(target), frames=result["frames"], sequences=result["sequences"], scope=result["scope"])))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
