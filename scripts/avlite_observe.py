#!/usr/bin/env python3
"""Launch the AVLite observer explicitly, independent of GUI bootstrap order."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr.avlite import observer_arguments


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);observer_arguments(parser);args=parser.parse_args(argv)
    sys.path.insert(0,str(ROOT/'integrations/avlite'))
    try:from omr_observer import OMRObserver
    except ImportError as error:
        raise RuntimeError('AVLite could not be imported. Use the combined base environment after uv lock and uv sync --locked. '
                           f'Import detail: {error}') from error
    return OMRObserver().run(args,[])


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,RuntimeError,OSError,ImportError,TypeError,AttributeError) as error:
        print(f'ERROR: {error}',file=sys.stderr);raise SystemExit(2)
