#!/usr/bin/env python3
"""Write a separate AVLite observer profile without changing existing profiles."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr.runtime import output_file


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='results/avlite/omr_observer.yaml')
    args=parser.parse_args(argv)
    # JSON strings are valid YAML scalar values; no PyYAML dependency in OMR.
    plugin=json.dumps(str(ROOT/'integrations/avlite/omr_observer'))
    target=output_file(args.out)
    target.write_text('c69_apps:\n  c62_community_plugins:\n    omr_observer: '+plugin+'\n')
    print(target)
    return 0


if __name__=='__main__':raise SystemExit(main())
