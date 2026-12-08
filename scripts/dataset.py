#!/usr/bin/env python3
"""Prepare semantic datasets and freeze a validation-only threshold."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr.dataset_tools import prepare,select_threshold,absolute_manifest,write_json
from omr.runtime import output_file


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--catalog',required=True);p.add_argument('--out',required=True)
    p=sub.add_parser('calibrate');p.add_argument('--manifest',required=True);p.add_argument('--out',required=True)
    p.add_argument('--key',choices=('prediction','expert_prediction'),default='prediction')
    args=parser.parse_args(argv)
    if args.command=='prepare':print(prepare(args.catalog,args.out));return 0
    selection=select_threshold(args.manifest,key=args.key);data=absolute_manifest(args.manifest)
    data['threshold_selection']='validation_only'
    data.setdefault('threshold_selection_by_model',{})[args.key]='validation_only'
    data.setdefault('thresholds',{})[args.key]=selection['threshold']
    data.setdefault('threshold_calibrations',{})[args.key]=selection
    target=output_file(args.out);write_json(target,data);print(target);return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,OSError,KeyError) as error:print(f'ERROR: {error}',file=sys.stderr);raise SystemExit(2)
