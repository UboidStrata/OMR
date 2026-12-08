#!/usr/bin/env python3
"""Run native OMR with explicit schema-v1 logging and optional timeline rendering.

Adapted from the teammate's run_demo_logged interface. It uses source-verified
runner bindings instead of monkeypatching guessed interfaces. This command
does not render video.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from omr import calibration as c
from omr.configuration import load as load_config
from scripts.run_headless import execute


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",default="feshfesh")
    p.add_argument("--seed",type=int,default=101)
    p.add_argument("--strategy",default="omr")
    p.add_argument("--cfg",default="{}")
    p.add_argument("--cfg-file")
    p.add_argument("--max-time","--max_time",type=float,default=160)
    p.add_argument("--out",required=True,help="Unique file prefix, not an output directory")
    p.add_argument("--levels",default="ETP")
    p.add_argument("--no-render","--no_render",action="store_true")
    p.add_argument("--quiet",action="store_true")
    a=p.parse_args(argv)
    if a.max_time<=0 or not set(a.levels)<=set("ETP"):p.error("Invalid horizon or logging levels")
    cfg=load_config(a.cfg_file,overrides=json.loads(a.cfg))
    record=execute(kind=a.kind,seed=a.seed,strategy=a.strategy,cfg=cfg,max_time=a.max_time,
                   out=a.out,action_log=True,action_levels=tuple(a.levels),save_traces=True,quiet=a.quiet)
    if not a.no_render:
        from scripts.render_action_log import render_one
        for path in render_one(a.out+".actionlog.jsonl"):print("wrote",path)
    print(json.dumps(record["result"],indent=2))
    return 0 if record["result"]["success"] else 1


if __name__=="__main__":
    try:raise SystemExit(main())
    except Exception as error:
        print("ERROR:",error,file=sys.stderr);raise SystemExit(2)
