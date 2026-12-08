#!/usr/bin/env python3
"""Collect source-bound native detector streams with alarm responses disabled.

Nominal means soft terrain removed, not rocks removed. The replay tool therefore
uses only the prefix before evaluator hazard/lethal exposure for nominal rates.
"""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from omr import calibration as c
from scripts.diagnose_recovery import perform


def design(nominal_worlds=40,hazard_worlds=20):
    cfg=c.resolve(c.read_json(ROOT/'configs/detector_logging.json'))
    source=c.source_identity()["sha256"]
    jobs=[]
    for nominal,count,seed0 in ((True,nominal_worlds,420000),(False,hazard_worlds,430000)):
        for i in range(count):
            for appearance in (["visible"] if nominal else ["hidden","visible"]):
                case=dict(name=f"{'nominal' if nominal else 'hazard'}_{appearance}_{seed0+i}",generator="canonical",
                    seed=seed0+i,variant="nominal" if nominal else "large_patch",appearance=appearance,critical=False)
                job=dict(case=case,mode="logging",strategy="omr",cfg=cfg,source_sha256=source,horizon_s=160.0)
                job["id"]=c.digest(job)[:20];jobs.append(job)
    return dict(schema=1,purpose="detector_calibration",source_sha256=source,environment=c.environment(),jobs=jobs,
                split="420000 nominal and 430000 hazard ranges; disjoint from combined research study")


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results/detector_logs")
    p.add_argument("--nominal-worlds",type=int,default=40)
    p.add_argument("--hazard-worlds",type=int,default=20)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--retry-errors",action="store_true")
    p.add_argument("--quiet-progress",action="store_true")
    a=p.parse_args(argv)
    if min(a.nominal_worlds,a.hazard_worlds,a.workers)<1:p.error("Counts must be positive")
    if max(a.nominal_worlds,a.hazard_worlds)>1000:p.error("Keep each declared calibration range below 1000 worlds")
    manifest=design(a.nominal_worlds,a.hazard_worlds)
    if a.dry_run:
        print(json.dumps(dict(episodes=len(manifest['jobs']),purpose=manifest['purpose'],out=a.out),indent=2));return 0
    if not c.doctor()['ready_for_physics']:raise RuntimeError("Native dependencies missing; activate the locked environment")
    directory=Path(a.out);directory.mkdir(parents=True,exist_ok=True)
    with c.run_lock(directory):
        path=directory/'manifest.json'
        if path.exists() and c.read_json(path)!=manifest:raise ValueError("Source or design changed: use a new output directory")
        c.write_json(path,manifest)
        tasks=[(job,str(directory),a.workers,a.quiet_progress,a.retry_errors) for job in manifest['jobs']]
        def collect(iterator):
            rows=[]
            for i,row in enumerate(iterator,1):
                rows.append(row)
                print(f"detector logging {i}/{len(tasks)} {row['job']['case']['name']} {row['record']['status']}",flush=True)
            return rows
        if a.workers==1:rows=collect(map(perform,tasks))
        else:
            with mp.get_context('spawn').Pool(a.workers) as pool:rows=collect(pool.imap_unordered(perform,tasks))
        rows.sort(key=lambda r:r['job']['id'])
        errors=sum(row['record']['status']!='complete' for row in rows)
        c.write_json(directory/'collection_report.json',dict(episodes=rows,software_errors=errors,
            note="No thresholds were applied. Completed episodes may be navigation failures; use valid pre-intervention prefixes only."))
    return 2 if errors else 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as error:
        print('ERROR:',error,file=sys.stderr);raise SystemExit(2)
