#!/usr/bin/env python3
"""Score saved benchmark trajectories with an evaluator-only terrain disc.

Requires benchmark.py --traces. Runs no physics and changes no policy or original
success definition. Positions are the runner's sampled post-control positions;
timestamps index the corresponding completed control interval.
"""
import argparse
import gzip
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr import calibration as c, missions as ms, runtime
from omr.exposure import FootprintExposure


def evaluate(directory, indices, radius):
    directory=Path(directory);spec=ms.read_json(directory/'run.json')
    entries=spec['suite_cases'];declared=spec['indices']
    rows=[json.loads(s) for s in (directory/'episodes.jsonl').read_text().splitlines() if s.strip()]
    records=ms.validate_records(rows,entries,declared,require_complete=True)
    results=[]
    for i in indices:
        if i not in records:raise ValueError(f'Mission {i} is not in this completed benchmark')
        row=records[i];terrain,physical=c.make_world(entries[i]['case'])
        if physical!=entries[i]['physical_sha256']:raise ValueError('Saved terrain identity mismatch')
        with gzip.open(directory/'traces'/f'{i:03d}_{row["case"]}.json.gz','rt') as stream:
            log=json.load(stream)
        t=np.asarray(log['t'],float);x=np.asarray(log['x'],float);y=np.asarray(log['y'],float)
        if not len(t) or not(len(t)==len(x)==len(y)) or not np.isfinite(t).all():
            raise ValueError('Trace has missing or nonfinite trajectory samples')
        durations=np.diff(np.r_[0.,t])
        if np.any(durations<=0) or np.any(durations>.100001):raise ValueError('Trace must use the native control intervals')
        exposure=FootprintExposure(terrain,radius)
        for xx,yy,dt in zip(x,y,durations):exposure.add([xx,yy],float(dt))
        result=exposure.summary(success=row['goal'])
        result['footprint_exposure_note']='Sampled post-control positions weighted by control duration; spatial proxy, no continuous swept or physical collision claim'
        results.append(dict(index=i,case=row['case'],original_goal=row['goal'],original_center_safe=row['safe'],**result))
    return dict(schema=1,source_run=str(directory),positions='post-control sampled positions',results=results,
                interpretation='Evaluator-only disc overlap. Original goal and center-based safe completion remain separate.')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True)
    p.add_argument('--missions',default='all');p.add_argument('--radius',type=float,default=.75)
    p.add_argument('--out',default='results/footprint.json');a=p.parse_args(argv)
    entries=ms.read_json(Path(a.run)/'run.json')['suite_cases']
    report=evaluate(a.run,ms.select(a.missions,len(entries)),a.radius)
    target=runtime.output_file(a.out);c.write_json(target,report);print(target);return 0
if __name__=='__main__':raise SystemExit(main())
