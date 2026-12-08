#!/usr/bin/env python3
"""Inspect recorded forward recovery eligibility; never simulates changed motion."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr import stack_experiments as stack,calibration as c
from omr.mobility import MobilityRecovery

def inspect(run):
    run=Path(run);design=c.read_json(run/'stack_screen/design.json')
    rows=[json.loads(x) for x in (run/'stack_screen/episodes.jsonl').read_text().splitlines() if x.strip()]
    output=[]
    for row in rows:
        if row['profile'] not in ('combined','terrain') or row['case']['family'] not in ('severe_hidden','mild_shortcut'):continue
        terrain,physical=stack.world(row['case'])
        if physical!=row['physical_sha256']:raise ValueError('Terrain identity differs')
        trace=[json.loads(x) for x in (run/'stack_screen'/row['trace']).read_text().splitlines() if x.strip()]
        first_critical=None
        for x in trace:
            iy,ix=terrain.xy_to_ij(*x['post_xy'])
            if terrain.lethal[iy,ix]:first_critical=x['post_t'];break
        for mode,changes in [('parent',{}),('progress',dict(mobility_progress_mode='windowed')),
                             ('severity',dict(mobility_severity_cue=True)),
                             ('both',dict(mobility_progress_mode='windowed',mobility_severity_cue=True))]:
            cfg={**design['profiles'][row['profile']],**changes}
            belief=SimpleNamespace(N=terrain.N,res=terrain.res,
                mobility_exclusion=np.zeros((terrain.N,terrain.N),bool),
                add_traction_hypothesis=lambda *a,**k:None)
            recovery=MobilityRecovery(belief,cfg);requested=[]
            def start(now,pose):
                requested.append(float(now));return 0.,0.
            recovery.start=start
            previous=(0.,0.)
            for x in trace:
                recovery.update(x['pre_t'],x['pre_pose'],x['proprio'],previous)
                if requested:break
                previous=tuple(x['final_command'])
            output.append(dict(profile=row['profile'],family=row['case']['family'],mode=mode,
                request_s=requested[0] if requested else None,first_recorded_critical_s=first_critical,
                before_recorded_critical=bool(requested and (first_critical is None or requested[0]<first_critical))))
    return dict(source_at_analysis=c.source_identity(),environment_at_analysis=c.environment(),scope='Eligibility probe on recorded observations; anchor selection is stubbed. Changed caution/inference or commands invalidate a physical counterfactual. No rescue or escape viability is established.',rows=output)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True)
    p.add_argument('--out',required=True);a=p.parse_args(argv)
    result=inspect(a.run);c.write_json(a.out,result)
    for r in result['rows']:print(r)
    return 0
if __name__=='__main__':raise SystemExit(main())

