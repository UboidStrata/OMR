#!/usr/bin/env python3
"""Stream passive display snapshots from the unchanged native episode loop.

Run with the combined base environment's Python. stdout is a versioned JSONL
pipe. Human and native-library output goes to stderr/logs.
"""
from __future__ import annotations
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr.avlite import Observation,PROTOCOL
from omr import calibration as c,configuration


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config');parser.add_argument('--seed',type=int,default=330000)
    parser.add_argument('--case-file',help='Exported comparison case JSON, including its physical identity')
    parser.add_argument('--kind',choices=('feshfesh','soft_field','mixed','lee_dune','dead_end'),default='feshfesh')
    parser.add_argument('--strategy',default='omr')
    parser.add_argument('--horizon',type=float,default=160.)
    parser.add_argument('--every',type=int,default=5,help='Display every N control cycles; does not change sensor/control rates')
    args=parser.parse_args(argv)
    if args.every<1 or not 0<args.horizon<1e6:parser.error('Use positive --every and --horizon')
    # Native capture temporarily redirects fd 1; keep the protocol on its own fd.
    with os.fdopen(os.dup(sys.stdout.fileno()),'w',buffering=1) as output:
        def send(packet):output.write(json.dumps(c.clean(packet),allow_nan=False)+'\n');output.flush()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                cfg=configuration.load(args.config)
                if not c.doctor()['ready_for_physics']:raise RuntimeError('Run with the prepared OMR .venv/bin/python; native dependencies missing')
                from omr.runner import run_episode
                from omr.strategies import REGISTRY
                if args.strategy not in REGISTRY:raise ValueError('Unknown strategy')
                terrain=None;sensor_seed=args.seed;case=None
                if args.case_file:
                    from omr.stack_experiments import world
                    case=c.read_json(args.case_file);terrain,_=world(case)
                    args.seed=case['seed'];sensor_seed=case['sensor_seed']
                send(dict(protocol=PROTOCOL,type='hello',source=c.source_identity(),environment=c.environment(),
                          cfg=cfg,kind=args.kind,seed=args.seed,strategy=args.strategy,
                          case=case,sensor_seed=sensor_seed,
                          scope='Read-only display; OMR owns all simulation and control; wall times include display overhead'))
                def snapshot(sim,belief,strategy,log,k):
                    # These reads are deterministic. Never call proprio/lidar or
                    # semantic_obs here: they consume RNG and alter live state.
                    x,y,theta=sim.state();plan=getattr(strategy,'plan',None)
                    path=() if plan is None else tuple(map(tuple,plan.path_xy[::max(1,(len(plan.path_xy)+255)//256)]))
                    t=float(log['t'][-1]);dt=sim.control_dt
                    send(Observation(t,x,y,theta,float(log['v'][-1]),max(0.,t-dt),
                         float(sim.v_cmd),float(sim.w_cmd),max(0.,t-dt),path,log['event'][-1]).packet())
                result,_,_=run_episode(kind=args.kind,seed=args.seed,strategy=args.strategy,cfg=cfg,
                    max_time=args.horizon,frame_cb=snapshot,frame_every=args.every,
                    terrain_override=terrain,sensor_seed=sensor_seed)
                send(dict(protocol=PROTOCOL,type='result',result=result))
        except BrokenPipeError:return 1
        except Exception as error:
            send(dict(protocol=PROTOCOL,type='error',error=f'{type(error).__name__}: {error}'));return 2
    return 0


if __name__=='__main__':raise SystemExit(main())
