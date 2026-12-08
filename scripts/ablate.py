#!/usr/bin/env python3
"""Design and resume matched mechanism experiments. Defaults run no physics."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import multiprocessing as mp
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr import calibration as c,configuration,experiments as e,runtime
from omr.progress import BatchProgress


def execute(args):
    data,job,trace,directory=args
    row=dict(**job,design_id=data['id'],execution_source=c.source_identity()['sha256'],environment=c.environment(),status='error')
    try:
        from omr.experimental import register
        register(**data['trigger_settings'])
        from omr.runner import run_episode
        from omr.instrumentation import Recorder,recording
        terrain,physical=c.make_world(job['case']);case=job['case']
        arm=next(a for a in data['arms'] if a['name']==job['arm'])
        recorder=Recorder()
        with recording(recorder):
            result,log,_=run_episode(kind=case['layout']['base_kind'],seed=case['layout']['seed'],
                terrain_override=terrain,sensor_seed=case['sensor_seed'],strategy=arm['strategy'],cfg=arm['cfg'],
                max_time=data['horizon_s'],diagnostics=trace)
        row.update(status='complete',result=result,physical_sha256=physical,timings=recorder.summary())
        if trace:
            import gzip
            path=Path(directory)/'traces'/(job['job_key']+'.jsonl.gz');path.parent.mkdir(exist_ok=True)
            with gzip.open(path,'wt') as stream:
                for sample in log['diagnostics']:stream.write(json.dumps(c.clean(sample),allow_nan=False)+'\n')
            row.update(trace=str(path.relative_to(directory)),return_activity=e.return_activity(log['diagnostics']))
    except Exception as error:row.update(error=str(error),traceback=traceback.format_exc())
    return c.clean(row)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('design');p.add_argument('--question',choices=('trigger_propagation','components','slip_reference'),required=True)
    p.add_argument('--worlds',type=int,default=2);p.add_argument('--seed0',type=int,default=1800000)
    p.add_argument('--config');p.add_argument('--horizon',type=float,default=160.);p.add_argument('--out',required=True)
    p.add_argument('--absolute-slip-threshold',type=float,default=.25)
    p.add_argument('--absolute-attitude-threshold-deg',type=float,default=18.)
    p=sub.add_parser('run');p.add_argument('--design',required=True);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--traces',action='store_true');p.add_argument('--dry-run',action='store_true')
    p.add_argument('--retry-errors',action='store_true')
    p=sub.add_parser('report');p.add_argument('--design',required=True)
    args=parser.parse_args(argv)
    if args.command=='design':
        data=e.design(args.question,cfg=configuration.load(args.config),seed0=args.seed0,worlds=args.worlds,horizon=args.horizon,
                      absolute_slip_threshold=args.absolute_slip_threshold,absolute_attitude_threshold_deg=args.absolute_attitude_threshold_deg)
        out=runtime.destination(args.out);c.write_json(out/'design.json',data)
        print(f"{out/'design.json'}; {len(e.jobs(data))} missions planned; 0 executed");return 0
    path=Path(args.design);data=c.read_json(path);directory=path.parent
    try:rows=c.read_attempts(directory/'episodes.jsonl')
    except ValueError:
        if args.command!='run' or args.dry_run:raise
        with c.run_lock(directory),runtime.record_stream(directory/'episodes.jsonl'):pass
        rows=c.read_attempts(directory/'episodes.jsonl')
    e.summarize(data,rows)
    if args.command=='report':
        report=e.summarize(data,rows);c.write_json(directory/'summary.json',report)
        print(json.dumps(report,allow_nan=False));return 0 if report['status']=='complete' else 1
    if args.dry_run:
        done={r['job_key'] for r in rows if r['status']=='complete' or not args.retry_errors}
        print(json.dumps(dict(planned=len(e.jobs(data)),pending=sum(j['job_key'] not in done for j in e.jobs(data)),
                              workers=runtime.workers(args.workers,len(e.jobs(data))))));return 0
    if not c.doctor()['ready_for_physics']:raise RuntimeError('Native dependencies missing; design preserved')
    with c.run_lock(directory):
        rows=c.read_attempts(directory/'episodes.jsonl');e.summarize(data,rows)
        # Preserve error attempts outside the counted record stream before retry.
        if args.retry_errors and any(r['status']=='error' for r in rows):
            c.write_json(runtime.output_file(directory/'error_attempts.json'),[r for r in rows if r['status']=='error'])
            rows=[r for r in rows if r['status']=='complete']
            temporary=directory/'episodes.retry.tmp'
            temporary.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))
            temporary.replace(directory/'episodes.jsonl')
        done={r['job_key'] for r in rows};pending=[j for j in e.jobs(data) if j['job_key'] not in done]
        count=runtime.workers(args.workers,len(pending))
        with runtime.native_logs(directory),runtime.record_stream(directory/'episodes.jsonl') as output, \
             BatchProgress('Mechanisms',len(e.jobs(data)),done=len(done),workers=count) as progress:
            values=[(data,j,args.traces,str(directory)) for j in pending]
            def consume(iterator):
                for row in iterator:
                    rows.append(row);output.write(json.dumps(row,allow_nan=False)+'\n');output.flush()
                    outcome='goal' if (row.get('result') or {}).get('safe_success') else 'fail' if row['status']=='complete' else 'error'
                    progress.update(row['arm'],outcome)
            if count==1:consume(map(execute,values))
            else:
                with ProcessPoolExecutor(max_workers=count,mp_context=mp.get_context('spawn')) as pool:
                    futures=[pool.submit(execute,value) for value in values]
                    consume(future.result() for future in as_completed(futures))
    report=e.summarize(data,rows);c.write_json(directory/'summary.json',report)
    print(f"{report['status']}: {directory/'summary.json'}")
    return 0 if report['status']=='complete' else 1


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,RuntimeError,OSError) as error:print(f'ERROR: {error}',file=sys.stderr);raise SystemExit(2)
