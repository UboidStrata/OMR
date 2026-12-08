#!/usr/bin/env python3
"""Design and resume a fixed matched benchmark, independently of profile export."""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr import calibration as c
from omr import benchmarking as b
from omr.progress import BatchProgress
from omr.configuration import load as load_config
from omr.runtime import destination, record_stream, workers as cap_workers


def one(args):
    design,job,directory,save_traces,fast=args
    start=time.perf_counter()
    row=dict(**job,design_id=design['id'],design_source_sha256=design['source']['sha256'],
             source_sha256=c.source_identity()['sha256'],
             environment=c.environment(),status='error')
    try:
        from omr.runner import run_episode
        from omr.instrumentation import Recorder,recording
        case=job['case']
        if 'legacy_kind' in case:
            from omr.terrain import make_terrain
            terrain=make_terrain(case['legacy_kind'],case['seed']);kind=case['legacy_kind'];seed=case['seed']
        else:
            terrain,_=c.make_world(case);kind='feshfesh';seed=case['layout']['seed']
        recorder=Recorder()
        with recording(recorder):
            result,log,_=run_episode(kind=kind,seed=seed,strategy=job['strategy'],cfg=design['cfg'],
                         terrain_override=terrain,sensor_seed=case['sensor_seed'],max_time=design['horizon_s'],
                         diagnostics=save_traces,fast_reads=fast)
        fingerprint=c.digest(dict(result={k:v for k,v in result.items() if k!='wall'},log=log))
        row.update(status='complete',result=result,timings=recorder.summary(),
                   physical_sha256=c.physical_identity(terrain),trajectory_sha256=fingerprint)
        if save_traces:
            path=Path(directory)/'traces'/(job['job_key']+'.jsonl')
            c.write_trace(path,log['diagnostics']);row['trace_path']=str(path.relative_to(directory))
    except Exception as error:
        row.update(error=str(error),traceback=traceback.format_exc())
    finally:
        try:
            import pybullet as bullet
            if bullet.isConnected():bullet.disconnect()
        except ImportError:pass
    row['wall_s']=time.perf_counter()-start
    return c.clean(row)


def validated_rows(design,directory,allow_partial=False):
    expected={j['job_key']:j for j in b.jobs(design)}
    if not expected:raise ValueError('Benchmark requires a nonempty expected job set')
    rows=c.latest_attempts(c.read_attempts(Path(directory)/'episodes.jsonl'))
    if set(rows)-set(expected):raise ValueError('Unexpected benchmark rows')
    for key,row in rows.items():
        job=expected[key]
        if (row.get('design_id')!=design['id']
                or row['case']!=job['case'] or row['strategy']!=job['strategy']):
            raise ValueError('Benchmark row identity mismatch')
    errors=sum(r['status']!='complete' for r in rows.values())
    missing=len(expected)-len(rows)
    if (errors or missing) and not allow_partial:
        raise ValueError(f'Benchmark incomplete: {missing} missing, {errors} software errors; resume or retry errors')
    valid=[rows[k] for k in sorted(rows) if rows[k]['status']=='complete']
    if len({c.digest(r['environment']) for r in valid})>1:raise ValueError('Mixed benchmark environments')
    physical={}
    for row in valid:
        key=row['case'].get('layout_id',row['case']['id'])
        if key in physical and physical[key]!=row['physical_sha256']:raise ValueError('Physical pairing mismatch')
        physical[key]=row['physical_sha256']
    sources=sorted({r.get('source_sha256','unrecorded') for r in valid})
    return valid,dict(expected=len(expected),completed=len(valid),missing=missing,software_errors=errors,
                      execution_sources=sources,mixed_execution_sources=len(sources)>1)


def run(design,directory,workers,save_traces=False,retry_errors=False,dry_run=False):
    b.validate(design)
    all_jobs=b.jobs(design)
    episodes=Path(directory)/'episodes.jsonl'
    try:
        previous=c.latest_attempts(c.read_attempts(episodes))
    except ValueError:
        if dry_run:raise
        # An interrupted final write must be retained before it can be retried.
        # A malformed interior record remains an error after this repair.
        with c.run_lock(directory),record_stream(episodes):pass
        previous=c.latest_attempts(c.read_attempts(episodes))
    pending=[j for j in all_jobs if j['job_key'] not in previous or
             (previous[j['job_key']]['status']=='error' and retry_errors)]
    workers=cap_workers(workers,len(pending))
    if dry_run:
        print(json.dumps(dict(expected=len(all_jobs),pending=len(pending),workers=workers),indent=2));return 0
    if not c.doctor()['ready_for_physics']:raise RuntimeError('Activate the locked project environment')
    from omr.native_output import banner
    banner();os.environ['OMR_NATIVE_NOTICE']='1'
    os.environ.setdefault('OMR_NATIVE_LOG_DIR',str(Path(directory)/'native_logs'))
    with c.run_lock(directory):
        # Recheck after acquiring the lock; error rows require an explicit retry.
        validated_rows(design,directory,allow_partial=True)
        previous=c.latest_attempts(c.read_attempts(Path(directory)/'episodes.jsonl'))
        pending=[j for j in all_jobs if j['job_key'] not in previous or
                 (previous[j['job_key']]['status']=='error' and retry_errors)]
        envpath=Path(directory)/'run_environment.json'
        if envpath.exists() and c.read_json(envpath)!=c.environment():raise ValueError('Runtime environment changed')
        c.write_json(envpath,c.environment())
        args=[(design,j,str(directory),save_traces,True) for j in pending]
        with BatchProgress('baselines',len(all_jobs),done=len(all_jobs)-len(pending),workers=workers) as progress, record_stream(Path(directory)/'episodes.jsonl') as stream:
            def consume(iterator):
                for row in iterator:
                    stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
                    result=row.get('result',{});outcome='goal' if result.get('success') else 'fail' if row['status']=='complete' else 'error'
                    progress.update(f"last {row['strategy']} {b.condition(row['case'])} {row['case']['world_block']} {outcome}",outcome)
            if workers==1:consume(map(one,args))
            else:
                with mp.get_context('spawn').Pool(workers) as pool:consume(pool.imap_unordered(one,args))
    _,state=validated_rows(design,directory,allow_partial=True)
    c.write_json(Path(directory)/'completion.json',state);print(json.dumps(state))
    return 0 if not state['missing'] and not state['software_errors'] else 2


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    d=sub.add_parser('design');d.add_argument('--out',required=True)
    d.add_argument('--suite',choices=('canonical','legacy'),default='canonical')
    d.add_argument('--source-study');d.add_argument('--phases',nargs='+',choices=('tuning','validation','final'),default=['tuning','validation'])
    d.add_argument('--candidate-id');d.add_argument('--cfg-file');d.add_argument('--legacy-config',action='store_true')
    d.add_argument('--phase',choices=('development','validation','final'),default='development',
                   help='Declared use of this fixed evaluation set; final cases must remain unseen until frozen')
    d.add_argument('--seed0',type=int,default=700000);d.add_argument('--worlds',type=int,default=20)
    d.add_argument('--noise-repeats',type=int,default=1);d.add_argument('--horizon',type=float,default=160)
    d.add_argument('--strategies',nargs='+',choices=b.STRATEGIES,default=list(b.STRATEGIES))
    r=sub.add_parser('run');r.add_argument('--design',required=True);r.add_argument('--workers',type=int,default=4)
    r.add_argument('--save-traces',action='store_true');r.add_argument('--retry-errors',action='store_true');r.add_argument('--dry-run',action='store_true')
    v=sub.add_parser('verify');v.add_argument('--design',required=True);v.add_argument('--repeats',type=int,default=2)
    v.add_argument('--out',required=True)
    a=p.parse_args(argv)
    if a.command=='design':
        if a.worlds<1 or a.noise_repeats<1:p.error('World and noise counts must be positive')
        if a.source_study and a.suite!='canonical':p.error('Source-study cases use the canonical suite')
        if a.legacy_config and (a.cfg_file or a.candidate_id):p.error('Legacy configuration cannot be combined with another configuration')
        if a.candidate_id and not a.source_study:p.error('Candidate ID requires --source-study')
        if a.candidate_id and a.cfg_file:p.error('Select candidate ID or cfg-file')
        source=None;label='shared repaired defaults'
        cfg={} if a.legacy_config else load_config(a.cfg_file)
        if a.legacy_config:label='legacy defaults for historical replay'
        if a.source_study:
            study=c.read_json(a.source_study);c.validate_design(study)
            if len(set(a.phases))!=len(a.phases):p.error('Duplicate phases')
            if a.phase in ('validation','final') and a.phases!=[a.phase]:
                p.error('--phase validation/final requires the matching --phases source split only')
            if 'final' in a.phases and a.phase!='final':p.error('Final source cases require --phase final')
            cases=[case for phase in a.phases for case in study['cases'][phase]]
            source=dict(study_id=study['id'],phases=a.phases,candidate_id=a.candidate_id,
                        interpretation='Inspected tuning and validation worlds are development evidence')
            if a.candidate_id:
                cfg=next(x['cfg'] for x in study['candidates'] if x['id']==a.candidate_id)
                label='shared settings from candidate '+a.candidate_id
        else:
            if a.suite=='legacy' and a.noise_repeats!=1:p.error('Legacy replay uses the historical sensor seed')
            cases=b.legacy_cases(a.seed0,a.worlds) if a.suite=='legacy' else b.canonical_cases(a.seed0,a.worlds,a.noise_repeats)
        directory=destination(a.out)
        design=b.make_design(cases=cases,cfg=cfg,source_study=source,strategies=a.strategies,horizon=a.horizon,
                             config_label=label,evaluation_phase=a.phase)
        c.write_json(directory/'benchmark.json',design)
        print(f"Designed {len(cases)} cases x {len(a.strategies)} policies = {len(b.jobs(design))} episodes. {directory/'benchmark.json'}")
        return 0
    design=c.read_json(a.design);b.validate(design);directory=Path(a.design).parent
    if a.command=='run':
        if a.workers<1:p.error('Workers must be positive')
        return run(design,directory,a.workers,a.save_traces,a.retry_errors,a.dry_run)
    if a.repeats<1:p.error('Repeats must be positive')
    if not c.doctor()['ready_for_physics']:raise RuntimeError('Activate the locked environment')
    from omr.native_output import banner
    banner();os.environ['OMR_NATIVE_NOTICE']='1'
    rows=[];work=b.jobs(design)
    with BatchProgress('exact check',len(work)*a.repeats*2,workers=1) as progress:
        for repeat in range(a.repeats):
            for i,job in enumerate(work):
                pair={}
                for fast in ([False,True] if (repeat+i)%2==0 else [True,False]):
                    row=one((design,job,str(directory),False,fast));pair['optimized' if fast else 'reference']=row
                    progress.update(f"{job['strategy']} {b.condition(job['case'])} {'optimized' if fast else 'reference'}")
                x,y=pair['reference'],pair['optimized']
                exact=(x['status']==y['status']=='complete' and x['physical_sha256']==y['physical_sha256'] and x['trajectory_sha256']==y['trajectory_sha256'])
                rows.append(dict(repeat=repeat,job_key=job['job_key'],exact_match=exact,**pair))
    ref=sum(x['reference']['wall_s'] for x in rows);opt=sum(x['optimized']['wall_s'] for x in rows)
    c.write_json(a.out,dict(design_id=design['id'],source=c.source_identity(),environment=c.environment(),
                          all_exact=all(x['exact_match'] for x in rows),reference_wall_s=ref,optimized_wall_s=opt,speedup=ref/opt,rows=rows))
    print(f"Exact: {all(x['exact_match'] for x in rows)}; speed ratio {ref/opt:.3f}x. {a.out}")
    return 0 if all(x['exact_match'] for x in rows) else 1


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,RuntimeError,StopIteration,FileNotFoundError) as error:
        print('ERROR:',error,file=sys.stderr);raise SystemExit(2)
