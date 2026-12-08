#!/usr/bin/env python3
"""Exact-read microbenchmark, native equivalence checks and worker throughput.

These outputs are performance evidence, never a development gate or study.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from omr import calibration as c
from omr import configuration


def topology():
    allowed=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else list(range(os.cpu_count() or 1))
    cores=set()
    for cpu in allowed:
        path=Path('/sys/devices/system/cpu')/f'cpu{cpu}'/'topology'
        try:cores.add(((path/'physical_package_id').read_text().strip(),(path/'core_id').read_text().strip()))
        except OSError:cores=set();break
    physical=len(cores) or None
    quota=None
    try:
        limit,period=(Path('/sys/fs/cgroup/cpu.max').read_text().split())[:2]
        if limit!='max':quota=max(1,int(limit)//int(period))
    except (OSError,ValueError,ZeroDivisionError):pass
    suggested=min(physical or max(1,len(allowed)//2),quota or len(allowed))
    return dict(logical_cpus_available=len(allowed),physical_cores_available=physical,
                cgroup_v2_cpu_quota_floor=quota,suggested_workers=suggested,affinity=allowed)


def reference_module(name):
    path=ROOT/'reference_performance_base'/f'{name}.py'
    if not path.is_file():
        raise FileNotFoundError(
            f'Historical benchmark source is missing: {path}. '
            'Use micro --reference-mode current (the default) for a standalone '
            'current-code comparison. Historical mode requires the actual '
            'matching historical mapping.py and planner.py; do not copy current '
            'files into reference_performance_base.'
        )
    spec=importlib.util.spec_from_file_location('omr._performance_reference_'+name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def sample_map(cls):
    import numpy as np
    b=cls(161,.5,cfg={'obstacle_height_m':.15})
    rng=np.random.default_rng(741)
    y,x=np.mgrid[:161,:161]
    h=.01*x+.006*y+.25*np.exp(-((x-91)**2+(y-83)**2)/6)
    b.n_obs[:]=20;b.w_sum[:]=100;b.wh_sum[:]=h*100;b.wh2_sum[:]=h*h*100+.02
    b.a_soft[:]=rng.uniform(.3,3,b.a_soft.shape);b.a_firm[:]=rng.uniform(1,8,b.a_firm.shape)
    b.mobility_exclusion[80:95,75:90]=True;b._dirty=True;b.refresh()
    return b


def micro(repeats=50,reference_mode='current'):
    """Compare identical fixed-map queries before timing either read path.

    Current mode compares uncached full-path evaluation with cached blocking-only
    checks in the installed implementation. Only explicit historical mode loads
    archived kernels; current-mode speedup is not an old-release comparison.
    """
    import numpy as np
    from omr import mapping,planner
    if reference_mode not in ('current','historical'):
        raise ValueError('reference_mode must be current or historical')
    historical=reference_mode=='historical'
    reference_mapping=reference_module('mapping') if historical else mapping
    reference_planner=reference_module('planner') if historical else planner
    old=sample_map(reference_mapping.BeliefMap)
    new=sample_map(mapping.BeliefMap)
    path=np.column_stack((np.linspace(-30,30,121),np.full(121,-5.)))
    def cycle(b,fast):
        with b.read_cycle() if fast else nullcontext():
            blocked=planner.path_blocked(b,path,1.6) if fast else reference_planner.evaluate_path(b,path,1.6,False)[3]
            maps=b.cost_maps();slip=b.expected_slip();lethal=b.p_lethal_slope()
            return blocked,maps,slip,lethal
    before=cycle(old,False);after=cycle(new,True)
    def equal(a,b):
        if isinstance(a,tuple):
            for x,y in zip(a,b):equal(x,y)
        else:np.testing.assert_array_equal(a,b)
    equal(before,after)
    values={'reference':[],'optimized':[]}
    for i in range(repeats+4):
        for fast in ([False,True] if i%2 else [True,False]):
            start=time.perf_counter();cycle(new if fast else old,fast);elapsed=time.perf_counter()-start
            if i>=4:values['optimized' if fast else 'reference'].append(elapsed)
    med={k:statistics.median(v)*1000 for k,v in values.items()}
    return dict(purpose='performance_microbenchmark',exact_arrays_equal=True,repeats=repeats,
        reference_mode=reference_mode,historical_revision_compared=historical,
        comparison=dict(reference=('historical' if historical else 'current')+'_uncached_full_path',
                        optimized='current_cached_blocking_only'),
        median_cycle_ms=med,speedup=med['reference']/med['optimized'],
        scope='161 by 161 fixed belief; blocked check plus cost/slip/geometry reads; excludes sensors, physics, logging and fresh height reconstruction',
        source=c.source_identity()['sha256'],environment=c.environment())


def native_case(name,fast=True,max_time=160.,strategy='omr'):
    from scripts.diagnose_recovery import definitions
    from omr.runner import run_episode
    from omr.instrumentation import Recorder,recording
    case=next(x for x in definitions() if x['name']==name)
    if case['generator']=='original':
        from omr.terrain import make_terrain
        terrain=make_terrain('feshfesh',case['seed']);sensor_seed=case['seed']
    else:
        layout=dict(seed=case['seed'],base_kind='feshfesh',variant=case['variant'])
        terrain,_=c.make_world(dict(layout=layout,appearance=case['appearance']))
        sensor_seed=int(c.digest(dict(layout=layout,repeat=0))[:8],16)
    recorder=Recorder();start=time.perf_counter()
    with recording(recorder):
        result,log,_=run_episode(terrain_override=terrain,sensor_seed=sensor_seed,
            kind='feshfesh',seed=case['seed'],cfg=configuration.load(),
            strategy=strategy,max_time=max_time,diagnostics=True,fast_reads=fast)
    wall=time.perf_counter()-start
    semantic_result={k:v for k,v in result.items() if k!='wall'}
    return dict(case=name,optimized=fast,wall_s=wall,physical_sha256=c.physical_identity(terrain),
        outcome=result,fingerprint=c.digest(dict(result=semantic_result,log=log)),
        timings=recorder.summary())


def native_job(job):return native_case(*job)


def verify(cases,repeats,max_time,strategy='omr'):
    from omr.progress import BatchProgress
    rows=[]
    with BatchProgress('equivalence',len(cases)*repeats*2,workers=1) as progress:
        for repeat in range(repeats):
            for i,name in enumerate(cases):
                pair={}
                for fast in ([False,True] if (repeat+i)%2==0 else [True,False]):
                    value=native_case(name,fast,max_time,strategy);pair['optimized' if fast else 'reference']=value
                    progress.update(f"{name} {'optimized' if fast else 'reference'} {value['outcome']['failure'] or 'goal'}")
                pair.update(repeat=repeat,case=name,exact_match=pair['reference']['fingerprint']==pair['optimized']['fingerprint']
                    and pair['reference']['physical_sha256']==pair['optimized']['physical_sha256'])
                rows.append(pair)
    old=sum(r['reference']['wall_s'] for r in rows);new=sum(r['optimized']['wall_s'] for r in rows)
    result=dict(purpose='native_performance_equivalence',all_exact=all(r['exact_match'] for r in rows),
        speedup=old/new,reference_wall_s=old,optimized_wall_s=new,rows=rows,
        logging='Recorder and full diagnostic trace retained; action-log file writing excluded',
        source=c.source_identity()['sha256'],environment=c.environment(),max_time=max_time,
        strategy=strategy,cases=cases,repeats=repeats,cfg=configuration.load())
    result['proof_id']=c.digest(result)
    return result


def reusable_proof(proof,cases,repeats,max_time,strategy):
    if (not cases or len(cases)!=len(set(cases)) or type(repeats) is not int or repeats<1
            or proof.get('purpose')!='native_performance_equivalence' or proof.get('all_exact') is not True
            or proof.get('source')!=c.source_identity()['sha256'] or proof.get('environment')!=c.environment()
            or proof.get('max_time')!=max_time or proof.get('strategy')!=strategy
            or proof.get('cases')!=cases or proof.get('repeats')!=repeats
            or proof.get('cfg')!=configuration.load()
            or proof.get('proof_id')!=c.digest({k:v for k,v in proof.items() if k!='proof_id'})):
        return False
    rows=proof.get('rows',[])
    return (len(rows)==len(cases)*repeats and
            [(r.get('repeat'),r.get('case')) for r in rows]==[(i,n) for i in range(repeats) for n in cases] and
            all(r.get('exact_match') is True and r['reference']['fingerprint']==r['optimized']['fingerprint']
                and r['reference']['physical_sha256']==r['optimized']['physical_sha256'] for r in rows))


def scale(cases,counts,repeats,max_time,strategy='omr'):
    import multiprocessing as mp
    jobs=[(name,True,max_time,strategy) for _ in range(repeats) for name in cases]
    batches=[];reference=None
    for count in counts:
        start=time.perf_counter()
        if count==1:rows=list(map(native_job,jobs))
        else:
            with mp.get_context('spawn').Pool(count) as pool:rows=pool.map(native_job,jobs)
        wall=time.perf_counter()-start;fingerprints=[r['fingerprint'] for r in rows]
        if reference is None:reference=fingerprints
        batches.append(dict(workers=count,wall_s=wall,episodes=len(rows),episodes_per_min=60*len(rows)/wall,
                            exact_match=reference==fingerprints,rows=rows))
        print(f'scaling workers={count} batch_wall={wall:.2f}s exact={reference==fingerprints}',flush=True)
    return dict(purpose='native_worker_scaling',all_exact=all(r['exact_match'] for r in batches),
        suggested_workers=min(batches,key=lambda r:r['wall_s'])['workers'],topology=topology(),batches=batches,
        environment=c.environment(),source=c.source_identity()['sha256'],max_time=max_time)


def analyze(suite,stages=None):
    data=c.read_json(suite);records=[r['record'] for r in data['episodes']]
    totals={}
    for record in records:
        for key,value in record.get('timings',{}).items():
            row=totals.setdefault(key,dict(calls=0,total_ms=0.))
            row['calls']+=value['calls'];row['total_ms']+=value['total_ms']
    denominator=totals.get('runner.control_cycle',{}).get('total_ms',0)
    for row in totals.values():
        row['mean_ms']=row['total_ms']/max(1,row['calls'])
        row['fraction_of_control_inclusive']=row['total_ms']/denominator if denominator else None
    result=dict(purpose='uploaded_profile_analysis',episodes=len(records),
        summed_job_wall_s=sum(r.get('job_wall_s',0) for r in records),
        summed_simulated_s=sum(r.get('result',{}).get('time',0) for r in records),
        timings=dict(sorted(totals.items(),key=lambda x:-x[1]['total_ms'])),
        warning='Inclusive times overlap. Summed job wall time is not parallel batch elapsed time.')
    if stages:
        rows=[json.loads(line) for line in Path(stages).read_text().splitlines() if line.strip()]
        result['workflow_stages']=sorted(rows,key=lambda r:-r['wall_s'])
        result['workflow_measured_stage_wall_s']=sum(r['wall_s'] for r in rows)
        result['stage_note']='Rows are separate invocations, including retries and resumed stages; do not add them to inclusive component times.'
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    w=sub.add_parser('workers');w.add_argument('--plain',action='store_true')
    m=sub.add_parser('micro');m.add_argument('--repeats',type=int,default=50);m.add_argument('--out',default='results/runtime_micro.json')
    m.add_argument('--reference-mode',choices=('current','historical'),default='current',
                   help='Current: standalone cached/uncached comparison; historical: requires archived kernels')
    a=sub.add_parser('analyze');a.add_argument('--suite',required=True);a.add_argument('--stages');a.add_argument('--out',default='results/runtime_profile.json')
    for name in ('verify','scale'):
        q=sub.add_parser(name);q.add_argument('--cases',default='seed101,large_hidden_80000,large_hidden_80001,nominal_60000')
        q.add_argument('--strategy',choices=('omr','periodic','threshold','reactive'),default='omr')
        q.add_argument('--repeats',type=int,default=2);q.add_argument('--max-time',type=float,default=160.)
        q.add_argument('--out',default=f'results/runtime_{name}.json')
        if name=='scale':q.add_argument('--workers',default='1,2,4,8')
        else:q.add_argument('--reuse-exact',action='store_true',help='Reuse only a complete, matching native equivalence proof')
    a=p.parse_args(argv)
    if a.command=='workers':
        info=topology();print(info['suggested_workers'] if a.plain else json.dumps(info,indent=2));return 0
    if getattr(a,'repeats',1)<1 or getattr(a,'max_time',1)<=0:p.error('counts and time must be positive')
    if a.command in ("verify","scale"):
        from omr.native_output import banner
        banner();os.environ["OMR_NATIVE_NOTICE"]="1"
    if a.command=='micro':
        try:result=micro(a.repeats,a.reference_mode)
        except FileNotFoundError as error:p.error(str(error))
    elif a.command=='analyze':result=analyze(a.suite,a.stages)
    else:
        if not c.doctor()['ready_for_physics']:raise RuntimeError('Native dependencies missing; activate the locked project environment')
        from scripts.diagnose_recovery import definitions
        names=[r['name'] for r in definitions()]
        cases=names if a.cases=='all' else a.cases.split(',')
        if not cases or set(cases)-set(names):p.error('unknown or empty case list')
        if a.command=='verify':
            if a.reuse_exact and Path(a.out).exists() and reusable_proof(c.read_json(a.out),cases,a.repeats,a.max_time,a.strategy):
                print(f'Reusing exact native equivalence proof: {a.out}');return 0
            result=verify(cases,a.repeats,a.max_time,a.strategy)
        else:
            counts=[int(x) for x in a.workers.split(',')]
            if not counts or min(counts)<1:p.error('workers must be positive')
            result=scale(cases,counts,a.repeats,a.max_time,a.strategy)
    c.write_json(a.out,result)
    print(f"{a.command}: all_exact={result.get('all_exact',result.get('exact_arrays_equal','n/a'))}; "
          f"speedup={result.get('speedup','n/a')}; full report: {a.out}")
    return 0 if result.get('all_exact',True) else 1


if __name__=='__main__':raise SystemExit(main())
