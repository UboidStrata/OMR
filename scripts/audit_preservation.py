#!/usr/bin/env python3
"""Isolate saved-mission navigation differences in disposable child processes.

Default: four regressed cases, cached and uncached current planner (8 missions).
Add --arms cached uncached reference_engine for 12 missions. The reference arm
loads the complete original 15 November engine in its own disposable process.
No navigation module is swapped into the normal parent process.
"""
from __future__ import annotations
import argparse
import gzip
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import math
import multiprocessing as mp
import stat
import time
import zipfile
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from omr import calibration as c, missions as ms, runtime
from omr.progress import BatchProgress

ARMS=('cached','uncached','reference_engine','compact','logged','snapshot')


def plan(indices,arms,repeats):
    if not indices or len(set(indices))!=len(indices):raise ValueError('Choose distinct mission indices')
    if not arms or len(set(arms))!=len(arms) or set(arms)-set(ARMS):raise ValueError('Unknown or duplicate diagnostic arms')
    if type(repeats) is not int or repeats<1:raise ValueError('Repeats must be positive')
    # Alternation limits consistent warm-up/order bias while keeping one process
    # and one mission at a time. No worker can retain another arm's modules.
    return [dict(index=index,arm=arm,repeat=repeat)
            for repeat in range(repeats) for i,index in enumerate(indices)
            for arm in (list(reversed(arms)) if (repeat+i)%2 else arms)]


def reference_directory(target, supplied=None):
    if supplied is not None:
        root=Path(supplied).resolve()
        if not (root/'omr/runner.py').is_file():raise ValueError('Reference root needs omr/runner.py')
        return root
    archive=ROOT/'evidence/references/original_OMR_Final_20261115.zip'
    if not archive.is_file():raise ValueError('Original engine archive absent; supply --reference-root')
    directory=Path(target)/'reference_engine'
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            path=Path(entry.filename)
            if path.is_absolute() or '..' in path.parts or stat.S_ISLNK(entry.external_attr>>16):
                raise ValueError('Unsafe reference archive member')
        source.extractall(directory)
    roots=[p.parent.parent for p in directory.rglob('omr/runner.py')]
    if len(roots)!=1:raise ValueError('Reference archive must contain exactly one engine')
    return roots[0].resolve()


def install_reference_engine(root):
    """Install full reference imports only inside one disposable spawned child."""
    if any(name in sys.modules for name in ('omr.runner','omr.strategies','omr.mobility','omr.monitor')):
        raise RuntimeError('Reference engine must be loaded before navigation imports')
    for name in list(sys.modules):
        if name=='omr' or name.startswith('omr.'):del sys.modules[name]
    sys.path.insert(0,str(root))
    importlib.invalidate_caches()


def comparison_payload(result,log):
    # Added passive metrics and descriptions must not create false differences
    # when the older engine has identical trajectories and measured work.
    passive={'wall','stack_version','metric_version','information_mode','safe_success',
             'horizon_s','control_dt_s','capped_mission_time_s','action_time_semantics','plan_id_semantics','first_action_t','critical_causes','retreat_contacts','mechanisms','execution_status'}
    semantic={k:v for k,v in result.items() if k not in passive}
    energy=semantic.get('energy')
    if energy is not None:
        semantic['energy']={key:energy.get(key) for key in ('positive_work_j','negative_work_j')}
    if semantic.get('mobility'):
        semantic['mobility']=dict(semantic['mobility'])
        diagnostic=dict(semantic['mobility'].get('diagnostic',{}))
        diagnostic.pop('failed_replan',None)  # passive query provenance
        semantic['mobility']['diagnostic']=diagnostic
    trajectory={k:v for k,v in log.items() if k not in ('diagnostics','plan_id')}
    return dict(result=semantic,log=trajectory)


def comparison_fingerprint(result,log):
    return c.digest(comparison_payload(result,log))


def first_difference(left,right,path='$'):
    """First semantic JSON difference, including the array index/time channel."""
    if type(left) is not type(right):return dict(path=path,reference=left,actual=right)
    if isinstance(left,dict):
        for key in sorted(left.keys()|right.keys()):
            if key not in left or key not in right:return dict(path=path+'.'+key,reason='missing_key')
            found=first_difference(left[key],right[key],path+'.'+key)
            if found is not None:return found
    elif isinstance(left,list):
        if len(left)!=len(right):return dict(path=path,reference_length=len(left),actual_length=len(right))
        for i,(a,b) in enumerate(zip(left,right)):
            found=first_difference(a,b,f'{path}[{i}]')
            if found is not None:return found
    elif left!=right:return dict(path=path,reference=left,actual=right)
    return None


def one(job,suite,config,strategy,horizon,out,traces,reference_root=None,raw_lidar_cells=()):
    entry=ms.load_suite(suite)[job['index']]
    cfg=ms.load_config(config)
    if job['arm']=='reference_engine':install_reference_engine(reference_root)
    from omr import calibration as engine_calibration
    from omr.runner import run_episode
    case=entry['case'];terrain,physical=engine_calibration.make_world(case)
    if physical!=entry['physical_sha256']:raise ValueError('Saved world identity mismatch')
    from omr.instrumentation import Recorder,recording
    from omr.telemetry import logging
    # Import the capture helper before a reference engine can replace imports.
    # Only the explicit current-engine snapshot arm needs it.
    from contextlib import nullcontext
    if job['arm']=='snapshot':
        from omr.snapshots import capturing
    logged=job['arm']=='logged'
    prefix=Path(out)/f"{job['repeat']:02d}_{job['index']:03d}_{job['arm']}"
    recorder=Recorder(mode='full') if logged else None
    with (capturing(prefix,raw_lidar_cells) if job['arm']=='snapshot' else nullcontext()) as capture,recording(recorder),logging(str(prefix)+'.actionlog.jsonl' if logged else None,
                                    dict(scenario=case['layout']['base_kind'],cfg=cfg)):
        result,log,_=run_episode(kind=case['layout']['base_kind'],seed=case['layout']['seed'],
            strategy=strategy,cfg=cfg,max_time=horizon,terrain_override=terrain,
            sensor_seed=case['sensor_seed'],diagnostics=logged,fast_reads=job['arm']!='uncached')
    export_started=time.perf_counter()
    if capture is not None:capture.finish(result)
    if recorder is not None:recorder.export(prefix)
    semantic_path=Path(str(prefix)+'_semantic.json.gz')
    with gzip.open(semantic_path,'wt',encoding='utf-8') as stream:
        json.dump(c.clean(comparison_payload(result,log)),stream,allow_nan=False,separators=(',',':'))

    row=ms.record(job['index'],entry,result)
    row.update(job,actual_source_sha256=engine_calibration.source_identity()['sha256'],environment=engine_calibration.environment(),
               physical_sha256=physical,engine=str(reference_root) if job['arm']=='reference_engine' else 'current',
               fingerprint=comparison_fingerprint(result,log),semantic_path=semantic_path.name,
               export_wall_s=time.perf_counter()-export_started,diagnostics_enabled=logged)
    if traces:
        path=Path(out)/'traces'/f"{job['repeat']:02d}_{job['index']:03d}_{job['arm']}.json.gz"
        path.parent.mkdir(exist_ok=True)
        ms.save_trace(path,log);row['trace']=str(path.relative_to(out))
    return row


def summarize(jobs,rows):
    expected={(x['repeat'],x['index'],x['arm']) for x in jobs}
    if not expected:raise ValueError('Empty audit cannot establish equality')
    actual={}
    for row in rows:
        key=(row['repeat'],row['index'],row['arm'])
        if key not in expected or key in actual:raise ValueError('Unexpected or duplicate audit evidence')
        actual[key]=row
    missing=sorted(expected-set(actual))
    if missing:return dict(complete=False,expected=len(expected),completed=len(actual),missing=missing,pairs=[])
    pairs=[]
    for repeat,index in sorted({key[:2] for key in expected}):
        group={arm:actual[(repeat,index,arm)] for r,i,arm in expected if (r,i)==(repeat,index)}
        baseline=group.get('uncached',group.get('cached',next(iter(group.values()))))
        for arm,row in sorted(group.items()):
            if row is baseline:continue
            physical_match=bool(row.get('physical_sha256')) and row['physical_sha256']==baseline.get('physical_sha256')
            fingerprint_match=bool(row.get('fingerprint')) and row['fingerprint']==baseline.get('fingerprint')
            pairs.append(dict(repeat=repeat,index=index,reference=baseline['arm'],arm=arm,
                              physical_match=physical_match,exact_nonwall_match=physical_match and fingerprint_match,
                              reference_goal=baseline['goal'],goal=row['goal'],reference_safe=baseline['safe'],safe=row['safe']))
    stability=[]
    for index,arm in sorted({(i,a) for _,i,a in expected}):
        hashes=[row.get('fingerprint') for (r,i,a),row in actual.items() if i==index and a==arm]
        stability.append(dict(index=index,arm=arm,repeats=len(hashes),
                              stable=None if len(hashes)<2 else None not in hashes and len(set(hashes))==1))
    stable=not any(x['stable'] is False for x in stability)
    return dict(complete=True,expected=len(expected),completed=len(actual),missing=[],pairs=pairs,
                repeat_stability=stability,
                all_compared_equal=stable and bool(pairs) and all(p['exact_nonwall_match'] for p in pairs),
                interpretation='Within-host diagnostic. reference_engine uses the complete supplied engine (bundled15November by default); other arms use current source. Equality does not establish cross-host determinism or performance superiority.')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--suite',default=str(ms.DEFAULT_SUITE));p.add_argument('--config',default=str(ms.DEFAULT_CONFIG))
    p.add_argument('--missions',default='24,44,64,78');p.add_argument('--strategy',default='omr')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['cached','uncached'])
    p.add_argument('--reference-root',help='Optional original engine root; otherwise extract the bundled original archive')
    p.add_argument('--repeats',type=int,default=1);p.add_argument('--horizon',type=float,default=160.)
    p.add_argument('--raw-lidar-cell',action='append',default=[],metavar='IY,IX',help='Copy existing returns in snapshot arm only')
    p.add_argument('--out',default='results/preservation_audit');p.add_argument('--traces',action='store_true')
    p.add_argument('--dry-run',action='store_true');a=p.parse_args(argv)
    if not math.isfinite(a.horizon) or a.horizon<=0:p.error('Horizon must be finite and positive')
    raw_cells=[tuple(map(int,v.split(','))) for v in a.raw_lidar_cell]
    if len(raw_cells)>8 or any(len(v)!=2 or min(v)<0 for v in raw_cells):p.error('Use up to eight nonnegative IY,IX cells')
    entries=ms.load_suite(a.suite);indices=ms.select(a.missions,len(entries));jobs=plan(indices,a.arms,a.repeats)
    target=runtime.destination(a.out)
    reference_root=reference_directory(target,a.reference_root) if 'reference_engine' in a.arms else None
    manifest=dict(schema=1,purpose='preservation_source_diagnostic',jobs=jobs,suite_cases=entries,
                  cfg=ms.load_config(a.config),strategy=a.strategy,horizon_s=a.horizon,source=c.source_identity(),
                  environment=c.environment(),reference_root=None if reference_root is None else str(reference_root),
                  comparison_scope=('Supplied full engine versus current engine' if a.reference_root else
                                    'Full original 15 November engine versus current engine')+
                                   '; cache and logging modes are separate paired contrasts')
    import io
    from contextlib import redirect_stdout
    import numpy as np
    runtime_info={}
    for name in ('show_config','show_runtime'):
        stream=io.StringIO()
        try:
            with redirect_stdout(stream):getattr(np,name)()
            runtime_info[name]=stream.getvalue()
        except Exception as error:runtime_info[name]=dict(error=str(error))
    c.write_json(target/'numerical_runtime.json',runtime_info)
    c.write_json(target/'manifest.json',manifest)
    print(f'Output {target}; {len(jobs)} mission executions, sequential disposable processes',file=sys.stderr)
    if a.dry_run:return 0
    if not c.doctor()['ready_for_physics']:raise RuntimeError('Native dependencies missing; saved design only')
    from omr.native_output import banner
    banner()
    rows=[];errors=[]
    with runtime.numerical_threads(),runtime.native_logs(target),runtime.record_stream(target/'episodes.jsonl') as stream, \
            BatchProgress('Preservation audit',len(jobs),workers=1) as progress, \
            ProcessPoolExecutor(max_workers=1,max_tasks_per_child=1,mp_context=mp.get_context('spawn')) as pool:
        for job in jobs:
            try:
                row=pool.submit(one,job,a.suite,a.config,a.strategy,a.horizon,str(target),a.traces,None if reference_root is None else str(reference_root),raw_cells).result()
            except Exception as error:
                errors.append(dict(**job,error=str(error)));progress.update(f"{job['index']} {job['arm']} error",'error');continue
            stream.write(json.dumps(ms.clean(row),allow_nan=False)+'\n');stream.flush();rows.append(row)
            progress.update(f"{row['index']} {row['arm']} {'goal' if row['goal'] else row['failure']}",'goal' if row['goal'] else 'failure')
    report=summarize(jobs,rows);report['software_errors']=errors
    indexed={(r['repeat'],r['index'],r['arm']):r for r in rows}
    for pair in report['pairs']:
        if pair['exact_nonwall_match']:continue
        payloads=[]
        for arm in (pair['reference'],pair['arm']):
            row=indexed[(pair['repeat'],pair['index'],arm)]
            with gzip.open(target/row['semantic_path'],'rt',encoding='utf-8') as stream:payloads.append(json.load(stream))
        pair['first_difference']=first_difference(*payloads)
    c.write_json(target/'summary.json',report)
    print(f"Complete {len(rows)}/{len(jobs)}; {target/'summary.json'}")
    return 2 if errors or not report['complete'] else 0 if report['all_compared_equal'] else 1

if __name__=='__main__':raise SystemExit(main())
