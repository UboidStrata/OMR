#!/usr/bin/env python3
"""Fresh-seed paired Original PP vs Hybrid PP using shared Nov18 wheel physics.

Matched, resumable PyBullet missions. Does not modify either source repository.
"""
from __future__ import annotations
import argparse, collections, concurrent.futures, csv, hashlib, json, math, os
from pathlib import Path
import random, statistics, subprocess, sys, time

HERE=Path(__file__).resolve().parent
OLD_DEFAULT=Path.home()/'omr_pair_compare'/'omr_unified'
NEW_DEFAULT=Path.home()/'omr_unified_updated_test'/'omr_unified_updated'
OUT_DEFAULT=Path.home()/'omr_pair_compare'/'results'/'fresh_original_vs_hybrid_1981000_25worlds'
ARMS=('original_pp','hybrid_pp')
DEFAULT_CONDITIONS=('nominal:visible','short_strip:visible','large_patch:visible',
                    'stress:mild_shortcut','stress:heterogeneous','stress:offset_core','stress:u_turn')
ALL_CONDITIONS=('nominal:visible','short_strip:hidden','short_strip:visible',
                'large_patch:hidden','large_patch:visible') + tuple('stress:'+s for s in ('firm_crest','mild_shortcut','severe_hidden','heterogeneous','offset_core','u_turn'))
FAMILIES=('firm_crest','mild_shortcut','severe_hidden','heterogeneous','offset_core','u_turn')
SOURCE_FILES={**{'old:'+x:x for x in (
    'omr/runner.py','omr/planner.py','omr/strategies.py','omr/configuration.py',
    'omr/parameters.py','omr/mapping.py','omr/monitor.py','omr/mobility.py',
    'omr/calibration.py','omr/terrain.py','omr/energy.py','omr/instrumentation.py',
    'omr/native_output.py','omr/sim.py','configs/repaired_default.json')},
    **{'new:'+x:x for x in ('omr/sim.py','omr/terrain.py','omr/energy.py',
                                  'omr/instrumentation.py','omr/terrain_experiments.py')},
    **{'controller:'+x:x for x in ('improved_pursuit.py','hybrid_pursuit.py','pp_episode_worker.py','fresh_pp_hybrid.py')}}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def stable(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def workers(request):
    try:allowed=set(os.sched_getaffinity(0))
    except AttributeError:allowed=set(range(os.cpu_count() or 2))
    core_ids=set()
    for cpu in allowed:
        t=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        try:core_ids.add(((t/'physical_package_id').read_text().strip(),(t/'core_id').read_text().strip()))
        except OSError:core_ids.add((0,cpu//2))
    try:
        quota,period=Path('/sys/fs/cgroup/cpu.max').read_text().split()[:2]
        quota_cpus=len(core_ids) if quota=='max' else max(1,int(quota)//int(period))
    except (OSError,ValueError):quota_cpus=len(core_ids)
    try:
        line=next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
        available_gb=int(line.split()[1])/1024**2
    except (OSError,StopIteration,ValueError):available_gb=4.
    mem_cap=max(1,int(available_gb//1.4))
    cap=max(1,min(len(core_ids),quota_cpus,mem_cap,12))
    return cap if request=='auto' else min(int(request),cap)

def get_output(args):return Path(args.out).expanduser().resolve()

def roots(args):
    old=Path(args.old).expanduser().resolve();new=Path(args.updated).expanduser().resolve()
    python=Path(args.python).expanduser().absolute()  # Preserve .venv/bin/python symlink; resolve() bypasses venv
    for root,label in ((old,'Nov16 original Unified'),(new,'Nov18 environment')):
        if not (root/'omr/runner.py').is_file():
            raise RuntimeError(f'Missing {label} at {root}')
    if not python.is_file():raise RuntimeError(f'Missing shared Python executable: {python}')
    for rel in ('omr/terrain.py','omr/energy.py','omr/instrumentation.py'):
        if sha(old/rel)!=sha(new/rel):
            raise RuntimeError('Shared physics prerequisites are not byte-identical: '+rel)
    proc=subprocess.run([str(python),'-c',
        'import numpy,scipy,skimage,pybullet,matplotlib;print("NATIVE_DEPS_OK")'],
        cwd=old,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if proc.returncode or 'NATIVE_DEPS_OK' not in proc.stdout:
        raise RuntimeError('Missing native Python requirements:\n'+proc.stdout[-2500:])
    return old,new,python

def make_cases(new,python,seed0,n):
    code=r'''
import json,sys,hashlib
from omr.benchmarking import canonical_cases
from omr.calibration import make_world, physical_identity
from omr.terrain_experiments import make
out=[]
for c in canonical_cases(int(sys.argv[1]),int(sys.argv[2])):
 t,ph=make_world(c)
 out.append(dict(recipe='canonical',label=c['layout']['variant']+':'+c['appearance'],
   seed=c['layout']['seed'],sensor_seed=c['sensor_seed'],id=c['id'],
   world_block=c['world_block'],entry=c,physical_sha256=ph,
   hidden_sha256=hashlib.sha256(t.hidden.tobytes()).hexdigest()))
for seed in range(int(sys.argv[1]),int(sys.argv[1])+int(sys.argv[2])):
 for family in json.loads(sys.argv[3]):
  t=make(family,seed)
  out.append(dict(recipe='stress',label='stress:'+family,seed=seed,
   sensor_seed=int(hashlib.sha256(f'phys3pp:{seed}:{family}'.encode()).hexdigest()[:8],16),
   family=family,id=hashlib.sha256(f'{seed}:{family}:3pp'.encode()).hexdigest()[:16],
   world_block=str(seed),physical_sha256=physical_identity(t),
   hidden_sha256=hashlib.sha256(t.hidden.tobytes()).hexdigest()))
print('CASES_JSON:'+json.dumps(out,sort_keys=True))
'''
    p=subprocess.run([str(python),'-c',code,str(seed0),str(n),json.dumps(FAMILIES)],
        cwd=new,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if p.returncode:raise RuntimeError('Terrain design failed:\n'+p.stdout[-3500:])
    matches=[x[11:] for x in p.stdout.splitlines() if x.startswith('CASES_JSON:')]
    if len(matches)!=1:raise RuntimeError('No valid terrain manifest from updated code: '+p.stdout[-1000:])
    cases=json.loads(matches[0]);assert len(cases)==11*n
    ids=[c['id'] for c in cases]
    if len(ids)!=len(set(ids)):raise RuntimeError('Duplicate case IDs')
    return cases

def prepare(a):
    old,new,python=roots(a);out=get_output(a);out.mkdir(parents=True,exist_ok=True)
    source_hashes={key:sha((old if key.startswith('old:') else new if key.startswith('new:') else HERE)/rel)
                   for key,rel in SOURCE_FILES.items()}
    cases=[c for c in make_cases(new,python,a.seed0,a.worlds) if c['label'] in a.conditions]
    expected_cases=a.worlds*len(a.conditions)
    if len(cases)!=expected_cases:
        raise RuntimeError(f'Expected {expected_cases} cases for selected labels but found {len(cases)}')
    jobs=[dict(arm=arm,case=case) for case in cases for arm in ARMS]
    design=dict(protocol='unified_historic_3pp_equal_wheel_v1',old_root=str(old),new_root=str(new),
      python=str(python),seed0=a.seed0,worlds=a.worlds,contact='wheels',
      horizon_s=a.horizon,selected_conditions=list(a.conditions),source_files=SOURCE_FILES,source_hashes=source_hashes,
      simulator_sha256=sha(new/'omr/sim.py'),families=FAMILIES,cases=cases,arms=ARMS,jobs=jobs,
      study_notes='Original vs Hybrid PP on fresh terrain seeds: old Nov16 OMR and shared updated wheel contact physics; selected canonical and stress terrains.')
    design['id']=stable(design)[:20]
    f=out/'design.json'
    if f.exists():
        if json.loads(f.read_text())!=design:
            raise RuntimeError(f'Existing frozen experiment at {out} differs. Use a NEW --out folder. Never overwrite completed trials.')
    else:f.write_text(json.dumps(design,indent=2)+'\n')
    print(f'PREPARED {len(cases)} matched terrain cases × 2 controllers = {len(jobs)} episodes',flush=True)
    print(f'Old navigation: {old}\nShared Nov18 wheel physics: {new}/omr/sim.py',flush=True)
    return design,out

def load_design(a):
    f=get_output(a)/'design.json'
    if not f.exists():raise RuntimeError('Run prepare first')
    d=json.loads(f.read_text())
    if d['id']!=stable({k:v for k,v in d.items() if k!='id'})[:20]:
        raise RuntimeError('Frozen design contents were modified')
    return d,get_output(a)

def validate_row(row,job,design,index):
    return (row.get('status')=='complete' and row.get('job_id')==index and
        row.get('arm')==job['arm'] and row.get('case')==job['case'] and
        row.get('simulator_sha256')==design['simulator_sha256'] and
        row.get('common_contact')=='wheels' and
        row.get('source_hashes')==design['source_hashes'] and
        row.get('physical_sha256')==job['case']['physical_sha256'] and
        row.get('hidden_sha256')==job['case']['hidden_sha256'])

def run_one(index,design,out):
    job=design['jobs'][index]
    target=out/'episodes'/f'{index:05}.json';log=out/'logs'/f'{index:05}.txt'
    if target.exists():
        try:row=json.loads(target.read_text())
        except Exception as exc:raise RuntimeError(f'Cannot parse existing {target}: {exc}')
        if not validate_row(row,job,design,index):
            raise RuntimeError('Saved result has mismatched physics/seed/source: '+str(target))
        return index,'cached',row
    log.parent.mkdir(parents=True,exist_ok=True)
    cmd=[design['python'],str(HERE/'pp_episode_worker.py'),'--design',str(out/'design.json'),
       '--index',str(index),'--output',str(target),'--old-root',design['old_root'],'--new-root',design['new_root']]
    env=os.environ.copy()
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[k]='1'
    env['PYTHONHASHSEED']='0'
    p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                     cwd=design['old_root'],env=env)
    log.write_text(p.stdout)
    if p.returncode or not target.exists():return index,'error',p.stdout[-3500:]
    row=json.loads(target.read_text())
    if not validate_row(row,job,design,index):return index,'error','Saved job identity/terrain/source check failed'
    return index,'complete',row

def do_run(a,pilot=False):
    if pilot:
        a=argparse.Namespace(**vars(a))
        a.seed0=a.seed0+100000;a.worlds=1
        out=get_output(a)
        a.out=str(out.with_name(out.name+'_pilot'))
    design,out=prepare(a)
    if pilot:
        labels=set(design['selected_conditions']) & {'stress:mild_shortcut','short_strip:visible'}
        if not labels: labels=set(design['selected_conditions'][:2])
        indices=[i for i,job in enumerate(design['jobs']) if job['case']['label'] in labels]
    else:indices=list(range(len(design['jobs'])))
    chosen=workers(a.workers);completed=0;errors=[];t0=time.monotonic()
    pending=sum(not (out/'episodes'/f'{i:05}.json').exists() for i in indices)
    print(f'Running {pending} pending / {len(indices)} selected; {chosen} workers',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=chosen) as pool:
        jobs={pool.submit(run_one,i,design,out):i for i in indices}
        for future in concurrent.futures.as_completed(jobs):
            i=jobs[future];completed+=1
            try:idx,status,record=future.result()
            except Exception as e:status='error';record=str(e)
            if status=='error':
                errors.append((i,record))
                print(f'ERROR #{i} {record[-900:]}',flush=True)
            else:
                res=record['result']
                print(f'[{completed}/{len(indices)}] {record["arm"]:13} '
                      f'{record["case"]["label"]:22} seed={record["case"]["seed"]} '
                      f'safe={record["safe"]} failure={res.get("failure")} {status}',flush=True)
    print(f'Elapsed {(time.monotonic()-t0)/60:.1f} min; software errors: {len(errors)}',flush=True)
    if errors:raise RuntimeError(f'{len(errors)} errors: see {out}/logs; do not interpret incomplete report')
    if not pilot:report(a)
    else:print('PILOT PASSED: run all with the unchanged main design')

def writecsv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def bootstrap(values_by_seed,rng,iterations=3000):
    values=[statistics.mean(x) for _,x in sorted(values_by_seed.items())]
    if len(values)<2:return (None,None)
    means=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(iterations))
    return (round(100*means[int(.025*(iterations-1))],2),round(100*means[int(.975*(iterations-1))],2))

def report(a):
    design,out=load_design(a)
    rows=[]
    for i,job in enumerate(design['jobs']):
        path=out/'episodes'/f'{i:05}.json'
        if not path.exists():raise RuntimeError(f'Missing episode #{i}, cannot generate complete report')
        row=json.loads(path.read_text())
        if not validate_row(row,job,design,i):raise RuntimeError(f'Mismatched saved episode: #{i}')
        r=row['result']
        rows.append(dict(arm=row['arm'],condition=row['case']['label'],seed=row['case']['seed'],
            case_id=row['case']['id'],safe=int(row['safe']),goal=int(r['success']),
            failure=r.get('failure') or '',violations=r.get('violations',0),
            hazard_s=r.get('hazard_time',0),time_s=r.get('time',0),
            capped_time_s=(r.get('time',0) if row['safe'] else design['horizon_s']),
            replans=r.get('n_replans',0),reverts=r.get('n_reverts',0),
            mobility_returns=r.get('n_mobility_returns',0),
            mobility_returns_completed=r.get('n_mobility_returns_completed',0),
            wall_s=row['wall_s'],
            rescue_windows=row['controller_stats'].get('rescue_windows_started',0),
            rescue_attempts=row['controller_stats'].get('rescue_attempts',0),
            rescue_proposals=row['controller_stats'].get('rescue_commands',0),
            rescue_forwarded=row['controller_stats'].get('rescue_forwarded_exact',0),
            rescue_modified=row['controller_stats'].get('rescue_modified_before_sim',0),
            rescue_watchdog=row['controller_stats'].get('watchdog_vetoes',0),
            controller_stats=json.dumps(row['controller_stats'],sort_keys=True)))
    folder=out/'report';folder.mkdir(exist_ok=True)
    writecsv(folder/'per_case.csv',rows)
    by={(r['arm'],r['case_id']):r for r in rows}
    if len(by)!=len(rows):raise RuntimeError('Duplicate controller/case results')
    all_cond=['overall']+sorted({r['condition'] for r in rows})
    sums=[];paired=[]
    rng=random.Random(20261121)
    for cond in all_cond:
        select=[r for r in rows if cond=='overall' or r['condition']==cond]
        for arm in ARMS:
            part=[r for r in select if r['arm']==arm]
            safe=sum(r['safe'] for r in part)
            blocks=collections.defaultdict(list)
            for r in part:blocks[r['seed']].append(r['safe'])
            lo,hi=bootstrap(blocks,rng)
            sums.append(dict(controller=arm,condition=cond,n=len(part),
                safe_goals=safe,safe_pct=round(100*safe/len(part),2),ci_low_pct=lo,ci_high_pct=hi,
                raw_goals=sum(r['goal'] for r in part),
                violation_episodes=sum(r['violations']>0 for r in part),
                violation_ticks=sum(r['violations'] for r in part),
                mean_hazard_s=round(statistics.mean(r['hazard_s'] for r in part),2),
                mean_capped_time_s=round(statistics.mean(r['capped_time_s'] for r in part),2),
                mean_wall_s=round(statistics.mean(r['wall_s'] for r in part),2),
                mean_replans=round(statistics.mean(r['replans'] for r in part),2),
                fallback_episodes=sum(r['rescue_windows']>0 for r in part),
                total_fallback_windows=sum(r['rescue_windows'] for r in part),
                total_rescue_proposals=sum(r['rescue_proposals'] for r in part),
                total_rescue_forwarded=sum(r['rescue_forwarded'] for r in part),
                total_rescue_modified=sum(r['rescue_modified'] for r in part),
                failures=json.dumps(dict(collections.Counter(r['failure'] for r in part if not r['goal'])),sort_keys=True)))
        for arm in ARMS[1:]:
            part=[r for r in select if r['arm']==arm]
            diffs=[r['safe']-by['original_pp',r['case_id']]['safe'] for r in part]
            groups=collections.defaultdict(list)
            for r,d in zip(part,diffs):groups[r['seed']].append(d)
            lo,hi=bootstrap(groups,rng)
            paired.append(dict(condition=cond,reference='original_pp',comparator=arm,n=len(part),
              delta_safe_percentage_points=round(100*statistics.mean(diffs),2),
              ci_low_pp=lo,ci_high_pp=hi,
              comparator_only_safe=sum(d==1 for d in diffs),
              reference_only_safe=sum(d==-1 for d in diffs)))
    writecsv(folder/'summary.csv',sums)
    # Case-level rescue opportunities and negative-control cases.
    case_rows=[]; event_rows=[]
    for case in design['cases']:
        orig=by['original_pp',case['id']];hyb=by['hybrid_pp',case['id']]
        if hyb['rescue_windows'] or orig['failure']=='controller_blocked' or orig['safe']!=hyb['safe']:
            case_rows.append(dict(seed=case['seed'],condition=case['label'],case_id=case['id'],
                original_safe=orig['safe'],hybrid_safe=hyb['safe'],
                original_failure=orig['failure'],hybrid_failure=hyb['failure'],
                rescue_windows=hyb['rescue_windows'],proposals=hyb['rescue_proposals'],
                forwarded=hyb['rescue_forwarded'],modified=hyb['rescue_modified'],
                watchdog_vetoes=hyb['rescue_watchdog'],original_violations=orig['violations'],
                hybrid_violations=hyb['violations']))
    writecsv(folder/'rescue_cases.csv',case_rows)
    if not case_rows:(folder/'rescue_cases.csv').write_text('seed,condition,case_id,original_safe,hybrid_safe,original_failure,hybrid_failure,rescue_windows,proposals,forwarded,modified,watchdog_vetoes,original_violations,hybrid_violations\n')
    for i,job in enumerate(design['jobs']):
        if job['arm']!='hybrid_pp':continue
        saved=json.loads((out/'episodes'/f'{i:05}.json').read_text())
        for ev in saved.get('rescue_events',[]):
            event_rows.append(dict(seed=job['case']['seed'],condition=job['case']['label'],
                case_id=job['case']['id'],**ev))
    writecsv(folder/'rescue_events.csv',event_rows)
    if not event_rows:(folder/'rescue_events.csv').write_text('seed,condition,case_id,event,t_sim,controller_tick,x,y,reason,v,w\n')
    writecsv(folder/'paired_effect.csv',paired)
    info=dict(protocol=design['protocol'],world_seeds=design['worlds'],seed0=design['seed0'],
       conditions=len(design['selected_conditions']),selected_conditions=design['selected_conditions'],paired_cases=len(design['cases']),total_runs=len(rows),
       arms=list(ARMS),simulator_sha256=design['simulator_sha256'],contact=design['contact'],
       original_unified_root=design['old_root'],updated_simulator_root=design['new_root'],
       limitations=['Synthetic wheel-contact friction/drag; not calibrated granular soil',
       'Identical physical worlds, sensor seeds, native OMR policy; controllers differ only',
       'These 25 fresh seeds have not been used to tune controllers; selected conditions emphasize potential blocked pathways' ,
       'Controller arcs use sampled grid geometry, not a field safety guarantee'])
    # Differentiate overall reliability and activation-conditioned exploratory analysis.
    pairs=[]
    for case in design['cases']:
        o=by['original_pp',case['id']];h=by['hybrid_pp',case['id']]
        pairs.append((o,h))
    activated=[(o,h) for o,h in pairs if h['rescue_windows']>0]
    blocked=[(o,h) for o,h in pairs if o['failure']=='controller_blocked']
    info['paired_outcomes']={
        'hybrid_only_safe':sum(o['safe']==0 and h['safe']==1 for o,h in pairs),
        'original_only_safe':sum(o['safe']==1 and h['safe']==0 for o,h in pairs),
        'both_safe':sum(o['safe']==1 and h['safe']==1 for o,h in pairs),
        'neither_safe':sum(o['safe']==0 and h['safe']==0 for o,h in pairs),
        'fallback_activated_cases':len(activated),
        'fallback_activated_hybrid_safe':sum(h['safe'] for o,h in activated),
        'fallback_activated_original_safe':sum(o['safe'] for o,h in activated),
        'original_terminal_controller_blocked_cases':len(blocked),
        'controller_blocked_hybrid_safe':sum(h['safe'] for o,h in blocked),
        'total_rescue_windows':sum(h['rescue_windows'] for o,h in pairs),
        'controller_proposed_rescue_commands':sum(h['rescue_proposals'] for o,h in pairs),
        'commands_forwarded_unchanged_to_simulator':sum(h['rescue_forwarded'] for o,h in pairs),
        'commands_modified_before_simulator':sum(h['rescue_modified'] for o,h in pairs)}
    (folder/'summary.json').write_text(json.dumps(info,indent=2)+'\n')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        labels=['Original PP','Hybrid PP']
        vals=[next(s['safe_pct'] for s in sums if s['controller']==k and s['condition']=='overall') for k in ARMS]
        fig,ax=plt.subplots(figsize=(8,5))
        ax.bar(labels,vals)
        ax.set_ylabel('Violation-free goal completion (%)');ax.set_ylim(0,105)
        ax.set_title('Fresh-seed Original vs Hybrid PP\nOriginal Nov16 Unified · common Nov18 wheel physics')
        ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
        for i,v in enumerate(vals):ax.text(i,v+1,f'{v:.1f}%',ha='center',fontsize=10)
        fig.tight_layout();fig.savefig(folder/'comparison.png',dpi=170);plt.close(fig)
    except ImportError:pass
    print('\nRESULTS:',folder,flush=True)
    for r in sums[:2]:print(f'  {r["controller"]:14}: {r["safe_goals"]}/{r["n"]} ({r["safe_pct"]:.1f}%) '
                             f'violation episodes={r["violation_episodes"]} wall/mission={r["mean_wall_s"]:.1f}s',flush=True)
    for r in paired[:1]:print(f'  vs Original: {r["comparator"]} {r["delta_safe_percentage_points"]:+.1f} pp',flush=True)

def status(a):
    d,out=load_design(a)
    counts=collections.Counter()
    for i,j in enumerate(d['jobs']):
        if (out/'episodes'/f'{i:05}.json').exists():counts[j['arm']]+=1
    for arm in ARMS:print(f'{arm:14}: {counts[arm]}/{len(d["cases"])}')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','pilot','all','resume','status','report'])
    p.add_argument('--old',default=str(OLD_DEFAULT));p.add_argument('--updated',default=str(NEW_DEFAULT))
    p.add_argument('--python',default=str(NEW_DEFAULT/'.venv/bin/python'))
    p.add_argument('--out',default=str(OUT_DEFAULT))
    p.add_argument('--seed0',type=int,default=1981000);p.add_argument('--worlds',type=int,default=25)
    p.add_argument('--conditions',default=','.join(DEFAULT_CONDITIONS),help='comma-separated condition labels, or all')
    p.add_argument('--horizon',type=float,default=160.)
    p.add_argument('--workers',default='auto')
    a=p.parse_args()
    if a.conditions.strip()=='all': a.conditions=tuple(ALL_CONDITIONS)
    else: a.conditions=tuple(x.strip() for x in a.conditions.split(',') if x.strip())
    if not a.conditions or len(set(a.conditions))!=len(a.conditions) or any(c not in ALL_CONDITIONS for c in a.conditions):p.error('Unknown/duplicate terrain condition; use --conditions all or listed labels')
    if a.worlds<1 or a.horizon<=0 or not math.isfinite(a.horizon):p.error('Positive --worlds and --horizon required')
    if a.workers!='auto' and (not a.workers.isdecimal() or int(a.workers)<1):p.error('--workers must be auto or a positive integer')
    if a.action=='prepare':prepare(a)
    elif a.action=='pilot':do_run(a,pilot=True)
    elif a.action in ('all','resume'):do_run(a)
    elif a.action=='status':status(a)
    else:report(a)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('ERROR:',str(exc),file=sys.stderr)
        raise SystemExit(2)
