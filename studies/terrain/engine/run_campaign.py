#!/usr/bin/env python3
"""Resumable frozen-source OMR root-cause experiment. All workers are isolated.
Development: exact archived 34 missions. Calibration / validation: disjoint worlds.
No truth is passed to navigation policies. All analyses run after episode completion.
"""
import argparse, concurrent.futures as cf, copy, hashlib, itertools, json, os, subprocess, sys, tempfile, time
from pathlib import Path
from profiles import BANK,CORE,FACTORIAL,REACTIVE_FACTORIAL,PILOT_CASES,change,shared_contact
from run_study import read,write,sha,require,validate_reference,new_cases,refcode
from report_campaign import build,folder,ranking
from diagnostics import analyze_episode
from belief_visuals import verify
HERE=Path(__file__).resolve().parent
HOME=Path.home()/'omr_pair_compare'/'results'
DEFAULT_REFERENCE=HERE/'reference_design.json'
DEVELOPMENT_STAGES=('pilot','core','factorial','diagnose')
SEEDS={'calibrate':12081000,'validate':13081000}
WORLDS={'calibrate':3,'validate':10}


def digest(q):return refcode.stable(q)

def package_sources():
    return {str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*.py')) if '__pycache__' not in p.parts}

def native_sources(reference):
    r=copy.deepcopy(reference)
    # Original archive hashes are checked BEFORE extending them to all native modules.
    for tag,root in [('old',Path(r['old_root'])),('new',Path(r['new_root']))]:
        for p in sorted((root/'omr').rglob('*.py')):
            if '__pycache__' in p.parts:continue
            rel=str(p.relative_to(root));k=tag+':'+rel
            r['source_files'][k]=rel;r['source_hashes'][k]=sha(p)
    return r

def runtime_info(reference):
    code='import sys,json,importlib.metadata as m;import pybullet,numpy,scipy,skimage,matplotlib;print("INFO:"+json.dumps(dict(python=sys.version,packages={x:m.version(x) for x in ("pybullet","numpy","scipy","scikit-image","matplotlib")})))'
    r=subprocess.run([reference['python'],'-c',code],cwd=reference['old_root'],capture_output=True,text=True,check=True)
    matches=[x[5:] for x in r.stdout.splitlines() if x.startswith('INFO:')]
    require(len(matches)==1,'Could not identify runtime dependencies');return json.loads(matches[0])

def safe_out(out,reference,other=()):
    for root in (Path(reference['old_root']),Path(reference['new_root']),HERE,*other):
        root=root.resolve();require(out!=root and root not in out.parents and out not in root.parents,'Separate output directory required: '+str(root))

def make_design(r,cases,notes):
    d={k:copy.deepcopy(v) for k,v in r.items() if k!='id'}
    ctrls=['hybrid_pp','original_pp']
    d.update(cases=cases,jobs=[dict(arm=a,case=c) for c in cases for a in ctrls],arms=ctrls,seed0=min(c['seed'] for c in cases),worlds=len({c['seed'] for c in cases}),selected_conditions=sorted({c['label'] for c in cases}),study_notes=notes)
    d['id']=digest(d)[:20];return d

def unique_add(bank,aliases,name,p):
    p=copy.deepcopy(p)
    for k,v in bank.items():
        if v==p:aliases[name]=k;return k
    bank[name]=p;aliases[name]=name;return name

def old_ranking(path):
    d=read(path/'design.json');m=read(path/'manifest.json');s=read(path/'selection.json');status=read(path/'status.json')
    require(status.get('bank_complete') and s.get('complete') and status.get('errors',0)==0,'Previous stage is incomplete or has infrastructure errors')
    require(s['manifest_id']==m['manifest_id'] and s['source_hashes']==package_sources() and s['native_sources']==d['source_hashes'],'Previous stage source or manifest drift')
    require(s.get('baseline_replay_ok') and s.get('evaluator_consistency_ok') and s.get('fairness_ok'),'Previous stage has an unresolved replay/evaluator/fairness mismatch')
    # Recompute numeric rank from recorded metrics; do not trust CSV types or editable scores.
    from report_campaign import stats
    scores=[]
    for n,p in m['profiles'].items():
        rr=[read(folder(path,i,c,n)/'metrics.json') for i,c in enumerate(d['cases'])]
        require(all(x['manifest_id']==m['manifest_id'] for x in rr),'Metrics belong to a different run')
        scores.append(dict(profile=n,policy=p['strategy'],**stats(rr,float(d['horizon_s']),len(d['cases']))))
    scores.sort(key=ranking)
    return d,m,s,scores

def composable_omr(p):
    return p['strategy']=='omr' and not p['legacy'] and p['overrides'].get('monitor_actions_enabled',True) and p['overrides'].get('allow_revert',True)

def calibration_bank(m,scores):
    """Use two best platform origins, then match EVERY platform across both policies.
    OMR decision settings may be irrelevant to Reactive; we disclose this rather
    than pretend the algorithms have identical tuning dimensionality.
    """
    p=m['profiles'];best_o=next((r['profile'] for r in scores if composable_omr(p[r['profile']])),None)
    best_r=next((r['profile'] for r in scores if p[r['profile']]['strategy']=='reactive' and not p[r['profile']]['legacy']),None)
    require(best_o is not None and best_r is not None,'Both policy families need complete development results')
    bank={};aliases={}
    for n in ('compact','guard_balanced','reactive_compact','reactive_guard_balanced'):
        unique_add(bank,aliases,n,BANK[n])
    origins=[]
    for n in (best_o,best_r):
        q=change(p[n],strategy='omr');
        if not any(q==x[1] for x in origins):origins.append((n,q))
    # Predetermined combinations, evaluated on new development seeds. No on-test retuning.
    for j,(n,q) in enumerate(origins):
        variants={'base':q,'anchor_range':change(q,{'mobility_anchor_fallback_m':1.5,'mobility_max_backtrack_m':12.}), 'return_budget':change(q,{'mobility_max_returns':5}), 'deliberation':change(q,{'h_map':12.,'switch_margin_s':5.}), 'combined':change(q,{'mobility_anchor_fallback_m':1.5,'mobility_max_backtrack_m':12.,'mobility_max_returns':5,'h_map':12.,'switch_margin_s':5.})}
        if q['guard']:
            variants['combined']['guard']['max_defer_m']=12.
        for variant,p0 in variants.items():
            for policy in ('omr','reactive'):
                unique_add(bank,aliases,f'{policy}_platform{j+1}_{variant}',change(p0,strategy=policy))
    meta=dict(origin_omr=best_o,origin_reactive=best_r,origin_profiles=[n for n,q in origins],rule='Top composable OMR and top Reactive by identical lexicographic criteria; each unique platform crossed with base, anchor/range, return budget, deliberation, and combined hypothesis; both policies evaluated. OMR-only preferences have no effect on Reactive. Full re-evaluation on disjoint development seeds.',trial_hypotheses=['base','anchor_range','return_budget','deliberation','combined'])
    return bank,aliases,meta

def validation_bank(m,s,exploratory):
    names={}
    for pol in ('omr','reactive'):
        names[pol]=s['selected'].get(pol)
        if names[pol] is None and exploratory:names[pol]=s['exploratory_best'].get(pol)
        require(names[pol] is not None,'No qualified '+pol+' candidate. Inspect diagnosis or explicitly use --exploratory (not qualification).')
    o=m['profiles'][names['omr']];r=m['profiles'][names['reactive']];bank={};aliases={}
    for n in ('compact','guard_balanced','reactive_compact','reactive_guard_balanced'):unique_add(bank,aliases,n,BANK[n])
    for n,p in [('selected_omr',o),('selected_reactive',r),('reactive_matched_to_selected_omr',change(o,strategy='reactive')),('omr_matched_to_selected_reactive',change(r,strategy='omr')),('omr_on_omr_contact_only',shared_contact(o,'omr')),('reactive_on_omr_contact_only',shared_contact(o,'reactive'))]:unique_add(bank,aliases,n,p)
    meta=dict(source_selection=names,exploratory=bool(exploratory and any(s['selected'].get(k) is None for k in names)),rule='Frozen selected OMR and independently selected Reactive, crossed matched-platform controls, same contact-only mapping controls, original Compact and Balanced references. No changes permitted after validation begins.')
    return bank,aliases,meta

def archives(paths):
    result=[]
    for path in paths:
        path=Path(path).resolve()
        if not (path/'design.json').is_file():continue
        d=read(path/'design.json');result.append((path,{c['id']:(i,c) for i,c in enumerate(d['cases'])}))
    return result

def archived_check(sources,c,name,newfolder):
    oldname={'compact_mixture_prior':'compact_prior','compact_mixture_local':'compact_local','guard_balanced_mixture_prior':'guard_balanced_prior','guard_balanced_mixture_local':'guard_balanced_local'}.get(name,name)
    for root,ids in sources:
        if c['id'] not in ids:continue
        i,other=ids[c['id']];old=folder(root,i,other,oldname)
        if not ((old/'result.json').is_file() and (old/'trace.json').is_file()):continue
        if c['physical_sha256']!=other['physical_sha256'] or c['hidden_sha256']!=other['hidden_sha256'] or c['sensor_seed']!=other['sensor_seed']:return 'mismatch',dict(reason='Archived case identity differs',archive=str(old))
        check=verify(old,newfolder);check['archive']=str(old)
        return 'matched' if check['reproduced'] else 'mismatch',check
    return 'not_available',None

def write_manifest(out,d,manifest):
    manifest['manifest_id']=digest(manifest)[:24];out.mkdir(parents=True,exist_ok=True)
    for path,data in [(out/'design.json',d),(out/'manifest.json',manifest)]:
        if path.exists():require(read(path)==data,'Frozen manifest differs; use a new output directory: '+str(path))
        else:write(path,data)
    for n,p in manifest['profiles'].items():write(out/'profiles'/f'{n}.json',p)

def map_capture(mode,family,i,c,name):
    if mode=='all':return True
    if mode=='none':return False
    if family=='development':
        # Exact archived screen indices. Save full maps for key policy/guard/monitor contrasts.
        return i in {9,11,12,17,19,22,24,30} and name in set(CORE+['compact_noprop','compact_no_map_alarm','compact_no_monitor','guard_balanced_direct_local_selective','compact_mixture_local','guard_balanced_mixture_local'])
    # Fresh cohorts: one first world, mixed/mild/severe diagnostic cases only.
    return c['label'] in ('stress:mild_shortcut','stress:heterogeneous','ladder:mild_hidden','ladder:severe_hidden') and c['seed']==map_capture.first_seed

def run_probe(reference,d):
    probes=['compact','guard_balanced','local_direct','reactive_compact','compact_no_revert','compact_contact_only','guard_balanced_direct_local_selective','compact_mixture_local','compact_original_pp']
    with tempfile.TemporaryDirectory(prefix='omr_doctor_') as tmp:
        tmp=Path(tmp);write(tmp/'design.json',d)
        for n in probes:
            p=BANK[n];write(tmp/'profile.json',p);index=0 if p['controller']=='hybrid_pp' else 1
            env={**os.environ,'SELECTIVE_PROFILE':str(tmp/'profile.json'),'SELECTIVE_TRACE':str(tmp/'trace.json'),'PYTHONHASHSEED':'0'};env.pop('BELIEF_NPZ',None)
            cmd=[reference['python'],str(HERE/'worker.py'),'--design',str(tmp/'design.json'),'--index',str(index),'--output',str(tmp/'result.json'),'--old-root',d['old_root'],'--new-root',d['new_root'],'--probe']
            run=subprocess.run(cmd,cwd=d['old_root'],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            require(run.returncode==0 and 'probe_ok' in run.stdout,n+' probe failed:\n'+run.stdout[-8000:]);print('PASS',n,flush=True)
    print('Doctor complete: frozen hashes, Python dependencies, case generation and mechanism source anchors passed. No physics episode executed.',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',required=True,choices=('doctor',*DEVELOPMENT_STAGES,'calibrate','validate'))
    ap.add_argument('--out',type=Path);ap.add_argument('--reference',type=Path,default=DEFAULT_REFERENCE);ap.add_argument('--from-study',type=Path)
    ap.add_argument('--jobs',default='2');ap.add_argument('--worlds',type=int);ap.add_argument('--seed0',type=int);ap.add_argument('--maps',choices=('core','all','none'),default='core');ap.add_argument('--exploratory',action='store_true');ap.add_argument('--timeout',type=float,default=900.)
    ap.add_argument('--archive',type=Path,nargs='*',default=[HOME/'selective_omr'/'screen',HOME/'guard_only'/'pilot',HOME/'spatial_belief'])
    a=ap.parse_args();reference=read(a.reference);validate_reference(reference)
    require(reference['contact']=='wheels' and reference['horizon_s']==160.0,'This study requires the frozen wheel-contact 160 s evaluator')
    runtime=runtime_info(reference);r=native_sources(reference);sources=package_sources();original_cases=reference['cases']
    require(len(original_cases)==34 and {c['seed'] for c in original_cases}=={5081000,5081001},'Expected exact 34-case selective screening reference')
    if a.stage=='doctor':
        d=make_design(r,original_cases,'Doctor: exact archived terrain and shared physics');run_probe(reference,d);return
    require(a.out is not None,'Specify --out');out=a.out.expanduser().resolve();safe_out(out,r,([a.reference.resolve().parent] if a.reference.resolve().parent!=HERE else [])+[p for p in a.archive if p.exists()])
    require(a.timeout>0,'Positive infrastructure timeout required');jobs=refcode.workers(a.jobs);require(jobs>=1,'Positive worker count required')
    require(a.jobs=='auto' or 1<=int(a.jobs)<=12,'jobs must be 1..12 or auto')
    aliases={};selection_meta={};parents=[]
    if a.stage in DEVELOPMENT_STAGES:
        family='development';cases=copy.deepcopy(original_cases);profiles=copy.deepcopy(BANK)
        require(a.seed0 is None and a.worlds is None,'Development uses exact archived cases; do not replace seeds')
        selected_cases=PILOT_CASES if a.stage=='pilot' else list(range(len(cases)))
        selected_names=CORE if a.stage in ('pilot','core') else FACTORIAL+REACTIVE_FACTORIAL+['local_direct','local_direct_narrow'] if a.stage=='factorial' else list(profiles)
    else:
        family=a.stage;require(a.from_study is not None,'Supply --from-study');parent=a.from_study.resolve();safe_out(out,r,[parent]);pd,pm,ps,scores=old_ranking(parent)
        require(pd['source_hashes']==r['source_hashes'] and pm['runtime']==runtime,'Native source/runtime differs across stages')
        require(pm['family']==('development' if a.stage=='calibrate' else 'calibrate'),'Wrong parent stage')
        parents=[*pm.get('parent_cohorts',[]),dict(family=pm['family'],manifest_id=pm['manifest_id'],seeds=sorted({c['seed'] for c in pd['cases']}),physical_sha256=sorted({c['physical_sha256'] for c in pd['cases']}) )]
        if a.stage=='calibrate':profiles,aliases,selection_meta=calibration_bank(pm,scores)
        else:profiles,aliases,selection_meta=validation_bank(pm,ps,a.exploratory)
        seed=SEEDS[a.stage] if a.seed0 is None else a.seed0;worlds=WORLDS[a.stage] if a.worlds is None else a.worlds
        require(worlds>=2,'Use at least two new worlds');cases=new_cases(r,seed,worlds)
        prior_seeds={c['seed'] for c in original_cases}|{v for p in parents for v in p['seeds']}
        prior_hashes={c['physical_sha256'] for c in original_cases}|{v for p in parents for v in p['physical_sha256']}
        require(not prior_seeds&{c['seed'] for c in cases},'World seed overlap with development/calibration');require(not prior_hashes&{c['physical_sha256'] for c in cases},'Physical world overlap with development/calibration')
        selected_cases=list(range(len(cases)));selected_names=list(profiles)
    d=make_design(r,cases,'Root-cause study '+family+'; frozen physics, sensing, critical evaluator, case identity and matched policy contracts')
    manifest=dict(family=family,reference=reference['id'],design=d['id'],profiles=profiles,aliases=aliases,selection_meta=selection_meta,parent_cohorts=parents,package_sources=sources,runtime=runtime,maps=a.maps,metric_priority=['critical_safety','safe_completion','worst_condition','failure_capped_time','positive_shaft_work_per_delivered_mission'],note='Noncritical hazard exposure is diagnostic only. No simulator terrain truth in policies. New code/source/runtime requires a new output folder.')
    write_manifest(out,d,manifest);map_capture.first_seed=min(c['seed'] for c in cases);archive_sources=archives(a.archive) if family=='development' else []
    tasks=[(i,n) for i in selected_cases for n in selected_names]
    existing_errors=read(out/'errors.json') if (out/'errors.json').exists() else {}
    errors=dict(existing_errors)
    print(f'{a.stage}: {len(selected_cases)} matched missions × {len(selected_names)} profiles = {len(tasks)} scheduled episodes. Full bank {len(cases)*len(profiles)}. Workers: {jobs}. Valid caches reused.',flush=True)
    if a.stage in ('calibrate','validate'):print('Frozen stage setup:',json.dumps(selection_meta),flush=True)
    def execute(i,name):
        c=cases[i];p=profiles[name];f=folder(out,i,c,name);f.mkdir(parents=True,exist_ok=True);target=f/'result.json';trace=f/'trace.json';maps=f/'belief.npz';metric=f/'metrics.json';need_maps=map_capture(a.maps,family,i,c,name);index=2*i+(p['controller']=='original_pp')
        cached=target.is_file() and trace.is_file() and (not need_maps or maps.is_file())
        if cached:
            z=read(target);require(refcode.validate_row(z,d['jobs'][index],d,index) and z.get('selective_profile')==p,'Cached episode identity/profile differs: '+str(f))
            require(z['result'].get('strategy')==p['strategy'] and z['result'].get('information_mode')=='normal','Cached episode used wrong policy/information')
            if metric.exists():
                row=read(metric);require(row['manifest_id']==manifest['manifest_id'] and row['case_id']==c['id'] and row['profile']==name and (f/'timeline.json').exists(),'Cached metrics mismatch: '+str(f));return row,'cached'
        else:
            # Incomplete infrastructure runs have no valid result and may be repeated. Genuine failure rows are never discarded.
            require(not target.exists() or not trace.exists() or (need_maps and not maps.exists()),'Unexpected partial state')
            if target.exists():target.unlink()
            if metric.exists():metric.unlink()
            env={**os.environ,'SELECTIVE_PROFILE':str(out/'profiles'/f'{name}.json'),'SELECTIVE_TRACE':str(trace),'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}
            env.pop('BELIEF_NPZ',None)
            if need_maps:env['BELIEF_NPZ']=str(maps)
            cmd=[d['python'],str(HERE/'worker.py'),'--design',str(out/'design.json'),'--index',str(index),'--output',str(target),'--old-root',d['old_root'],'--new-root',d['new_root']]
            with (f/'worker.log').open('w') as log:subprocess.run(cmd,cwd=d['old_root'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=a.timeout)
            z=read(target)
        require(refcode.validate_row(z,d['jobs'][index],d,index) and z['selective_profile']==p,'Result identity mismatch');require(z['result'].get('strategy')==p['strategy'] and z['result'].get('information_mode')=='normal','Unexpected policy or privileged information')
        tr=read(trace);require(tr['audit']['policy']==p['strategy'] and tr['audit']['controller']==p['controller'],'Actual trace strategy/controller mismatch')
        cfg=tr['audit']['resolved_config'];require(cfg.get('information_mode','normal')=='normal' and cfg['feasibility_mode']=='checked' and cfg['mobility_return_scope']=='independent' and cfg['mobility_guard'],'Shared safety/observation contract failed')
        for k,v in p['overrides'].items():require(cfg.get(k)==v,'Resolved parameter differs: '+k)
        require(not need_maps or maps.exists(),'Missing requested belief snapshots')
        row=analyze_episode(z,tr,i,c,name,f);replay,check=archived_check(archive_sources,c,name,f)
        if check is not None:write(f/'replay_check.json',check)
        row.update(manifest_id=manifest['manifest_id'],replay_status=replay,resolved_config_sha256=digest(cfg),simulator_sha256=z['simulator_sha256'],physical_sha256=c['physical_sha256'],hidden_sha256=c['hidden_sha256'],sensor_seed=c['sensor_seed'],belief_maps_saved=need_maps)
        write(metric,row);return row,'reanalyzed' if cached else 'executed'
    start=time.monotonic()
    # Submit in case order, so outcomes across arms accrue on the same matched worlds.
    with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        fs={ex.submit(execute,i,n):(i,n) for i,n in tasks}
        for count,fut in enumerate(cf.as_completed(fs),1):
            i,n=fs[fut];key=f'{i:04}/{n}'
            try:
                row,how=fut.result();errors.pop(key,None)
                print(f'[{count}/{len(tasks)}] {i:04} {n} {how} safe={row["safe"]} terminal={row["terminal_mechanism"] or "goal"} t={row["time_s"]:.1f} work={row["work_j"]:.0f}J cross={row["distinct_mild_safe_crossing_no_reverse"]}',flush=True)
            except Exception as e:
                errors[key]=repr(e);print(f'ERROR {key}: {e}; inspect worker.log',flush=True)
            if count%10==0 or count==len(tasks):
                write(out/'errors.json',errors);write(out/'progress.json',dict(stage=a.stage,completed_in_request=count,requested=len(tasks),errors=len(errors),elapsed_wall_s=time.monotonic()-start))
    print('Generating aggregate reports from completed metrics...',flush=True)
    status=build(out);status.update(stage=a.stage,requested=len(tasks),errors=len(errors),elapsed_wall_s=time.monotonic()-start,requested_complete=all((folder(out,i,cases[i],n)/'metrics.json').exists() for i,n in tasks) and not any(f'{i:04}/{n}' in errors for i,n in tasks))
    write(out/'errors.json',errors);write(out/'status.json',status);print(json.dumps(status,indent=2),flush=True)
    if not status['requested_complete'] or not status['baseline_replay_ok'] or not status['evaluator_consistency_ok'] or not status['fairness_ok']:sys.exit(2)
if __name__=='__main__':main()
