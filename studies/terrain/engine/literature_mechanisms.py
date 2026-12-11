#!/usr/bin/env python3
"""Frozen OMR/Nav2 and five explicitly reduced paper-inspired mechanism baselines.
This is NOT a native-paper replication benchmark. No claims of exact reproduction.
"""
import argparse,copy,fcntl,os,sys,subprocess,itertools,json,zipfile
from pathlib import Path
import benchmark as b
from adapted_policies import PROFILES,METHODS,COLLECTOR,fit_model
from run_study import read,write,require,csvout,sha,new_cases
from run_campaign import make_design,write_manifest,digest
from focused_study import locked
from report_campaign import folder
from benchmark_metrics import normalize,audit_pair,summary
HERE=Path(__file__).resolve().parent
TRAIN_SEED=20081000;TEST_SEED=21081000

def fresh(r,seed,worlds,excluded):
    cases=new_cases(r,seed,worlds)
    require(not {c['seed'] for c in cases}&set(excluded['seeds']),'Seen seed overlap')
    require(not {c['physical_sha256'] for c in cases}&set(excluded['physical_sha256']),'Seen terrain overlap')
    return cases

def prepare(out,r,env,cases,names,model=None):
    d=make_design(r,cases,'OMR, actual terrain-aware Nav2, reduced literature mechanism baselines')
    profiles={n:(COLLECTOR if n=='collector' else PROFILES[n]) for n in names if n=='collector' or n in PROFILES}
    m=dict(family='literature_mechanisms_v1',maps=False,profiles={n:b.NATIVE[n] for n in names if n in b.NATIVE},nav_profiles={n:b.BANK[n] for n in names if n in b.BANK},adapted_profiles=profiles,model_sha=sha(model) if model else None,methods=names,environment=digest(env))
    write_manifest(out,d,m)
    for n,p in profiles.items():locked(out/'profiles'/f'{n}.json',p)
    for n,p in m['nav_profiles'].items():
        locked(out/'profiles'/f'{n}.json',p);b.dump_params(p,out/'profiles'/f'{n}.yaml')
    return d,m

def adapted_task(out,d,m,i,n,model=None):
    c=d['cases'][i];f=folder(out,i,c,n);f.mkdir(parents=True,exist_ok=True);target=f/'result.json';trace=f/'trace.json';casefile=f/'case.json';locked(casefile,c)
    profile=out/'profiles'/f'{n}.json'
    require((sha(model) if model else None)==m['model_sha'],'Model identity drift')
    if not (target.exists() and trace.exists()):
        # No retry of completed failed navigation outcomes.
        for q in (target,trace,f/'training_samples.json'):
            if q.exists():q.unlink()
        cmd=[d['python'],str(HERE/'adapted_episode.py'),'--case-file',str(casefile),'--result',str(target),'--old-root',d['old_root'],'--new-root',d['new_root'],'--profile',str(profile)]
        if model:cmd+=['--model',str(model)]
        env={**os.environ,'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
        with (f/'worker.log').open('w') as w:subprocess.run(cmd,cwd=d['old_root'],env=env,stdout=w,stderr=subprocess.STDOUT,check=True,timeout=1200)
    z=read(target);require(z['case']==c and z['profile']==m['adapted_profiles'][n] and z['model_sha']==m['model_sha'],'Cached policy/model identity mismatch')
    require(z['physics_sha256']==d['source_hashes']['new:omr/sim.py'],'Simulator mismatch')
    require(z['policy_stats']['rollouts']>0,'No policy rollout executed')
    if n=='collector':require((f/'training_samples.json').exists(),'Missing measured training samples')
    tr=read(trace)
    row=normalize(tr,z,c,n,case_index=i,source=digest(dict(profile=z['profile'],model_sha=z['model_sha'])),simulation_sha=z['physics_sha256'])
    require(row['safe']==z['safe'],'Evaluator discrepancy');row.update(policy_stats=z['policy_stats'],implementation='reduced_literature_mechanism' if n!='collector' else 'training_collector')
    locked(f/'common_metrics.json',row)
    if not row['safe']:
        ds=tr['log']['diagnostics'];first=row['first_critical'];context=ds[-50:]
        if first is not None:context=[q for q in ds if abs(q['post_t']-first['t'])<=1.5]+context
        locked(f/'failure_context.json',dict(terminal=row['terminal_mechanism'],first_critical=first,policy_stats=z['policy_stats'],ticks=context))
    return row

def training(root,r,env,exclude):
    out=root/'training';cases=fresh(r,TRAIN_SEED,2,exclude);d,m=prepare(out,r,env,cases,['collector']);samples=[];files=[];rows=[]
    for i,c in enumerate(cases):
        row=adapted_task(out,d,m,i,'collector');rows.append(row);f=folder(out,i,c,'collector')/'training_samples.json';q=read(f);samples.extend(q);files.append(dict(case=c['id'],seed=c['seed'],sample_count=len(q),sha256=sha(f)))
        print(f'Training collection {i+1}/{len(cases)} samples={len(q)} cumulative={len(samples)}',flush=True)
    csvout(out/'collection_metrics.csv',rows);path=out/'model.json'
    if path.exists():
        model=read(path);require(model['provenance']==files and model['training_design']==d['id'] and model['training_manifest']==m['manifest_id'],'Training provenance changed')
    else:
        model=fit_model(samples);model['provenance']=files;model['training_design']=d['id'];model['training_manifest']=m['manifest_id']
    require(model['soft_samples']>=20 and model['firm_samples']>=20,'Insufficient soft/firm observation coverage. No scored test will be run. Inspect training collection.')
    path=out/'model.json';locked(path,model);write(out/'coverage.json',{k:v for k,v in model.items() if k not in ('dist','coeff','provenance')});return path,cases

def bank(out,d,m,indices,domain,model):
    rows=[];names=m['methods'];total=len(indices)*len(names)
    for i in indices:
        rr=[]
        for n in names:
            row=adapted_task(out,d,m,i,n,model) if n in PROFILES else b.task(out,d,m,i,n,domain)
            rr.append(row);rows.append(row);print(f'[{len(rows)}/{total}] {i:04} {n} safe={row["safe"]} reason={row["terminal_mechanism"]}',flush=True)
        for q in rr[1:]:
            audit=audit_pair(rr[0],q)
            if not all(v for k,v in audit.items() if k not in ('case_id','reference','candidate')):
                write(out/'fairness_failure.json',audit);raise RuntimeError(repr(audit))
    return b.report(out,rows,names,total)

def packaging(root,target):
    b.pack(root,target)
    # Include compact policy/trajectory evidence for each failure; do not include all full traces.
    with zipfile.ZipFile(target,'a',zipfile.ZIP_DEFLATED) as z:
        for p in root.glob('*/cases/*/*/common_metrics.json'):
            q=read(p)
            if not q['safe']:
                z.write(p,p.relative_to(root));f=p.parent/'failure_context.json'
                if f.exists():z.write(f,f.relative_to(root))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['doctor','train','pilot','seen','full','pack'],default='pilot');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--worlds',type=int,default=25);ap.add_argument('--domain',type=int,default=99);ap.add_argument('--zip');a=ap.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=True)
    if a.stage=='pack':require(a.zip,'--zip required');packaging(root,a.zip);return
    if a.stage in ('seen','full'):require((root/'pilot_pass.json').exists(),'Run --stage pilot and inspect results before the large comparison.')
    with (root/'campaign.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);r,env=b.doctor(root)
        if a.stage=='doctor':print('Environment check passed; live physics and ROS still required.');return
        exclude=read(HERE/'protocols/excluded_worlds.json');seen=read(HERE/'protocols/seen_cases.json');model,traincases=training(root,r,env,exclude)
        if a.stage=='train':return
        names=list(b.NATIVE)+list(b.BANK)+list(PROFILES)
        dev=root/'seen_development';d,m=prepare(dev,r,env,seen['development'],names,model);b.probe(root,dev,a.domain)
        inds=[next(i for i,c in enumerate(d['cases']) if c['label']==label) for label in ('nominal:visible','large_patch:visible')]
        marker=root/'pilot_pass.json'
        if not marker.exists():
            scores=bank(dev,d,m,inds,a.domain,model)
            locked(marker,dict(passed=True,manifest=m['manifest_id'],cases=inds,meaning='Integration checks passed; navigation failures retained.'))
        require(read(marker)['manifest']==m['manifest_id'],'Pilot manifest mismatch')
        if a.stage=='pilot':
            if a.zip:packaging(root,a.zip)
            return
        scores=bank(dev,d,m,list(range(len(d['cases']))),a.domain,model)
        loss=lambda n:(scores[n]['balanced_loss'] if scores[n]['balanced_loss'] is not None else float('inf'),n)
        chosen=[min([n for n,p in b.BANK.items() if p['frontend']==f],key=loss) for f in ('independent','shared')]
        chosen += [min([n for n,p in PROFILES.items() if p['method']==method],key=loss) for method in METHODS]
        frozen=dict(chosen=chosen,development_manifest=m['manifest_id'],development_summary_sha256=sha(dev/'summary.csv'),model_sha=sha(model),selection_rule='Prior balanced loss on seen development only; no OMR retuning',implementation='Mechanism baselines, not full native paper systems')
        locked(root/'frozen_methods.json',frozen);names=list(b.NATIVE)+chosen
        out=root/'seen_calibration';d,m=prepare(out,r,env,seen['calibration'],names,model);bank(out,d,m,list(range(len(d['cases']))),a.domain,model)
        if a.stage=='full':
            require(1<=a.worlds<=100,'Invalid world count');prior=copy.deepcopy(exclude);prior['seeds']+=list(range(18081000,18081100))+[c['seed'] for c in traincases];prior['physical_sha256'] += [c['physical_sha256'] for c in traincases+seen['development']+seen['calibration']]
            cases=fresh(r,TEST_SEED,a.worlds,prior);out=root/'unseen';d,m=prepare(out,r,env,cases,names,model);bank(out,d,m,list(range(len(cases))),a.domain,model)
        if a.zip:packaging(root,a.zip)
if __name__=='__main__':main()
