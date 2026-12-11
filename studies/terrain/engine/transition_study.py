#!/usr/bin/env python3
"""OMR transition-aware mobility characterization. No navigation code is changed.
Offline development on archived traces, then frozen evaluation on fresh seeds.
Requires the unchanged OMR_Traction_Mobility_Study package for fresh simulation.
"""
import argparse, concurrent.futures as cf, csv, fcntl, hashlib, json, os, sys, zipfile
from pathlib import Path
from multiprocessing import get_context
for _env in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_env]='1'
import numpy as np
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
TERRAINS=('firm','mild','moderate','severe','ramp','abrupt','heterogeneous')
COMMANDS=('slow','mid','fast','step','turn')
OLD=tuple(range(31081000,31081006)); TRAIN=OLD[:4]; VAL=OLD[4:]
FRESH=tuple(range(34081000,34081006)); H=6
# Fixed engineering definitions; do not change after independent evaluation.
LOW=.25; STABLE_MIN=.30; STABLE_MAX=.85; DROP=.15; REL_DROP=.25; END_MAX=.65
FEATURES=('command','body_mean','body_recent','body_slope','wheel_mean','wheel_slope',
          'slip_mean','slip_recent','slip_slope','slip_ema','yaw_abs','pitch_abs','body_std','body_ratio')
MODELS=('current_only','trend_only','full_linear','full_interactions','hybrid')

def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def read(p):return json.loads(Path(p).read_text())
def locked(p,obj):
    if p.exists():check(read(p)==obj,'Frozen manifest differs: '+str(p)+'; use a new output directory')
    else:write(p,obj)
def table(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row));tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(tmp,p)
def key(q):return (int(q['seed']),q['terrain'],q['command'])
def expected(seeds):return {(s,t,c) for s in seeds for t in TERRAINS for c in COMMANDS}
def validate(records,seeds):
    ids=[key(q) for q in records];check(len(ids)==len(set(ids)) and set(ids)==expected(seeds),'Incomplete or duplicate trial bank')
    for q in records:
        rows=q['rows'];check(len(rows)>1 and all(b['t']>a['t'] for a,b in zip(rows,rows[1:])),f'Invalid time sequence {key(q)}')
    return sorted(records,key=key)
def load_archive(path):
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None,'Corrupt history archive');env=json.loads(z.read('environment.json'))
        records=[json.loads(z.read(n)) for n in z.namelist() if n.startswith('calibration/') and n.endswith('.json') and Path(n).name.split('_')[0].isdigit()]
    return validate(records,OLD),env

def valid(r):
    p=r['p'];c=r['previous'];ks=('v','v_wheel','slip','slip_ema','slip_age_s','yaw_rate','pitch','roll')
    return (all(k in p and np.isfinite(p[k]) for k in ks) and bool(p.get('slip_valid')) and 0<=p['slip_age_s']<=.21 and .4<=c[0]<=2.001 and abs(c[1])<=.10 and p['v_wheel']>=.4 and abs(p['yaw_rate'])<=.5 and max(abs(p['roll']),abs(p['pitch']))<=np.deg2rad(8))
def consistent(rows,cmd):
    return all(abs(r['previous'][0]-cmd)<=.05 and abs(r['previous'][1])<=.10 for r in rows) and all(.05<=b['t']-a['t']<=.16 for a,b in zip(rows,rows[1:]))
def features(hist):
    """Five observations, ending at decision time. No pose, terrain, seed or future."""
    if len(hist)!=5 or not all(valid(r) for r in hist):return None
    cmd=hist[-1]['previous'][0]
    if not consistent(hist,cmd):return None
    def a(k):return np.array([r['p'][k] for r in hist],float)
    v,w,s=a('v'),a('v_wheel'),a('slip');dt=hist[-1]['t']-hist[0]['t'];slope=lambda x:float((x[-2:].mean()-x[:2].mean())/dt)
    return np.array([cmd,v.mean(),v[-2:].mean(),slope(v),w.mean(),slope(w),s.mean(),s[-2:].mean(),slope(s),a('slip_ema').mean(),np.abs(a('yaw_rate')).mean(),np.abs(a('pitch')).mean(),v.std(),v.mean()/cmd])
def label(x,future):
    """Future-only target, with history for reference. Independent of terrain truth.
    Loss: sustained <=.25 m/s, OR material decline ending at <=.65 m/s.
    Stable slow: adequate and sustained slow progress, not a loss.
    Other non-loss windows are not asserted safe.
    """
    v=np.asarray(future,float);now=float(x[2]);end=float(v[-3:].mean())
    low=bool(end<=LOW and np.count_nonzero(v<=LOW)>=3)
    decline=bool(now-end>=max(DROP,REL_DROP*max(now,0)) and end<=END_MAX and np.count_nonzero(v<=now-DROP)>=3)
    if low or decline:return 'loss'
    if STABLE_MIN<=now<=STABLE_MAX and STABLE_MIN<=end<=STABLE_MAX and abs(end-now)<=.12 and np.min(v)>=LOW:return 'stable_slow'
    if now>STABLE_MAX and end>STABLE_MAX and abs(end-now)<=.20:return 'stable_fast'
    return 'other'
def extract(q):
    rows=q['rows'];out=[];counts=dict(eligible_history=0,command_changed=0,censored=0,invalid_future=0,labeled=0)
    for i in range(4,len(rows)):
        x=features(rows[i-4:i+1]);
        if x is None:continue
        counts['eligible_history']+=1;future=rows[i+1:i+1+H];cmd=x[0]
        if not consistent(rows[i:i+1]+future,cmd):counts['command_changed']+=1;continue
        if len(future)!=H:
            counts['censored']+=1;continue
        if any(not np.isfinite(r['p']['v']) for r in future):counts['invalid_future']+=1;continue
        v=[r['p']['v'] for r in future];y=label(x,v);counts['labeled']+=1
        out.append(dict(seed=q['seed'],terrain=q['terrain'],command=q['command'],t=rows[i]['t'],x=x.tolist(),state=y,y=int(y=='loss'),onset=int(y=='loss' and x[2]>=STABLE_MIN),future_end=float(np.mean(v[-3:]))))
    return out,dict(seed=q['seed'],terrain=q['terrain'],command=q['command'],terminal=q['terminal'],**counts)
def collect(records):
    samples=[];coverage=[]
    for q in records:
        x,c=extract(q);samples.extend(x);coverage.append(c)
    return samples,coverage

def design(x,name):
    X=np.atleast_2d(np.asarray(x,float));cmd,mean,recent,slope,w,ws,sm,sr,ss,ema,yaw,pitch,std,ratio=X.T
    if name=='current_only':return np.column_stack([cmd,recent,ratio,sm])
    if name=='trend_only':return np.column_stack([recent,recent+.6*slope,slope,ss])
    if name=='full_linear':return X
    if name=='full_interactions':return np.column_stack([X,recent+.6*slope,recent*sr,cmd*sr,ratio*slope,sr*ss,np.maximum(-slope,0),np.maximum(ss,0)])
    raise ValueError(name)
def fit(X,y):
    X=np.asarray(X);y=np.asarray(y,float);check(len(np.unique(y))==2,'Need both target classes');mu=X.mean(0);sd=np.maximum(X.std(0),1e-6);Z=(X-mu)/sd
    def fun(w):
        a=Z@w[:-1]+w[-1];p=1/(1+np.exp(-np.clip(a,-35,35)))
        return np.mean(np.logaddexp(0,a)-y*a)+.005*np.dot(w[:-1],w[:-1]),np.r_[Z.T@(p-y)/len(y)+.01*w[:-1],np.mean(p-y)]
    r=minimize(fun,np.zeros(Z.shape[1]+1),jac=True,method='L-BFGS-B');check(r.success,r.message)
    return dict(mean=mu.tolist(),scale=sd.tolist(),coef=r.x[:-1].tolist(),intercept=float(r.x[-1]))
def pred(m,X):
    z=(X-np.asarray(m['mean']))/np.asarray(m['scale']);return 1/(1+np.exp(-np.clip(z@np.asarray(m['coef'])+m['intercept'],-35,35)))
def probabilities(bundle,X,name):
    if name=='persistence':return (X[:,2]<=LOW).astype(float)
    if name=='hybrid':
        # Blend learned dynamics and current-state estimates based only on observed trends.
        w=np.clip(np.maximum(np.maximum(-X[:,3],0)/.5,np.maximum(X[:,8],0)/.5),0,1)
        return w*probabilities(bundle,X,'full_interactions')+(1-w)*probabilities(bundle,X,'current_only')
    return pred(bundle['models'][name],design(X,name))
def arrays(rows):return np.array([r['x'] for r in rows]),np.array([r['y'] for r in rows],bool),np.array([r['state'] for r in rows]),np.array([r['onset'] for r in rows],bool)
def mean(a):return float(np.mean(a)) if len(a) else None
def metrics(rows,p,threshold):
    X,y,state,onset=arrays(rows);hit=p>=threshold;slow=state=='stable_slow'
    return dict(n=len(y),loss_windows=int(y.sum()),stable_slow_windows=int(slow.sum()),onset_windows=int(onset.sum()),recall=mean(hit[y]),onset_recall=mean(hit[onset]),stable_slow_fpr=mean(hit[slow]),fpr=mean(hit[~y]),precision=mean(y[hit]),brier=mean((p-y)**2),alarms=int(hit.sum()))
def choose(rows,p):
    options=[(float(t),metrics(rows,p,t)) for t in np.linspace(.05,.95,37)]
    feasible=[(t,m) for t,m in options if m['stable_slow_fpr'] is not None and m['stable_slow_fpr']<=.10 and m['fpr']<=.15]
    if feasible:return max(feasible,key=lambda a:(a[1]['onset_recall'] or 0,a[1]['recall'] or 0,-a[1]['stable_slow_fpr'],a[0]))[0]
    return .95

def develop(records,root):
    rows,cov=collect(records);tr=[x for x in rows if x['seed'] in TRAIN];va=[x for x in rows if x['seed'] in VAL];X,y,*_=arrays(tr);V,*_=arrays(va)
    bundle=dict(features=list(FEATURES),horizon_s=.6,labels=dict(low=LOW,stable_min=STABLE_MIN,stable_max=STABLE_MAX,drop=DROP,relative_drop=REL_DROP,end_max=END_MAX),models={},thresholds={'persistence':.5},train_seeds=list(TRAIN),validation_seeds=list(VAL))
    for n in MODELS[:-1]:bundle['models'][n]=fit(design(X,n),y)
    report=[]
    for n in ('persistence',*MODELS):
        p=probabilities(bundle,V,n);t=.5 if n=='persistence' else choose(va,p);bundle['thresholds'][n]=t;report.append(dict(model=n,threshold=t,**metrics(va,p,t)))
    # Freeze candidate on development validation only. Current/trend remain controls.
    candidates=[q for q in report if q['model'] in ('full_linear','full_interactions','hybrid')]
    admissible=[q for q in candidates if qualifies_absolute(q)]
    best=min(admissible or candidates,key=lambda q:(q['brier'],-(q['onset_recall'] or 0),q['model']))
    bundle['selected']=best['model'];bundle['development_absolute_gate']=bool(admissible);bundle['validation_metrics']=report
    locked(root/'frozen_model.json',bundle);table(root/'development_metrics.csv',report);table(root/'development_coverage.csv',cov)
    print('Development winner:',best['model'],'absolute gate:',bool(admissible),'validation:',best,flush=True);return bundle

def qualifies_absolute(m):
    return (m['loss_windows']>=30 and m['stable_slow_windows']>=30 and m['onset_windows']>=20 and m['recall'] is not None and m['recall']>=.65 and m['onset_recall']>=.30 and m['stable_slow_fpr']<=.10 and m['fpr']<=.15)
def fresh_run(study,env,root,jobs):
    sys.path.insert(0,str(study));from focused_study import source_contract
    from traction_calibration import trial
    r,_,runtime=source_contract();check(r['source_hashes']==env['native_sources'] and runtime==env['runtime'],'Native runtime does not match archived calibration')
    for n in ('traction_calibration.py','traction_model.py'):
        check(sha(study/n)==env['package_sources'][n],f'Calibration code mismatch: {n}')
    out=root/'fresh';out.mkdir(exist_ok=True);locked(root/'fresh_manifest.json',dict(seeds=list(FRESH),native_sources=r['source_hashes'],runtime=runtime,calibration_sha=sha(study/'traction_calibration.py'),model_sha=sha(root/'frozen_model.json')))
    results=[];tasks={};plan=sorted(expected(FRESH))
    with cf.ProcessPoolExecutor(max_workers=jobs,mp_context=get_context('spawn')) as pool:
        for s,t,c in plan:
            p=out/f'{s}_{t}_{c}.json'
            if p.exists():
                q=read(p);check(key(q)==(s,t,c),'Cached trial key mismatch');results.append(q)
            else:tasks[pool.submit(trial,(r['old_root'],r['new_root'],s,t,c))]=p
        for f in cf.as_completed(tasks):
            q=f.result();write(tasks[f],q);results.append(q);print(f'fresh {len(results)}/{len(plan)} {key(q)}',flush=True)
    return validate(results,FRESH)

def evaluate(records,bundle,root):
    rows,cov=collect(records);X,*_=arrays(rows);names=('persistence',*MODELS);preds={n:probabilities(bundle,X,n) for n in names};thresholds=bundle['thresholds'];winner=bundle['selected'];out=[]
    groups=[('all','ALL',np.ones(len(rows),bool))]+[(field,str(k),np.array([r[field]==k for r in rows])) for field,keys in [('terrain',TERRAINS),('command',COMMANDS),('seed',FRESH)] for k in keys]
    for field,k,mask in groups:
        sub=[r for r,m in zip(rows,mask) if m]
        if not sub:continue
        for n in names:out.append(dict(group=field,value=k,model=n,threshold=thresholds[n],**metrics(sub,preds[n][mask],thresholds[n])))
    allm={q['model']:q for q in out if q['group']=='all'};m=allm[winner];controls=[allm[n] for n in ('persistence','current_only','trend_only')]
    # Seed-block bootstrap for descriptive uncertainty, no window-independence assumption.
    seed=np.array([r['seed'] for r in rows]);Y=np.array([r['y'] for r in rows]);ref=min(controls,key=lambda q:q['brier'])['model'];delta=(preds[winner]-Y)**2-(preds[ref]-Y)**2
    blocks=[delta[seed==s] for s in FRESH];rng=np.random.default_rng(34081999);boot=[float(np.mean(np.concatenate([blocks[i] for i in ix]))) for ix in rng.integers(0,len(blocks),size=(2000,len(blocks)))];ci=np.quantile(boot,[.025,.975]).tolist()
    # A useful predictor should add value beyond current-state/trend controls.
    gate=dict(absolute=qualifies_absolute(m),brier_vs_all_controls=bool(m['brier']<=min(q['brier'] for q in controls)),onset_gain_vs_persistence=bool(m['onset_recall'] is not None and m['onset_recall']>(allm['persistence']['onset_recall'] or 0)),development_absolute=bool(bundle['development_absolute_gate']))
    result=dict(passed=all(gate.values()),checks=gate,winner=winner,metrics=m,controls=controls,delta_brier_vs_best_test_control=float(delta.mean()),descriptive_seed_bootstrap_95=ci,comparison_control=ref,notes='Fresh seed blocks; identical terrain treatment geometry. Window overlap; bootstrap descriptive with six seeds. No safety or navigation qualification.')
    table(root/'fresh_metrics.csv',out);table(root/'fresh_coverage.csv',cov)
    # Prediction accuracy is conditional on a valid future window. Timing instead
    # uses every causal forecast, including windows later censored or changed.
    alarms=[];predrows=[];by={};operational=[]
    for i,r in enumerate(rows):
        p=float(preds[winner][i]);k=(r['seed'],r['terrain'],r['command']);by.setdefault(k,[]).append((r,p));predrows.append({**{k:v for k,v in r.items() if k!='x'},'probability':p,'alarm':int(p>=thresholds[winner])})
    for q in records:
        a=by.get(key(q),[]);contact=next((r['t'] for r in q['rows'] if r['soft_truth']>.15),None);critical=next((r['post_t'] for r in q['rows'] if r['post_soft_truth']>.85),None)
        causal=[]
        for i in range(4,len(q['rows'])):
            feat=features(q['rows'][i-4:i+1]);t=q['rows'][i]['t']
            if feat is not None:causal.append((t,feat))
        if causal:
            probs=probabilities(bundle,np.array([x for t,x in causal]),winner)
            operational.extend(dict(seed=q['seed'],terrain=q['terrain'],command=q['command'],t=t,probability=float(p),alarm=int(p>=thresholds[winner]),body_speed=float(x[2])) for (t,x),p in zip(causal,probs))
            hit=[t for (t,x),p in zip(causal,probs) if p>=thresholds[winner]]
        else:hit=[]
        post=[t for t in hit if contact is not None and t>=contact];first=min(post) if post else None
        alarms.append(dict(seed=q['seed'],terrain=q['terrain'],command=q['command'],contact_s=contact,critical_s=critical,first_alarm_s=min(hit) if hit else None,first_post_contact_alarm_s=first,lead_s=critical-first if critical is not None and first is not None else None,precontact_alarm_windows=sum(contact is None or t<contact for t in hit),stable_slow_alarm_windows=sum(r['state']=='stable_slow' and p>=thresholds[winner] for r,p in a),distance_m=q['distance_m'],work_j=q['work_j'],work_per_m=q['work_j']/q['distance_m'] if q['distance_m']>0 else None,terminal=q['terminal']))
    table(root/'fresh_forecasts.csv',predrows);table(root/'causal_forecasts.csv',operational);table(root/'fresh_latency.csv',alarms);locked(root/'qualification.json',result);print('Independent qualification:',json.dumps(result,indent=2),flush=True)

def pack(root,target):
    target=Path(target).expanduser().resolve();check(root not in target.parents and target!=root,'ZIP outside output directory');target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and not p.name.endswith('.tmp') and p.name!='campaign.lock':z.write(p,p.relative_to(root))
    os.replace(tmp,target);print('Packed',target,flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['plan','develop','fresh','auto','pack'],default='auto');p.add_argument('--history',type=Path);p.add_argument('--study',type=Path,default=HERE);p.add_argument('--out',type=Path,required=True);p.add_argument('--jobs',type=int,default=2);p.add_argument('--zip');a=p.parse_args();root=a.out.expanduser().resolve();study=a.study.expanduser().resolve();check(1<=a.jobs<=8,'jobs 1..8');check(root!=study and root not in study.parents and study not in root.parents,'Use separate output directory')
    if a.stage=='plan':print(json.dumps(dict(reused_trials=210,development_train=140,development_validation=70,fresh_trials=210,fresh_seeds=FRESH,models=MODELS,primary_horizon_s=.6),indent=2));return
    if a.stage=='pack':check(a.zip,'--zip required');pack(root,a.zip);return
    check(a.history and a.history.is_file(),'--history must point to previous OMR_Traction_Mobility_Results.zip');check(root not in a.history.resolve().parents,'History outside output directory');root.mkdir(parents=True,exist_ok=True)
    with (root/'campaign.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            records,env=load_archive(a.history);locked(root/'protocol.json',dict(code_sha=sha(__file__),history_sha=sha(a.history),train=list(TRAIN),validation=list(VAL),fresh=list(FRESH),horizon=H,features=list(FEATURES)))
            if a.stage in ('develop','auto') and not (root/'frozen_model.json').exists():bundle=develop(records,root)
            if a.stage=='develop':return
            bundle=read(root/'frozen_model.json');check(bundle['train_seeds']==list(TRAIN) and bundle['validation_seeds']==list(VAL),'Wrong frozen model split');check(study.is_dir(),'Previous mobility study package missing; specify --study');fresh=fresh_run(study,env,root,a.jobs);evaluate(fresh,bundle,root)
        finally:
            if a.zip:pack(root,a.zip)
if __name__=='__main__':main()
