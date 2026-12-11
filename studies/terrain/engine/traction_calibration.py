"""Open-loop controlled wheel-contact characterization on the exact shared simulator.
Terrain truth is used solely to construct experimental treatments and score traces."""
import argparse,concurrent.futures as cf,copy,json,sys,subprocess,os
from pathlib import Path
import numpy as np
from traction_model import examples,fit,predict,metrics
from run_study import read,write,csvout,require,sha
HERE=Path(__file__).resolve().parent
TREATMENTS={'firm':(0.,0.,0.),'mild':(.30,.30,.30),'moderate':(.60,.60,.60),'severe':(.90,.90,.90),'ramp':(0.,.40,.92),'abrupt':(0.,.92,.92),'heterogeneous':(0.,.35,.92)}
COMMANDS=('slow','mid','fast','step','turn')
SEEDS=range(31081000,31081006)
def command(name,t):
    if t<.5:return 0.,0.
    if name=='slow':return .8,0.
    if name=='mid':return 1.2,0.
    if name=='fast':return 2.,0.
    if name=='step':return (1.2 if t<3 else 2. if t<6 else .8 if t<9 else 1.2),0.
    return (1.2,0.) if t<3 or t>=6 else (1.2,.65)
def world(name,seed):
    from omr.terrain import Terrain
    n=161;res=.5;x,y=np.meshgrid(np.arange(n)*res-40,np.arange(n)*res-40);a,b,c=TREATMENTS[name];d=x+10
    if name=='ramp':soft=np.interp(d,[0,3,6,8,12],[a,a,b,c,c])
    elif name=='abrupt':soft=np.where(d<4,a,c)
    elif name=='heterogeneous':soft=np.where(d<3,a,np.where(d<7,b,np.where(d<10,c,b)))
    else:soft=np.full_like(x,a,dtype=float)
    # Small repeatable height variations; all remain flat enough for the motion gate.
    rng=np.random.default_rng(seed);phase=rng.uniform(0,6.28);H=.008*np.sin(.8*x+phase)*np.cos(.7*y+phase);H-=H.min()
    return Terrain(name,seed,n,res,H.astype('float32'),soft.astype('float32'),np.zeros_like(x,bool),np.zeros_like(x,bool),(-10.,0.,0.),(20.,0.),{})
def trial(args):
    old,new,seed,terrain,cmdname=args;sys.path.insert(0,old)
    from omr import sim,configuration
    from study_runtime import load_wheel_physics
    load_wheel_physics(sim, old, new)
    w=world(terrain,seed);s=sim.OffroadSim(w,seed=seed+17,with_texture=False,terrain_contact_mode='wheels',energy_model=configuration.load().get('energy_model'))
    rows=[];previous=(0.,0.);s.set_cmd(*previous);dist=0.
    try:
        while s.time<16.-1e-8:
            t=float(s.time);pose=s.state();p=s.proprio();p={k:v.item() if isinstance(v,np.generic) else v for k,v in p.items()};cmd=command(cmdname,t);before=np.asarray(pose[:2]);s.set_cmd(*cmd);failure=s.step();after=np.asarray(s.state()[:2]);dist+=float(np.linalg.norm(after-before))
            rows.append(dict(t=t,post_t=float(s.time),p=p,previous=list(previous),applied=list(cmd),x=float(pose[0]),y=float(pose[1]),soft_truth=float(w.soft_at(*pose[:2])),post_soft_truth=float(w.soft_at(*after)),critical_ticks=int(s.violations),failure=failure));previous=cmd
            if failure:break
        return dict(seed=seed,terrain=terrain,command=cmdname,rows=rows,work_j=float(s.work.summary(dist,s.mass)['positive_work_j']),distance_m=dist,terminal=failure)
    finally:s.close()
def calibrate(root,r,jobs):
    out=root/'calibration';out.mkdir(parents=True,exist_ok=True);plan=[(r['old_root'],r['new_root'],s,t,c) for s in SEEDS for t in TREATMENTS for c in COMMANDS];records=[]
    # Process isolation: PyBullet uses a single default connection per process.
    from multiprocessing import get_context
    with cf.ProcessPoolExecutor(max_workers=jobs,mp_context=get_context('spawn')) as pool:
        futures={}
        for a in plan:
            path=out/f'{a[2]}_{a[3]}_{a[4]}.json'
            if path.exists():records.append(read(path))
            else:futures[pool.submit(trial,a)]=path
        for f in cf.as_completed(futures):
            q=f.result();write(futures[f],q);records.append(q);print(f'calibration {len(records)}/{len(plan)} {q["terrain"]} {q["command"]}',flush=True)
    records.sort(key=lambda q:(q['seed'],q['terrain'],q['command']));samples=[];character=[]
    for q in records:
        ex=examples(q['rows']);group='train' if q['seed']<31081003 else 'validation' if q['seed']==31081003 else 'test'
        samples.extend(dict(seed=q['seed'],terrain=q['terrain'],command=q['command'],split=group,**e) for e in ex)
        eligible=[e for e in ex];character.append(dict(seed=q['seed'],terrain=q['terrain'],command=q['command'],split=group,n_windows=len(ex),low_progress_fraction=float(np.mean([e['y'] for e in ex])) if ex else None,mean_body_ratio=float(np.mean([e['x'][1] for e in ex])) if ex else None,mean_slip=float(np.mean([e['x'][3] for e in ex])) if ex else None,distance_m=q['distance_m'],work_j=q['work_j'],terminal=q['terminal']))
    csvout(out/'characterization.csv',character);train=[x for x in samples if x['split']=='train'];val=[x for x in samples if x['split']=='validation'];test=[x for x in samples if x['split']=='test'];require(all(len({x['y'] for x in a})==2 for a in (train,val,test)),'Insufficient calibration label diversity')
    model=fit([x['x'] for x in train],[x['y'] for x in train]);simple=fit([[x['x'][1]] for x in train],[x['y'] for x in train]);simple['features']=['body_ratio'];write(out/'current_progress_baseline.json',simple);vp=[predict(model,x['x']) for x in val];vy=[x['y'] for x in val];options=[(float(t),metrics(vy,vp,t)) for t in np.arange(.10,.951,.05)];eligible=[(t,m) for t,m in options if m['fpr']<=.10];threshold=max(eligible,key=lambda z:(z[1]['recall'],-z[1]['fpr'],z[0]))[0] if eligible else .95
    model['threshold']=threshold;model['uncertain_low']=max(.1,threshold-.25);model['uncertain_high']=threshold;model['penalty_s']=12.;model['probe_speed']=.8
    evaluations=[];latency=[]
    for split,items in [('validation',val),('test',test)]:
        for terrain in ['ALL',*TREATMENTS]:
            a=[x for x in items if terrain=='ALL' or x['terrain']==terrain]
            if not a:continue
            y=[x['y'] for x in a];p=[predict(model,x['x']) for x in a];m=metrics(y,p,threshold);b=metrics(y,[x['persistence'] for x in a],.5);simple_m=metrics(y,[predict(simple,[x['x'][1]]) for x in a],.5);onset=[i for i,x in enumerate(a) if x['x'][1]>=.5 and x['y']];evaluations.append(dict(split=split,terrain=terrain,**m,persistence_brier=b['brier'],persistence_recall=b['recall'],persistence_fpr=b['fpr'],calibrated_current_progress_brier=simple_m['brier'],onset_windows=len(onset),onset_recall=float(np.mean([p[i]>=threshold for i in onset])) if onset else None))
    for q in records:
        if q['seed']<31081004:continue
        # Associate detections with actual contact, not unrelated startup alarms.
        ex=examples(q['rows']);contact=next((z['t'] for z in q['rows'] if z['soft_truth']>.15),None);critical=next((z['post_t'] for z in q['rows'] if z['post_soft_truth']>.85),None)
        alarm=next((e['t'] for e in ex if contact is not None and e['t']>=contact and predict(model,e['x'])>=threshold),None);before=sum(predict(model,e['x'])>=threshold for e in ex if contact is None or e['t']<contact)
        latency.append(dict(seed=q['seed'],terrain=q['terrain'],command=q['command'],contact_s=contact,critical_s=critical,first_post_contact_alarm_s=alarm,lead_s=None if critical is None or alarm is None else critical-alarm,pre_contact_alarm_windows=before))
    command_eval=[]
    for split,items in [('validation',val),('test',test)]:
        for cmdname in COMMANDS:
            a=[x for x in items if x['command']==cmdname]
            if a:command_eval.append(dict(split=split,command=cmdname,**metrics([x['y'] for x in a],[predict(model,x['x']) for x in a],threshold)))
    csvout(out/'command_metrics.csv',command_eval);csvout(out/'prediction_metrics.csv',evaluations);csvout(out/'contact_latency.csv',latency);m=next(z for z in evaluations if z['split']=='test' and z['terrain']=='ALL');passed=bool(eligible and m['recall']>=.65 and m['fpr']<=.15 and m['brier']<=m['persistence_brier'] and m['brier']<=m['calibrated_current_progress_brier'] and m['onset_windows']>=10 and m['onset_recall']>=.25);write(out/'model.json',model);write(out/'calibration_gate.json',dict(passed=passed,threshold=threshold,test=m,reason='Held-out recall >= .65, FPR <= .15, Brier <= both binary persistence and calibrated current-progress baseline; >=10 onset windows with >=.25 recall; diagnostic engineering gate, not field safety evidence.',counts=dict(train=len(train),validation=len(val),test=len(test)),model_sha=sha(out/'model.json')));print('Calibration gate:',passed,m,flush=True);return model,passed
