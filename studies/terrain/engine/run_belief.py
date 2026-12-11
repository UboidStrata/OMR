#!/usr/bin/env python3
"""Six-arm matched development study using the exact saved guard-pilot design."""
import argparse, concurrent.futures as cf, json, os, subprocess, sys, statistics as st
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from run_study import read,write,sha,require,csvout,validate_reference,row_from,refcode
from selective import PROFILES
from crossings import crossing_metrics,MILD
from belief_visuals import verify,render as render_belief
HERE=Path(__file__).resolve().parent
NAMES=['compact','compact_prior','compact_local','guard_balanced','guard_balanced_prior','guard_balanced_local']
PARENT={n:('guard_balanced' if n.startswith('guard_balanced') else 'compact') for n in NAMES}

def folder(out,i,c,name):return out/'cases'/f'{i:04}_{c["label"].replace(":","_")}'/name

def extra_metrics(tr,c,safe):
    """Evaluator only: distinct mild patches (including heterogeneous cases), and initial plan geometry."""
    soft=np.asarray(tr['terrain']['soft'],float);haz=np.asarray(tr['terrain']['hazard'],bool)
    ids,n=label(soft>=.15,structure=np.ones((3,3),int));m=np.zeros_like(soft,bool)
    for k in range(1,n+1):
        mask=ids==k
        # A mild rim of a dangerous patch is not a separate benign crossing.
        if soft[mask].max()<=.50 and soft[mask].max()>=.30 and not haz[mask].any():m|=mask
    out=dict(distinct_mild_patch_present=bool(m.any()),distinct_mild_full_crossing=False,distinct_mild_crossing_no_reverse=False,distinct_mild_safe_crossing_no_reverse=False,initial_plan_mild_core_contact=False,initial_plan_mild_core_length_m=0.,approach_plan_mild_core_contact=False,approach_plan_mild_core_length_m=0.,approach_time_s=None,first_mild_crossing_lateral_max_m=None)
    if not m.any():return out
    terrain={**tr['terrain'],'soft':np.where(m,soft,0).tolist()}
    metrics=crossing_metrics({**tr,'terrain':terrain},'ladder:mild_narrow',safe)
    out.update(distinct_mild_full_crossing=metrics['mild_complete_crossing'],distinct_mild_crossing_no_reverse=metrics['mild_crossing_no_reverse'],distinct_mild_safe_crossing_no_reverse=metrics['mild_safe_crossing_no_reverse'])
    res=float(terrain['res']);half=(soft.shape[0]-1)*res/2
    plans=[p for p in tr['plans'] if p['path']]
    log=tr['log'];xy=np.c_[log['x'],log['y']];t=np.asarray(log['t']);start=np.asarray(terrain['start'][:2]);goal=np.asarray(terrain['goal'][:2]);u=goal-start;u=u/np.linalg.norm(u);normal=np.array([-u[1],u[0]])
    def plan_core(plan):
        route=np.asarray(plan['path'],float);ix=np.clip(np.rint((route[:,0]+half)/res).astype(int),0,soft.shape[1]-1);iy=np.clip(np.rint((route[:,1]+half)/res).astype(int),0,soft.shape[0]-1)
        core=m[iy,ix]&(soft[iy,ix]>=.30)
        return bool(core.any()),float(np.linalg.norm(np.diff(route,axis=0),axis=1)[core[1:]].sum())
    if plans:
        out['initial_plan_mild_core_contact'],out['initial_plan_mild_core_length_m']=plan_core(plans[0])
        cells=np.argwhere(m);leading=float((np.c_[cells[:,1]*res-half,cells[:,0]*res-half]@u).min())
        approaching=np.flatnonzero(xy@u>=leading-1.)
        if len(approaching):
            tm=float(t[approaching[0]]);out['approach_time_s']=tm
            before=[p for p in plans if p.get('t',0.)<=tm+1e-9]
            if before:out['approach_plan_mild_core_contact'],out['approach_plan_mild_core_length_m']=plan_core(before[-1])
    if metrics['mild_crossing_details']:
        d=min(metrics['mild_crossing_details'],key=lambda d:d['entry_s'])
        segment=xy[t<=d['exit_s']+1e-8];out['first_mild_crossing_lateral_max_m']=float(np.max(np.abs((segment-start)@normal))) if len(segment) else None
    return out

def paired(rows,requested):
    by={(r['case'],r['profile']):r for r in rows};out=[]
    for name in NAMES:
        parent=PARENT[name]
        if name==parent:continue
        p=[(by[i,parent],by[i,name]) for i in requested if (i,parent) in by and (i,name) in by]
        if not p:continue
        j=[(b,z) for b,z in p if b['safe'] and z['safe']];m=[(b,z) for b,z in p if b['distinct_mild_patch_present']]
        delta=lambda k,subset:st.mean(z[k]-b[k] for b,z in subset) if subset else None
        loss=[b['case'] for b,z in p if b['safe'] and not z['safe']];win=[b['case'] for b,z in p if z['safe'] and not b['safe']]
        cross='distinct_mild_safe_crossing_no_reverse';cw=sum(z[cross] and not b[cross] for b,z in m);cl=sum(b[cross] and not z[cross] for b,z in m)
        viol=sum(z['violations']>b['violations'] for b,z in p);haz=delta('hazard_s',p)
        out.append(dict(profile=name,reference=parent,n=len(p),reference_safe=sum(b['safe'] for b,z in p),candidate_safe=sum(z['safe'] for b,z in p),wins=win,losses=loss,additional_violation_cases=viol,hazard_delta_s=haz,joint_safe=len(j),joint_time_delta_s=delta('time_s',j),joint_distance_delta_m=delta('distance_m',j),joint_work_delta_j=delta('work_j',j),retreat_delta=sum(z['retreats']-b['retreats'] for b,z in p),mild_n=len(m),reference_initial_core=sum(b['initial_plan_mild_core_contact'] for b,z in m),candidate_initial_core=sum(z['initial_plan_mild_core_contact'] for b,z in m),reference_approach_core=sum(b['approach_plan_mild_core_contact'] for b,z in m),candidate_approach_core=sum(z['approach_plan_mild_core_contact'] for b,z in m),reference_crossings=sum(b[cross] for b,z in m),candidate_crossings=sum(z[cross] for b,z in m),crossing_wins=cw,crossing_losses=cl,passes_development_screen=bool(len(p)==len(requested) and not loss and not viol and haz<=.05 and cw>0 and cl==0)))
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--cases',nargs='+',type=int,default=[4,5]);ap.add_argument('--all',action='store_true');ap.add_argument('--jobs',type=int,default=2);ap.add_argument('--video',action='store_true');ap.add_argument('--render-only',action='store_true');ap.add_argument('--playback',type=float,default=4.);a=ap.parse_args()
    pilot=a.pilot.resolve();out=a.out.resolve();design=read(pilot/'design.json');validate_reference(design);oldmanifest=read(pilot/'manifest.json')
    require(oldmanifest['stage']=='pilot' and oldmanifest['design']==design['id'],'Not original guard pilot');require(len(design['cases'])==16,'Expected 16-case pilot design')
    for n in ('compact','guard_balanced'):require(oldmanifest['profiles'][n]==PROFILES[n],'Baseline profile mismatch')
    for root in (pilot,HERE,Path(design['old_root']),Path(design['new_root'])):require(out!=root and root not in out.parents and out not in root.parents,'Separate output directory required')
    require(1<=a.jobs<=8 and a.playback>0,'Invalid jobs/playback')
    requested=list(range(16)) if a.all else sorted(set(a.cases));require(all(0<=i<16 for i in requested),'Case index out of range')
    sources={x.name:sha(x) for x in HERE.glob('*.py')};manifest=dict(study='local_mobility_belief_v1',parent=design['id'],profiles={n:PROFILES[n] for n in NAMES},sources=sources,belief_maps_cases=[4,5],note='Development cases; no final validation or deployment qualification.')
    out.mkdir(parents=True,exist_ok=True)
    for file,v in [('manifest.json',manifest),('design.json',design)]:
        p=out/file
        if p.exists():require(read(p)==v,'Output manifest drift: use new folder')
        else:write(p,v)
    for n in NAMES:write(out/'profiles'/f'{n}.json',PROFILES[n])
    def execute(i,n):
        c=design['cases'][i];f=folder(out,i,c,n);f.mkdir(parents=True,exist_ok=True);target=f/'result.json';trace=f/'trace.json';maps=f/'belief.npz'
        if not(target.exists() and trace.exists() and (i not in (4,5) or maps.exists())):
            env={**os.environ,'SELECTIVE_PROFILE':str(out/'profiles'/f'{n}.json'),'SELECTIVE_TRACE':str(trace),'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
            env.pop('BELIEF_NPZ',None)
            if i in (4,5):env['BELIEF_NPZ']=str(maps)
            cmd=[design['python'],str(HERE/'worker.py'),'--design',str(out/'design.json'),'--index',str(i),'--output',str(target),'--old-root',design['old_root'],'--new-root',design['new_root']]
            with (f/'worker.log').open('w') as log:subprocess.run(cmd,cwd=design['old_root'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        z=read(target);tr=read(trace);require(refcode.validate_row(z,design['jobs'][i],design,i) and z['selective_profile']==PROFILES[n],'Episode identity mismatch')
        row=row_from(z,tr,i,c,n);row.update(extra_metrics(tr,c,z['safe']))
        if n==PARENT[n]:
            old=folder(pilot,i,c,n);check=verify(old,f);write(f/'replay_check.json',check);row['baseline_reproduced']=check['reproduced']
        write(f/'metrics.json',row);return row
    if not a.render_only:
        tasks=[(i,n) for i in requested for n in NAMES];errors={}
        print(f'{len(requested)} matched missions x {len(NAMES)} profiles = {len(tasks)} runs (cached results reused)',flush=True)
        with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
            futures={ex.submit(execute,i,n):(i,n) for i,n in tasks}
            for k,f in enumerate(cf.as_completed(futures),1):
                i,n=futures[f]
                try:r=f.result();print(f'[{k}/{len(tasks)}] {i:04} {n} safe={r["safe"]} distance={r["distance_m"]:.1f} retreats={r["retreats"]} mild_cross={r["distinct_mild_crossing_no_reverse"]}',flush=True)
                except Exception as e:errors[f'{i}/{n}']=repr(e);print('ERROR',i,n,e,flush=True)
        rows=[]
        for i in range(16):
            for n in NAMES:
                f=folder(out,i,design['cases'][i],n)/'metrics.json'
                if f.exists():rows.append(read(f))
        csvout(out/'comparison.csv',rows);available=sorted({r['case'] for r in rows});comp=paired(rows,available)
        baseline_ok=all(r.get('baseline_reproduced',True) for r in rows)
        if not baseline_ok:
            for r in comp:r['passes_development_screen']=False
        write(out/'paired.json',comp);csvout(out/'paired_profiles.csv',comp);write(out/'errors.json',errors);write(out/'status.json',dict(completed=len(rows),full_expected=96,requested=len(tasks),errors=len(errors),baseline_reproduction_ok=baseline_ok,full_complete=len(rows)==96 and not errors))
        if errors:sys.exit(2)
    if a.video or a.render_only:
        from render import render_case
        for i in requested:
            if i not in (4,5):continue
            c=design['cases'][i]
            for n in NAMES:
                parent=PARENT[n]
                if n==parent:continue
                case=folder(out,i,c,n).parent
                if not all((case/q/'belief.npz').exists() for q in (parent,n)):continue
                render_case(out,i,n,a.playback,True,reference=parent)
                dest=out/'belief_videos'/n/f'{i:04}_{c["label"].replace(":","_")}';dest.mkdir(parents=True,exist_ok=True)
                # Renderer reads episode subfolders relative to output folder; symlinks avoid duplicating maps.
                for q in (parent,n):
                    link=dest/q
                    if not link.exists():link.symlink_to(case/q,target_is_directory=True)
                render_belief(dest,i,[parent,n],a.playback,False)
    print('Results:',out,flush=True)
if __name__=='__main__':main()
