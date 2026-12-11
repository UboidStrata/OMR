#!/usr/bin/env python3
"""Paired Levels 1–4 study. Reuse exact archived baseline; run three ablations.
Confirmation evaluates a frozen selected candidate on new endpoints, not new maps.
"""
import argparse,copy,concurrent.futures as cf,csv,fcntl,hashlib,json,math,os,sys,zipfile
from pathlib import Path
import numpy as np
import terrain_study as ts
import terrain_bank as tb
from next_study import profiles
from run_campaign import make_design
from focused_study import cmd_env
from visualize import render
ROOT=Path(__file__).resolve().parent;BASE='combined_escape';NAMES=('graded_continue','goal_directed','graded_goal');HOME=Path.home()/'omr_pair_compare'

def bank():
    b=profiles()[BASE];out={BASE:b}
    for n,g,p in [(NAMES[0],True,False),(NAMES[1],False,True),(NAMES[2],True,True)]:out[n]={**copy.deepcopy(b),'graded_goal':dict(graded=g,goal=p)}
    return out

def metric(c,z,tr,name):
    r=z['result'];l=tr['log'];d=l['diagnostics'];xy=np.vstack([c['start'][:2],np.c_[l['x'],l['y']]]);steps=np.linalg.norm(np.diff(xy,axis=0),axis=1);goal=np.asarray(c['goal']);gd=np.linalg.norm(xy-goal,axis=1);soft=np.asarray(l['soft_gt']);v=np.array([q['final_command'][0] for q in d]);dt=float(r['control_dt_s']);assert len(v)==len(steps)==len(soft)
    gate=tr['audit'].get('graded_guard_ticks',[]);gp=tr['audit'].get('goal_preferences',[]);mask=(soft>=.15)&(soft<=.5);warn=[];last=None
    for j,q in enumerate(d):
        for e in q.get('events',[]):
            if isinstance(e,(list,tuple)) and len(e)>1 and e[1]=='mobility_warning':warn.append((j,q))
    # Count true mild traversal by odometry, excluding reverse motion. GT is evaluation only.
    return dict(map=c['map_id'],level=c['level'],profile=name,case_id=c['id'],map_sha=c['map_sha'],physical_sha=c['physical_sha256'],sensor_seed=c['sensor_seed'],safe=bool(z['safe']),goal=bool(r['success']),failure=r.get('failure') or '',critical_ticks=int(r['violations']),time_s=float(r['time']),capped_s=float(r['time']) if z['safe'] else 160.,work_j=float(r['energy']['positive_work_j']),distance_m=float(r['distance']),path_ratio=float(r['distance']/c['straight_m']),max_outward_m=float(np.max(gd-np.minimum.accumulate(gd))),max_beyond_start_m=float(max(0,gd.max()-gd[0])),end_goal_distance_m=float(gd[-1]),reverse_cmd_s=float(np.sum(v<-.05)*dt),reverse_distance_m=float(steps[v<-.05].sum()),mild_forward_m=float(steps[mask&(v>.05)].sum()),mild_contact_m=float(steps[mask].sum()),mild_forward_safe=bool(z['safe'] and steps[mask&(v>.05)].sum()>=2 and not np.any(mask&(v<-.05))),retreats=int(r['n_mobility_returns']),strategic_reverts=int(r['n_reverts']),admitted_ticks=sum(q.get('admitted',False) for q in gate),goal_route_changes=sum(q.get('selected',False) for q in gp),warnings=sum(e[1]=='mobility_warning' for e in r['events'] if len(e)>1))

def verify_archive(p):
    ts.require(tb.sha(p)==(ROOT/'baseline_archive_sha.txt').read_text().strip(),'Baseline archive bytes differ from archived uploaded file; use original ZIP.')
    with zipfile.ZipFile(p) as z:
        m=json.loads(z.read('mission_manifest.json'));d=json.loads(z.read('design.json'));s=json.loads(z.read('source_manifest.json'));status=json.loads(z.read('status.json'))
        ts.require(m==ts.read(ROOT/'baseline_mission_manifest.json') and m['cases']==d['cases'],'Baseline mission identity mismatch');ts.require(m['cases']==tb.missions(m['mission_seed'],m['mode']),'Frozen mission regeneration mismatch')
        ts.require(s['package']==ts.read(ROOT/'baseline_package_hashes.json') and s['profiles'][BASE]==bank()[BASE],'Original source/profile mismatch');ts.require(status['simulation_complete'] and not status['errors'],'Baseline incomplete')
        cases=[c for c in m['cases'] if c['level']<=4];rows=[]
        for i,c in enumerate(cases):
            prefix=f'missions/{c["map_id"]}/{BASE}/';r=json.loads(z.read(prefix+'result.json'));tr=json.loads(z.read(prefix+'trace.json'));ts.trace_valid(r,tr,d,i,bank()[BASE]);rows.append(metric(c,r,tr,BASE))
        ts.require(len(rows)==48 and sum(q['safe'] for q in rows)==39 and sum(q['critical_ticks'] for q in rows)==364,'Unexpected baseline totals')
    return cases,rows,d

def summarize(out,rows,expected,errors):
    ts.csvout(out/'metrics.csv',sorted(rows,key=lambda r:(r['profile'],r['map'])));pairs=[];stats=[];gates=[];by={(q['profile'],q['map']):q for q in rows}
    for n in sorted({q['profile'] for q in rows}):
        for lv in ('ALL',1,2,3,4):
            rr=[q for q in rows if q['profile']==n and (lv=='ALL' or q['level']==lv)];nn=len(rr)
            if not nn:continue
            safe=sum(q['safe'] for q in rr);sr=[q for q in rr if q['safe']]
            stats.append(dict(profile=n,level=lv,n=nn,safe=safe,safe_rate=safe/nn,goals=sum(q['goal'] for q in rr),unsafe=sum(q['critical_ticks']>0 for q in rr),critical_ticks=sum(q['critical_ticks'] for q in rr),retreats=sum(q['retreats'] for q in rr),strategic_reverts=sum(q['strategic_reverts'] for q in rr),reverse_cmd_s=sum(q['reverse_cmd_s'] for q in rr),reverse_distance_m=sum(q['reverse_distance_m'] for q in rr),mild_forward_safe=sum(q['mild_forward_safe'] for q in rr),mild_forward_m=sum(q['mild_forward_m'] for q in rr),mean_capped_s=float(np.mean([q['capped_s'] for q in rr])),work_per_safe_j=sum(q['work_j'] for q in rr)/safe if safe else None,mean_path_ratio_safe=float(np.mean([q['path_ratio'] for q in sr])) if sr else None,mean_outward_m=float(np.mean([q['max_outward_m'] for q in rr])),max_outward_m=max(q['max_outward_m'] for q in rr),admitted_ticks=sum(q['admitted_ticks'] for q in rr),goal_route_changes=sum(q['goal_route_changes'] for q in rr)))
        if n==BASE:continue
        pp=[]
        for (name,m),q in by.items():
            b=by.get((BASE,m))
            if name!=n or b is None:continue
            ts.require(all(q[k]==b[k] for k in ('case_id','map_sha','physical_sha','sensor_seed')),'Pair identity mismatch')
            item=dict(profile=n,map=m,level=q['level'],baseline_safe=b['safe'],candidate_safe=q['safe'],win=not b['safe'] and q['safe'],loss=b['safe'] and not q['safe'],new_unsafe=b['critical_ticks']==0 and q['critical_ticks']>0,baseline_critical=b['critical_ticks'],candidate_critical=q['critical_ticks'],delta_critical=q['critical_ticks']-b['critical_ticks'],delta_retreats=q['retreats']-b['retreats'],delta_reverse_s=q['reverse_cmd_s']-b['reverse_cmd_s'],delta_reverse_m=q['reverse_distance_m']-b['reverse_distance_m'],delta_capped_s=q['capped_s']-b['capped_s'],delta_work_j=q['work_j']-b['work_j'],delta_outward_m=q['max_outward_m']-b['max_outward_m'],delta_path_ratio=q['path_ratio']-b['path_ratio'],baseline_mild_safe=b['mild_forward_safe'],candidate_mild_safe=q['mild_forward_safe'],baseline_failure=b['failure'],candidate_failure=q['failure']);pairs.append(item);pp.append(item)
        if len(pp)==48:
            wins=sum(x['win'] for x in pp);losses=sum(x['loss'] for x in pp);new=sum(x['new_unsafe'] for x in pp);ct=sum(x['delta_critical'] for x in pp);rev=sum(x['delta_reverse_m'] for x in pp);away=float(np.mean([x['delta_outward_m'] for x in pp]));time=float(np.mean([x['delta_capped_s'] for x in pp]));mild=sum(x['candidate_mild_safe']-x['baseline_mild_safe'] for x in pp);act=sum(q['admitted_ticks']+q['goal_route_changes'] for q in rows if q['profile']==n);cr=sum(x['candidate_critical'] for x in pp)
            # Strict promotion is deliberately different from exploratory gains.
            base_rows=[q for q in rows if q['profile']==BASE];cand_rows=[q for q in rows if q['profile']==n];base_work=sum(q['work_j'] for q in base_rows)/max(1,sum(q['safe'] for q in base_rows));cand_work=sum(q['work_j'] for q in cand_rows)/max(1,sum(q['safe'] for q in cand_rows));work_ratio=cand_work/base_work
            passed=not losses and not new and cr==0 and sum(x['candidate_safe'] for x in pp)>=44 and rev<0 and away<=0 and mild>=0 and time<=2 and work_ratio<=1.05 and act>0
            gates.append(dict(profile=n,wins=wins,losses=losses,new_unsafe=new,critical_ticks=cr,delta_critical=ct,delta_reverse_m=rev,mean_delta_outward_m=away,mean_delta_capped_s=time,mild_safe_delta=mild,work_per_safe_ratio=work_ratio,activation=act,strict_pass=passed))
    ts.csvout(out/'summary.csv',stats);ts.csvout(out/'paired.csv',pairs);ts.csvout(out/'promotion.csv',gates);tb.dump(out/'errors.json',errors);tb.dump(out/'status.json',dict(completed=len(rows),expected=expected,complete=len(rows)==expected and not errors,errors=errors,strict_candidates=[x['profile'] for x in gates if x['strict_pass']] if len(rows)==expected and not errors else []))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--stage',choices=['check','run','confirm','videos'],default='run');p.add_argument('--out',type=Path,default=HOME/'results'/'graded_goal_v1');p.add_argument('--old-root',type=Path,default=ts.DECISION);p.add_argument('--new-root',type=Path,default=ts.PHYSICS);p.add_argument('--jobs',type=int,default=2);p.add_argument('--timeout',type=int,default=1800);p.add_argument('--candidate',choices=NAMES);p.add_argument('--seed',type=int,default=27481001);p.add_argument('--maps',nargs='+',default=['L1_07','L1_09','L2_11','L3_11','L4_03','L4_04']);p.add_argument('--playback',type=float,default=4);a=p.parse_args();a.no_camera=True
    root=a.out.resolve();ts.require(all(root!=q and q not in root.parents and root not in q.parents for q in (ROOT,a.old_root.resolve(),a.new_root.resolve())),'Output must be separate');root.mkdir(parents=True,exist_ok=True);lock=(root/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tb.validate();cases,brows,arch=verify_archive(a.baseline);print('PASS archived 48 exact missions, 39 safe, 364 critical ticks; Level 5 excluded',flush=True);ts.csvout(root/'baseline_metrics.csv',brows)
    if a.stage=='check':return
    if a.stage=='videos':
        ts.require(a.candidate is not None,'Specify --candidate');out=root/'development';d=ts.read(out/'design.json');old=zipfile.ZipFile(a.baseline)
        for m in a.maps:
            c=next(c for c in cases if c['map_id']==m);i=cases.index(c);f=out/'missions'/m/a.candidate;ts.require((f/'receipt.json').exists(),'Candidate result unavailable: '+m);z,tr=ts.read(f/'result.json'),ts.read(f/'trace.json');ts.trace_valid(z,tr,d,i,bank()[a.candidate]);pre=f'missions/{m}/{BASE}/';b=json.loads(old.read(pre+'result.json'));bt=json.loads(old.read(pre+'trace.json'));render(c,[(BASE,b,bt),(a.candidate,z,tr)],root/'videos'/a.candidate/m,a.playback,video=True);print('VIDEO',m,flush=True)
        old.close();return
    r=ts.source_design(a);ts.require(r['source_hashes']==arch['source_hashes'],'Native source contract mismatch');selected=bank()
    if a.stage=='confirm':
        status=ts.read(root/'development'/'status.json');ts.require(status['complete'] and a.candidate in status['strict_candidates'],'Only completed strict development pass can confirm; no tuning on new endpoints');ts.require(a.seed!=ts.read(ROOT/'baseline_mission_manifest.json')['mission_seed'],'Confirmation seed must differ');oldcases=cases;cases=[c for c in tb.missions(a.seed,'crossing') if c['level']<=4];ts.require(all(x['map_sha']==y['map_sha'] and x['start']!=y['start'] and x['goal']!=y['goal'] and x['sensor_seed']!=y['sensor_seed'] for x,y in zip(oldcases,cases)),'Confirmation endpoint mismatch');selected={k:selected[k] for k in (BASE,a.candidate)};brows=[];out=root/f'confirmation_{a.candidate}_{a.seed}'
    else:out=root/'development'
    out.mkdir(exist_ok=True);d=make_design(r,cases,'Levels 1–4 paired graded continuation and goal-directed route experiment');ts.frozen(out/'design.json',d);ts.frozen(out/'source_manifest.json',dict(package=ts.package_hashes(),profiles=selected,archive_sha=tb.sha(a.baseline)));[ts.frozen(out/'profiles'/f'{n}.json',v) for n,v in selected.items()]
    names=[n for n in selected if n!=BASE or a.stage=='confirm'];tasks=[(i,n) for i in range(48) for n in names];rows=brows.copy();errors=[];expected=len(tasks)+len(brows)
    # Native installation probe for every profile on first map (all actual workers validate each map).
    for n in names:
        log=out/'preflight'/f'{n}.log';log.parent.mkdir(exist_ok=True);e=cmd_env(out,n,log.parent/'unused.json');rr=__import__('subprocess').run(ts.command(d,out,0,selected[n],log.parent/'unused_result.json',True),env=e,cwd=d['old_root'],capture_output=True,text=True,timeout=120);log.write_text(rr.stdout+'\n'+rr.stderr);ts.require(rr.returncode==0 and '"status": "probe_ok"' in rr.stdout,'Preflight failed: '+str(log));print('PASS native profile',n,flush=True)
    def task(i,n):
        ts.execute(d,out,i,n,selected[n],a);f=out/'missions'/cases[i]['map_id']/n;z,tr=ts.read(f/'result.json'),ts.read(f/'trace.json');a0=tr['audit'];tb.dump(f/'decision_audit.json',dict(graded_due=[q for q in a0.get('graded_guard_ticks',[]) if q.get('native_due')],goal_preferences=a0.get('goal_preferences',[]),escape_events=a0.get('escape_events',[])));return metric(cases[i],z,tr,n)
    summarize(out,rows,expected,errors)
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futures={ex.submit(task,i,n):(i,n) for i,n in tasks}
        for f in cf.as_completed(futures):
            i,n=futures[f]
            try:q=f.result();rows.append(q);print(f'[{len(rows)}/{expected}] {q["map"]} {n} safe={q["safe"]} ticks={q["critical_ticks"]} retreats={q["retreats"]} time={q["time_s"]:.1f}',flush=True)
            except Exception as exc:errors.append(dict(map=cases[i]['map_id'],profile=n,error=repr(exc)));print('ERROR',cases[i]['map_id'],n,repr(exc),flush=True)
            summarize(out,rows,expected,errors)
    print('RESULTS',out,flush=True);ts.require(not errors and len(rows)==expected,'Incomplete study; inspect worker.log and resume same command')
if __name__=='__main__':main()
