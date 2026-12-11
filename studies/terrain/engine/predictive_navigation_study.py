#!/usr/bin/env python3
"""Frozen model transfer: observer integrity -> diagnostic replay -> fresh screen -> confirmation."""
import argparse,copy,csv,fcntl,json
from pathlib import Path
import numpy as np
from next_study import run_stage,new_bank,pack,B,R,E
from prevention_study import profiles as archived,replay,verify_replay
from focused_study import source_contract,locked
from run_study import read,write,require,csvout,sha
from study_runtime import predictor_inputs_match
from run_campaign import safe_out,package_sources
from report_campaign import folder
from benchmark_metrics import summary,compare_pairs,audit_pair
from transition_nav_metrics import score
from transition_study import FEATURES
C='combined_escape';O='prediction_observer';CURRENT='current_mobility';PRED='predictive_deliberation';SPEED='efficient_speed';CAP='matched_probe_cap';PROBE='active_probe';INT='integrated_mobility';CANDIDATES=(CURRENT,PRED,SPEED,CAP,PROBE,INT);SCREEN=35081000;CONFIRM=36081000

def frozen():
    p=E/'transition_frozen_model.json';m=read(p);q=read(E/'transition_qualification.json');f=read(E/'transition_fresh_manifest.json');require(sha(p)==f['model_sha'] and q['passed'] and all(q['checks'].values()) and m['selected']==q['winner']=='full_interactions','Frozen model qualification mismatch');require(tuple(m['features'])==FEATURES and m['thresholds'][m['selected']]==q['metrics']['threshold'] and m['horizon_s']==.6,'Frozen predictor contract mismatch');return m,f,q

def profiles(m):
    old=archived();base=old[C];flags={O:{},CURRENT:{'predictor':'current_only','deliberation':True},PRED:{'deliberation':True},SPEED:{'efficient_speed':True},CAP:{'cap_control':True},PROBE:{'probe':True},INT:{'deliberation':True,'probe':True,'efficient_speed':True}}
    return {B:old[B],C:base,**{n:{**copy.deepcopy(base),'transition_navigation':{'bundle':copy.deepcopy(m),**f}} for n,f in flags.items()}}

def gate(ref,cand,stage):
    a={q['case_id']:q for q in ref};b={q['case_id']:q for q in cand};require(a.keys()==b.keys(),'Unmatched cases');s=summary(ref);z=summary(cand);wins=sum(not a[k]['safe'] and b[k]['safe'] for k in a);losses=sum(a[k]['safe'] and not b[k]['safe'] for k in a);unsafe=sum(not a[k]['unsafe'] and b[k]['unsafe'] for k in a);dt=z['capped_time_s']-s['capped_time_s'];wr=z['work_per_safe_goal_j']/s['work_per_safe_goal_j'] if s['work_per_safe_goal_j'] and z['work_per_safe_goal_j'] is not None else None;ticks=z['critical_violation_ticks']-s['critical_violation_ticks'];mild=z['mild_crossings']-s['mild_crossings'];act=sum(q.get('transition_decisions',0)+q.get('transition_probe_starts',0)+q.get('speed_cap_ticks',0) for q in cand);improved=wins>0 or ticks<0 or dt<=-.05*s['capped_time_s'] or (wr is not None and wr<=.95) or mild>=2
    checks=dict(no_lost_safe=losses==0,no_new_unsafe=unsafe==0,no_more_critical=ticks<=0,time_margin=dt<=2,work_margin=wr is not None and wr<=1.05,mild_margin=mild>=-1,activated=act>0,substantive_gain=improved,absolute_safety=(stage=='replay' or (z['qualified_90_zero'] and z['critical_violation_ticks']==0)))
    return dict(method=cand[0]['method'],passes=all(checks.values()),**checks,wins=wins,losses=losses,new_unsafe=unsafe,delta_ticks=ticks,delta_time_s=dt,work_ratio=wr,mild_delta=mild,activations=act,safe=z['safe'],n=z['n'],critical_ticks=z['critical_violation_ticks'],balanced_loss=z['balanced_loss'])

def load_forecasts(g,out,n):
    design=read(out/'design.json');allrows=[]
    for r in g[n]:
        f=folder(out,r['case'],design['cases'][r['case']],n)/'transition_forecast.csv'
        if f.exists():
            with f.open(newline='') as h:
                for q in csv.DictReader(h):allrows.append(dict(case_id=r['case_id'],condition=r['condition'],seed=r['seed'],**q))
    return allrows

def observer_check(g,out):
    verify_replay(g,out);design=read(out/'design.json');base={q['case_id']:q for q in g[C]};checks=[]
    for r in g[O]:
        b=base[r['case_id']];i=r['case'];c=design['cases'][i];a=read(folder(out,i,c,C)/'trace.json');z=read(folder(out,i,c,O)/'trace.json');x=a['log']['diagnostics'];y=z['log']['diagnostics'];n=len(x)==len(y)
        # Compare actual native commands and trajectories, not merely success.
        same=n and all(abs(u['pre_t']-v['pre_t'])<1e-8 and np.allclose(u['final_command'],v['final_command'],rtol=0,atol=1e-8) and np.allclose(u['post_xy'],v['post_xy'],rtol=0,atol=1e-7) and u['plan_version']==v['plan_version'] and u['events']==v['events'] for u,v in zip(x,y))
        outcome=all(r[k]==b[k] for k in ('safe','success','unsafe','violations','terminal_mechanism')) and abs(r['work_j']-b['work_j'])<1e-4 and abs(r['time_s']-b['time_s'])<1e-8
        checks.append(dict(same_ticks=n,same_behavior=bool(same),same_outcome=bool(outcome),**audit_pair(b,r)))
    # audit_pair also includes case_id; avoid duplicate key in dictionary (handled below).
    csvout(out/'observer_equivalence.csv',checks);rows=load_forecasts(g,out,O);m,_,_=frozen();metrics=score(rows,m);csvout(out/'observer_prediction_metrics.csv',metrics)
    good=all(all(v for k,v in r.items() if k not in ('case_id','reference','candidate')) for r in checks);coverage=sum(q.get('transition_labeled',0) for q in g[O]);result=dict(passed=bool(good and coverage>0),behavior_unchanged=bool(good),causal_windows=len(rows),labeled_windows=coverage,metrics=metrics,note='Accuracy is diagnostic, conditional on held command. No intervention is permitted in this observer phase.');write(out/'observer_gate.json',result);print('Observer:',result,flush=True);require(result['passed'],'Observer changed behavior or yielded no labeled windows; stop before active profiles')

def report(g,out,m):
    ref={q['case_id']:q for q in g[C]};checks=[audit_pair(ref[q['case_id']],q) for n,rows in g.items() if n!=C for q in rows];require(all(all(v for k,v in q.items() if k not in ('case_id','reference','candidate')) for q in checks),'Combined Escape fairness mismatch');csvout(out/'combined_fairness.csv',checks)
    keys=('transition_decisions','transition_probe_starts','transition_probe_recoveries','transition_probe_supported','efficient_speed_starts','speed_cap_ticks','transition_windows','transition_labeled','transition_command_changed','transition_censored','transition_alarms','transition_contextual')
    csvout(out/'predictive_summary.csv',[dict(method=n,**summary(rows),**{k:sum(q.get(k,0) for q in rows) for k in keys}) for n,rows in g.items()]);csvout(out/'combined_pairs.csv',[compare_pairs(g[C],rows) for n,rows in g.items() if n!=C]);pairs=[]
    for a,b in [(CURRENT,PRED),(CAP,PROBE),(PRED,INT),(PROBE,INT),(SPEED,INT),('reactive_combined','reactive_predictive')]:
        if a in g and b in g:pairs.append(compare_pairs(g[a],g[b]))
    csvout(out/'component_pairs.csv',pairs);scores=[]
    for n in g:
        rows=load_forecasts(g,out,n)
        if not rows:continue
        for field,value,sub in [('all','ALL',rows)]+[('condition',c,[q for q in rows if q['condition']==c]) for c in sorted({q['condition'] for q in rows})]:
            scores.extend(dict(method=n,group=field,value=value,**x) for x in score(sub,m))
    csvout(out/'navigation_prediction_metrics.csv',scores)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',choices=['plan','replay','screen','confirm','auto','pack'],default='auto');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--jobs',type=int,default=2);ap.add_argument('--timeout',type=int,default=900);ap.add_argument('--screen-worlds',type=int,default=4);ap.add_argument('--confirm-worlds',type=int,default=6);ap.add_argument('--zip');a=ap.parse_args();root=a.out.expanduser().resolve();require(1<=a.jobs<=8 and 3<=a.screen_worlds<=10 and 4<=a.confirm_worlds<=20,'Invalid budget')
    m,f,q=frozen();bank=profiles(m);counts=dict(observer_first=42,replay_total=14*len(bank),screen_max=17*a.screen_worlds*(len(bank)-1),confirm_max=17*a.confirm_worlds*6);counts['maximum']=counts['replay_total']+counts['screen_max']+counts['confirm_max'];
    if a.stage=='plan':print(json.dumps(dict(counts=counts,profiles=list(bank),model_sha=f['model_sha'],threshold=m['thresholds'][m['selected']]),indent=2));return
    if a.stage=='pack':require(a.zip,'Need --zip');pack(root,a.zip);return
    r,_,runtime=source_contract();require(predictor_inputs_match(r['source_hashes'],f['native_sources']),'Decision or wheel-physics source differs from the predictor qualification');safe_out(root,r);root.mkdir(parents=True,exist_ok=True);env=dict(runtime=runtime,native_sources=r['source_hashes'],package_sources=package_sources(),model_sha=f['model_sha'],qualification_sha=sha(E/'transition_qualification.json'));locked(root/'environment.json',env);locked(root/'protocol.json',dict(counts=counts,screen_seed=SCREEN,confirm_seed=CONFIRM,screen_worlds=a.screen_worlds,confirm_worlds=a.confirm_worlds,profiles=bank,gate='observer exact trajectory and outcome; replay no new unsafe/lost safe/more ticks, <=2s time and <=5% work increase, <=1 mild lost, activation and substantive gain; fresh/confirm >=90% safe and zero critical; no model refit'));previous=read(E/'escape_v2_screen_cases.json')+[x['case'] for x in replay()]
    with (root/'campaign.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if a.stage in ('auto','replay'):
                g=run_stage(root,r,env,'replay',[x['case'] for x in replay()],bank,a,observer_check=observer_check);verify_replay(g,root/'replay');report(g,root/'replay',m);gates=[gate(g[C],g[n],'replay') for n in CANDIDATES];csvout(root/'replay'/'promotion.csv',gates);locked(root/'replay_gate.json',gates);print('Replay passing:',[x['method'] for x in gates if x['passes']],flush=True)
                if a.stage=='replay' or not any(x['passes'] for x in gates):return
            if a.stage in ('auto','screen'):
                names=[x['method'] for x in read(root/'replay_gate.json') if x['passes']];require(names,'No replay improvement');controls=set(names)|{B,C}
                if PRED in names or INT in names:controls|={CURRENT,PRED}
                if PROBE in names or INT in names:controls|={CAP,PROBE}
                if INT in names:controls|={SPEED}
                cases=new_bank(r,SCREEN,a.screen_worlds,'transition_navigation_screen',previous);g=run_stage(root,r,env,'screen',cases,{n:bank[n] for n in bank if n in controls},a);report(g,root/'screen',m);gates=[gate(g[C],g[n],'screen') for n in names];csvout(root/'screen'/'promotion.csv',gates);eligible=[x for x in gates if x['passes']];winner=min(eligible,key=lambda x:(x['balanced_loss'],x['method']))['method'] if eligible else None;locked(root/'selection.json',dict(winner=winner,profile=bank[winner] if winner else None,screen_cases=cases,gates=gates));print('Selected:',winner,flush=True)
                if a.stage=='screen' or not winner:return
            if a.stage in ('auto','confirm'):
                sel=read(root/'selection.json');w=sel['winner'];require(w and sel['profile']==bank[w],'No frozen winner');react=read(E/'december_frozen_methods.json')['profiles'][R];rc={**copy.deepcopy(react),'escape_study':copy.deepcopy(bank[C]['escape_study'])};rm=copy.deepcopy(rc);flags=copy.deepcopy(bank[w]['transition_navigation']);flags.pop('deliberation',None)
                if any(flags.get(k) for k in ('probe','cap_control','efficient_speed')):rm['transition_navigation']=flags
                cases=new_bank(r,CONFIRM,a.confirm_worlds,'transition_navigation_confirm',previous+sel['screen_cases']);g=run_stage(root,r,env,'confirm',cases,{B:bank[B],C:bank[C],w:bank[w],R:react,'reactive_combined':rc,'reactive_predictive':rm},a);report(g,root/'confirm',m);result=gate(g[C],g[w],'confirm');write(root/'confirmation.json',dict(winner=w,passes=result['passes'],against_combined=result,against_omr_b=compare_pairs(g[B],g[w]),cognitive=compare_pairs(g['reactive_predictive'],g[w]),shared=compare_pairs(g['reactive_combined'],g['reactive_predictive']),note='Reactive receives shared probe/cap/efficient speed only. OMR-specific deliberation cannot be applied unchanged to Reactive. No field safety certification.'));print('Confirmation:',result['passes'],flush=True)
        finally:
            if a.zip:pack(root,a.zip)
if __name__=='__main__':main()
