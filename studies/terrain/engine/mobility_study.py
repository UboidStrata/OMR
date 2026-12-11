#!/usr/bin/env python3
"""Traction characterization -> gated OMR replay -> independent screening/confirmation."""
import argparse,copy,fcntl,json
from pathlib import Path
from next_study import run_stage,new_bank,pack,B,R,E
from prevention_study import profiles as archived,replay,verify_replay
from focused_study import source_contract,locked
from run_study import read,write,require,csvout,sha
from run_campaign import safe_out,package_sources
from benchmark_metrics import summary,compare_pairs,audit_pair
from traction_calibration import calibrate,TREATMENTS,COMMANDS,SEEDS
C='combined_escape';SCREEN=32081000;CONFIRM=33081000
CANDIDATES=('mobility_deliberation','matched_cap','active_probe','integrated_mobility')
def profiles(model):
    old=archived();base=old[C];return {B:old[B],C:base,**{n:{**copy.deepcopy(base),'mobility_prediction':{'model':copy.deepcopy(model),**f}} for n,f in zip(CANDIDATES,[{'deliberation':True},{'cap_control':True},{'probe':True},{'deliberation':True,'probe':True}])}}
def gate(ref,rows,stage):
    a={q['case_id']:q for q in ref};b={q['case_id']:q for q in rows};require(a.keys()==b.keys(),'Unmatched case bank');s=summary(ref);z=summary(rows);wins=sum(not a[k]['safe'] and b[k]['safe'] for k in a);losses=sum(a[k]['safe'] and not b[k]['safe'] for k in a);unsafe=sum(not a[k]['unsafe'] and b[k]['unsafe'] for k in a);dt=z['capped_time_s']-s['capped_time_s'];wr=z['work_per_safe_goal_j']/s['work_per_safe_goal_j'] if s['work_per_safe_goal_j'] and z['work_per_safe_goal_j'] is not None else None;act=sum(q.get('prediction_decisions',0)+q.get('probe_starts',0) for q in rows);ticks=z['critical_violation_ticks']-s['critical_violation_ticks'];mild=z['mild_crossings']-s['mild_crossings'];improved=wins>0 or ticks<0 or dt<=-.05*s['capped_time_s'] or mild>=2
    passed=bool(losses==0 and unsafe==0 and ticks<=0 and dt<=2 and wr is not None and wr<=1.05 and mild>=-1 and act>0 and improved and (stage=='replay' or z['qualified_90_zero']))
    return dict(method=rows[0]['method'],passes=passed,wins=wins,losses=losses,new_unsafe=unsafe,delta_ticks=ticks,delta_time_s=dt,work_ratio=wr,mild_delta=mild,activated=act,safe=z['safe'],n=z['n'],critical_ticks=z['critical_violation_ticks'],balanced_loss=z['balanced_loss'])
def report(g,out):
    ref={q['case_id']:q for q in g[C]};checks=[audit_pair(ref[q['case_id']],q) for n,rows in g.items() if n!=C for q in rows];require(all(all(v for k,v in q.items() if k not in ('case_id','reference','candidate')) for q in checks),'Combined Escape fairness mismatch');csvout(out/'combined_fairness.csv',checks);csvout(out/'combined_pairs.csv',[compare_pairs(g[C],x) for n,x in g.items() if n!=C]);csvout(out/'mobility_summary.csv',[dict(method=n,**summary(x),**{k:sum(q.get(k,0) for q in x) for k in ('prediction_decisions','probe_starts','probe_supported','probe_recoveries')}) for n,x in g.items()]);
    if 'active_probe' in g and 'matched_cap' in g:csvout(out/'probe_vs_cap.csv',[compare_pairs(g['matched_cap'],g['active_probe'])])
    if 'integrated_mobility' in g and 'mobility_deliberation' in g:csvout(out/'integrated_vs_deliberation.csv',[compare_pairs(g['mobility_deliberation'],g['integrated_mobility'])])
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['plan','calibrate','replay','screen','confirm','auto','pack'],default='auto');p.add_argument('--out',type=Path,required=True);p.add_argument('--jobs',type=int,default=2);p.add_argument('--timeout',type=int,default=900);p.add_argument('--screen-worlds',type=int,default=4);p.add_argument('--confirm-worlds',type=int,default=6);p.add_argument('--zip');a=p.parse_args();root=a.out.expanduser().resolve();require(1<=a.jobs<=8 and 3<=a.screen_worlds<=10 and 4<=a.confirm_worlds<=20,'Invalid budget')
    counts=dict(calibration=len(SEEDS)*len(TREATMENTS)*len(COMMANDS),replay=14*6,screen_max=17*a.screen_worlds*6,confirm_max=17*a.confirm_worlds*6);counts['maximum']=sum(counts.values());
    if a.stage=='plan':print(json.dumps(dict(counts=counts,calibration_treatments=TREATMENTS,commands=COMMANDS,profiles=[B,C,*CANDIDATES]),indent=2));return
    if a.stage=='pack':require(a.zip,'Need --zip');pack(root,a.zip);return
    r,prior,runtime=source_contract();safe_out(root,r);root.mkdir(parents=True,exist_ok=True);env=dict(runtime=runtime,native_sources=r['source_hashes'],package_sources=package_sources(),replay_sha=sha(E/'severe_replay.json'),previous_profiles_sha=sha(E/'escape_v2_profiles.json'));locked(root/'environment.json',env);locked(root/'mobility_protocol.json',dict(counts=counts,screen_seed=SCREEN,confirm_seed=CONFIRM,screen_worlds=a.screen_worlds,confirm_worlds=a.confirm_worlds,calibration_seeds=list(SEEDS),gate='calibration gate required; zero new unsafe and lost safe, no increase in critical ticks, <=2s and <=5% work increase, <=1 mild lost, activation and substantive gain; fresh/confirm zero critical and >=90% safe'))
    with (root/'campaign.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if a.stage in ('auto','calibrate'):
                model,passed=calibrate(root,r,a.jobs)
                if a.stage=='calibrate' or not passed:return
            cg=read(root/'calibration/calibration_gate.json');require(cg['passed'] and cg['model_sha']==sha(root/'calibration/model.json'),'No qualifying frozen calibration model');model=read(root/'calibration/model.json');bank=profiles(model);locked(root/'frozen_profiles.json',bank);previous=read(E/'escape_v2_screen_cases.json')+[q['case'] for q in replay()]
            if a.stage in ('auto','replay'):
                g=run_stage(root,r,env,'replay',[q['case'] for q in replay()],bank,a);verify_replay(g,root/'replay');report(g,root/'replay');gates=[gate(g[C],g[n],'replay') for n in CANDIDATES];csvout(root/'replay'/'promotion.csv',gates);locked(root/'replay_gate.json',gates);print('Replay passing:',[q['method'] for q in gates if q['passes']],flush=True)
                if a.stage=='replay' or not any(q['passes'] for q in gates):return
            if a.stage in ('auto','screen'):
                names=[q['method'] for q in read(root/'replay_gate.json') if q['passes']];require(names,'No replay improvement');controls=list(dict.fromkeys([B,C,*(['matched_cap','active_probe'] if any(n in names for n in ('active_probe','integrated_mobility')) else []),*(['mobility_deliberation'] if 'integrated_mobility' in names else []),*names]));cases=new_bank(r,SCREEN,a.screen_worlds,'mobility_screen',previous);g=run_stage(root,r,env,'screen',cases,{n:bank[n] for n in controls},a);report(g,root/'screen');gates=[gate(g[C],g[n],'screen') for n in names];csvout(root/'screen'/'promotion.csv',gates);eligible=[q for q in gates if q['passes']];winner=min(eligible,key=lambda q:(q['balanced_loss'],q['method']))['method'] if eligible else None;locked(root/'selection.json',dict(winner=winner,profile=bank[winner] if winner else None,screen_cases=cases,gates=gates));print('Selected:',winner,flush=True)
                if a.stage=='screen' or not winner:return
            if a.stage in ('auto','confirm'):
                sel=read(root/'selection.json');w=sel['winner'];require(w and sel['profile']==bank[w],'No frozen winner');react=read(E/'december_frozen_methods.json')['profiles'][R];rc={**copy.deepcopy(react),'escape_study':copy.deepcopy(bank[C]['escape_study'])};rm=copy.deepcopy(rc);flags=copy.deepcopy(bank[w]['mobility_prediction']);flags.pop('deliberation',None);rm['mobility_prediction']=flags
                # A deliberation-only winner has no shared change to Reactive. Retain its
                # identical profile as a named paired negative control; do not claim novelty from it.
                if not(flags.get('probe') or flags.get('cap_control')):rm=copy.deepcopy(rc)
                cases=new_bank(r,CONFIRM,a.confirm_worlds,'mobility_confirm',previous+sel['screen_cases']);g=run_stage(root,r,env,'confirm',cases,{B:bank[B],C:bank[C],w:bank[w],R:react,'reactive_combined':rc,'reactive_mobility':rm},a);report(g,root/'confirm');result=gate(g[C],g[w],'confirm');write(root/'confirmation.json',dict(winner=w,passes=result['passes'],against_combined=result,against_omr_b=compare_pairs(g[B],g[w]),cognitive=compare_pairs(g['reactive_mobility'],g[w]),shared=compare_pairs(g['reactive_combined'],g['reactive_mobility']),note='Reactive receives only shared probe/cap, not OMR-specific deliberation. No field safety certification.'));print('Confirmation:',result['passes'],flush=True)
        finally:
            if a.zip:pack(root,a.zip)
if __name__=='__main__':main()
