#!/usr/bin/env python3
"""Severe-sand prevention: targeted replay, gated fresh screen, frozen confirmation."""
import argparse, ast, copy, fcntl, json
from pathlib import Path
from next_study import run_stage,new_bank,pack,B,R,E
from focused_study import source_contract,locked
from run_study import read,write,require,csvout,sha
from run_campaign import safe_out,package_sources
from benchmark_metrics import summary,compare_pairs,audit_pair
C='combined_escape'; N='reserve_checkpoint'; SCREEN=27081000; CONFIRM=28081000

def profiles():
    archived=read(E/'escape_v2_profiles.json');base=archived[B];combined=archived[C];f=read(E/'december_frozen_methods.json')['profiles'];require(base==f[B],'OMR-B changed')
    no=copy.deepcopy(combined);no['escape_study']['forward']=False
    return {B:copy.deepcopy(base),C:copy.deepcopy(combined),N:no,**{n:{**copy.deepcopy(no),'prevention':v} for n,v in {
        'fixed_speed':{'speed':'fixed'},'adaptive_speed':{'speed':'adaptive'},'progress_contract':{'contract':True},'local_severity':{'local':True},'integrated_prevention':{'speed':'adaptive','contract':True,'local':True}}.items()}}

def replay():return read(E/'severe_replay.json')
def gate(base,cand,stage):
    x={q['case_id']:q for q in base};y={q['case_id']:q for q in cand};require(x.keys()==y.keys(),'Unmatched data')
    a=summary(base);b=summary(cand);wins=sum(not x[k]['safe'] and y[k]['safe'] for k in x);losses=sum(x[k]['safe'] and not y[k]['safe'] for k in x);new_unsafe=sum(not x[k]['unsafe'] and y[k]['unsafe'] for k in x)
    dt=b['capped_time_s']-a['capped_time_s'];wr=b['work_per_safe_goal_j']/a['work_per_safe_goal_j'] if a['work_per_safe_goal_j'] and b['work_per_safe_goal_j'] is not None else None
    activation=sum(q.get('speed_cap_events',0)+q.get('contract_requests',0)+q.get('local_contact_updates',0) for q in cand)
    improvement=(wins>losses or b['critical_violation_ticks']<a['critical_violation_ticks'] or dt<=-.05*a['capped_time_s'] or b['mild_crossings']>=a['mild_crossings']+2)
    common=(new_unsafe==0 and losses==0 and wr is not None and wr<=1.05 and dt<=2 and b['mild_crossings']>=a['mild_crossings']-1 and improvement and (activation>0 or cand[0]['method']==N))
    # Replay is diagnostic; a partial reduction can earn fresh screening, never promotion.
    passed=common and (stage=='replay' or (b['qualified_90_zero'] and b['critical_violation_ticks']==0))
    # A behaviorally non-inferior removal is useful as a screening control.
    if stage=='replay' and cand[0]['method']==N:
        passed=bool(new_unsafe==0 and losses==0 and b['critical_violation_ticks']<=a['critical_violation_ticks'] and wr is not None and wr<=1.05 and dt<=2 and b['mild_crossings']>=a['mild_crossings']-1)
    return dict(method=cand[0]['method'],passes=passed,wins=wins,losses=losses,new_unsafe=new_unsafe,activated=activation,safe=b['safe'],n=b['n'],unsafe=b['unsafe_missions'],critical_ticks=b['critical_violation_ticks'],delta_ticks=b['critical_violation_ticks']-a['critical_violation_ticks'],delta_time_s=dt,work_ratio=wr,mild_delta=b['mild_crossings']-a['mild_crossings'],balanced_loss=b['balanced_loss'])

def verify_replay(g,out):
    lookup={q['case']['id']:q['expected'] for q in replay()};checks=[]
    for name in (B,C):
        for r in g[name]:
            e=lookup[r['case_id']][name];ok=all(r[k]==(e[k]=='True') for k in ('safe','unsafe','success')) and r['violations']==int(e['violations']) and r['terminal_mechanism']==e['terminal_mechanism'] and all(abs(r[k]-float(e[k]))<=tol for k,tol in [('time_s',.11),('distance_m',.15),('work_j',25.)]) and r['sensor_contract']==ast.literal_eval(e['sensor_contract'])
            checks.append(dict(method=name,case_id=r['case_id'],passed=ok))
    csvout(out/'replay_audit.csv',checks);require(len(checks)==2*len(lookup) and all(q['passed'] for q in checks),'Frozen baseline replay mismatch; inspect before selection')

def extra_report(g,out):
    checks=[];pairs=[];ref={r['case_id']:r for r in g[C]}
    for n,rows in g.items():
        if n==C:continue
        checks.extend(audit_pair(ref[r['case_id']],r) for r in rows);pairs.append(compare_pairs(g[C],rows))
    require(all(all(v for k,v in q.items() if k not in ('case_id','reference','candidate')) for q in checks),'Combined-reference fairness failure')
    csvout(out/'combined_fairness.csv',checks);csvout(out/'combined_pairs.csv',pairs)
    ablations=[]
    for ref,cand in [(N,'adaptive_speed'),(N,'progress_contract'),(N,'local_severity'),(N,'integrated_prevention'),('fixed_speed','adaptive_speed')]:
        if ref in g and cand in g:ablations.append(compare_pairs(g[ref],g[cand]))
    csvout(out/'component_pairs.csv',ablations)
    csvout(out/'prevention_summary.csv',[dict(method=n,**summary(rows),**{k:sum(q.get(k,0) for q in rows) for k in ('speed_cap_events','contract_requests','contract_no_anchor','local_contact_updates')}) for n,rows in g.items()])

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('plan','replay','screen','confirm','auto','pack'),default='auto');p.add_argument('--out',type=Path,required=True);p.add_argument('--jobs',type=int,default=2);p.add_argument('--screen-worlds',type=int,default=4);p.add_argument('--confirm-worlds',type=int,default=6);p.add_argument('--timeout',type=int,default=900);p.add_argument('--zip');a=p.parse_args();root=a.out.expanduser().resolve();bank=profiles();cases=[q['case'] for q in replay()];counts=dict(replay=len(cases)*len(bank),screen_max=17*a.screen_worlds*len(bank),confirm_max=17*a.confirm_worlds*6);counts['maximum']=sum(counts.values())
    require(1<=a.jobs<=8 and 3<=a.screen_worlds<=10 and 4<=a.confirm_worlds<=25,'Invalid budget')
    if a.stage=='plan':print(json.dumps(dict(counts=counts,profiles=list(bank),replay_original_indices=[q['original_index'] for q in replay()]),indent=2));return
    if a.stage=='pack':require(a.zip,'Need --zip');pack(root,a.zip);return
    r,prior,runtime=source_contract();safe_out(root,r);root.mkdir(parents=True,exist_ok=True);env=dict(runtime=runtime,native_sources=r['source_hashes'],package_sources=package_sources(),replay_sha=sha(E/'severe_replay.json'),previous_screen_sha=sha(E/'escape_v2_screen_cases.json'),previous_profiles_sha=sha(E/'escape_v2_profiles.json'));locked(root/'environment.json',env);locked(root/'protocol.json',dict(profiles=bank,counts=counts,screen_seed=SCREEN,confirm_seed=CONFIRM,screen_worlds=a.screen_worlds,confirm_worlds=a.confirm_worlds,gate='no new unsafe, no lost safe mission, <=2s time increase, <=5% work increase, <=1 mild crossing lost; fresh zero violations and >=90% safe'))
    previous=read(E/'escape_v2_screen_cases.json')
    with (root/'campaign.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if a.stage in ('replay','auto'):
                g=run_stage(root,r,env,'replay',cases,bank,a);verify_replay(g,root/'replay');extra_report(g,root/'replay');gates=[gate(g[C],g[n],'replay') for n in bank if n not in (B,C)];csvout(root/'replay'/'promotion.csv',gates);locked(root/'replay_gate.json',gates);print('Replay passing:',[q['method'] for q in gates if q['passes']],flush=True)
                if a.stage=='replay' or not any(q['passes'] for q in gates):return
            if a.stage in ('screen','auto'):
                names=[q['method'] for q in read(root/'replay_gate.json') if q['passes']];require(names,'No replay improvement');screen=new_bank(r,SCREEN,a.screen_worlds,'prevention_screen',previous);controls=list(dict.fromkeys([B,C,N,*(['fixed_speed'] if 'adaptive_speed' in names or 'integrated_prevention' in names else []),*names]));g=run_stage(root,r,env,'screen',screen,{n:bank[n] for n in controls},a);extra_report(g,root/'screen');gates=[gate(g[C],g[n],'screen') for n in names];csvout(root/'screen'/'promotion.csv',gates);eligible=[q for q in gates if q['passes']];winner=min(eligible,key=lambda q:(q['balanced_loss'],q['method']))['method'] if eligible else None;locked(root/'selection.json',dict(winner=winner,profile=bank[winner] if winner else None,screen_cases=screen,results=gates));print('Selected:',winner,flush=True)
                if a.stage=='screen' or not winner:return
            if a.stage in ('confirm','auto'):
                sel=read(root/'selection.json');w=sel['winner'];require(w and sel['profile']==bank[w],'No frozen candidate');react=read(E/'december_frozen_methods.json')['profiles'][R];matched=lambda n:{**copy.deepcopy(react),**{k:copy.deepcopy(bank[n][k]) for k in ('escape_study','prevention') if k in bank[n]}};confirm=new_bank(r,CONFIRM,a.confirm_worlds,'prevention_confirm',previous+sel['screen_cases']);g=run_stage(root,r,env,'confirm',confirm,{B:bank[B],C:bank[C],w:bank[w],R:react,'reactive_combined':matched(C),'reactive_prevention':matched(w)},a);extra_report(g,root/'confirm');result=gate(g[C],g[w],'confirm');write(root/'confirmation.json',dict(candidate=w,passes=result['passes'],against_combined=result,against_original=compare_pairs(g[B],g[w]),cognitive=compare_pairs(g['reactive_prevention'],g[w]),shared_improvement=compare_pairs(g['reactive_combined'],g['reactive_prevention']),note='No post-confirmation selection. No field safety certification.'));print('Confirmation:',result['passes'],flush=True)
        finally:
            if a.zip:pack(root,a.zip)
if __name__=='__main__':main()
