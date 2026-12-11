#!/usr/bin/env python3
"""Run from frozen OMR source roots. Diagnostic replay -> fresh screening -> frozen confirmation.
No ROS or external learned competitor is needed. Valid failures are retained.
"""
import argparse, concurrent.futures as cf, copy, hashlib, json, math, os, statistics, time, zipfile, fcntl, ast
from pathlib import Path
from collections import Counter
from focused_study import source_contract, preflight, execute, locked
from run_study import read,write,require,csvout,sha,new_cases
from run_campaign import make_design,write_manifest,package_sources,digest,safe_out
from report_campaign import folder
from benchmark_metrics import normalize,summary,compare_pairs,audit_pair
from diagnostics import first_divergence

HERE=Path(__file__).resolve().parent; E=HERE/'protocols'; B='omr_b'; R='reactive_matched'
MODES={'scheduled_anchor':dict(schedule=True),'reserve_aware':dict(schedule=True,reserve=True),'forward_exit':dict(forward=True),'reverse_checkpoint':dict(checkpoint=True),'combined_escape':dict(schedule=True,reserve=True,forward=True,checkpoint=True)}
SCREEN_SEED=25081000; CONFIRM_SEED=26081000

def profiles():
    frozen=read(E/'december_frozen_methods.json')['profiles'];b=copy.deepcopy(frozen[B]);r=copy.deepcopy(frozen[R]);require(b==read(E/'omr_b.json'),'Archived OMR-B drift')
    return {B:b,R:r,**{n:{**copy.deepcopy(b),'escape_study':copy.deepcopy(v)} for n,v in MODES.items()}}

def counts(sw,cw):return dict(pilot=12*6,screen=17*sw*6,confirm=17*cw*4,total=72+102*sw+68*cw)

def replay_cases():return [q['case'] for q in read(E/'december_replay.json')]

def new_bank(r,seed,n,tag,extra=()):
    refs=[]
    for p in ('december_seen_design.json','december_unseen_design.json','previous_screen_design.json','previous_confirm_design.json'):
        refs+=read(E/p)['cases']
    seen=read(E/'seen_cases.json');refs+=seen['development']+seen['calibration']+read(E/'pilot_training_design.json')['cases']+r['cases']+list(extra)
    blocked=set(c['seed'] for c in refs);hashes=set(c['physical_sha256'] for c in refs)
    for p in ('excluded_worlds.json','prior_worlds.json'):
        x=read(E/p);blocked.update(x['seeds']);hashes.update(x['physical_sha256'])
    for start,count in [(1981000,25),(3981000,25),(7081000,3),(8081000,5),(9081000,10),(18081000,100),(20081000,2),(21081000,100),(22081000,6),(22181000,2),(23081000,100)]:blocked.update(range(start,start+count))
    base=new_cases(r,seed,n);require(not blocked&{c['seed'] for c in base},'Seed overlap');require(not hashes&{c['physical_sha256'] for c in base},'Physical overlap')
    # Sensor seeds shared by visible/hidden physical twins. No result-dependent selection.
    used={c['sensor_seed'] for c in refs};assigned={};out=[]
    for c in base:
        c=copy.deepcopy(c);key=(c['seed'],c['physical_sha256']);k=0
        if key not in assigned:
            while True:
                s=int(hashlib.sha256(f'escape-v1:{tag}:{key}:{k}'.encode()).hexdigest()[:8],16);k+=1
                if s not in used:break
            assigned[key]=s;used.add(s)
        c['base_case_id']=c['id'];c['id']=hashlib.sha256(f'escape-v1:{tag}:{c["id"]}'.encode()).hexdigest()[:16];c['sensor_seed']=assigned[key];c['cohort']=tag;c['repeat']=0
        if c.get('entry'):c['entry'].update(id=c['id'],sensor_seed=c['sensor_seed'],noise_repeat=0)
        out.append(c)
    require(len(out)==17*n and len({c['id'] for c in out})==len(out),'Unbalanced bank');return out

def task(out,d,m,i,n,timeout):
    f=folder(out,i,d['cases'][i],n);cache=f/'escape_receipt.json'
    if cache.exists():
        q=read(cache);require(q['manifest_id']==m['manifest_id'] and q['result_sha']==sha(f/'result.json') and q['trace_sha']==sha(f/'trace.json') and q['row_sha']==sha(f/'escape_metrics.json'),'Cache integrity failure: '+str(f));return read(f/'escape_metrics.json')
    metric,mode=execute(out,d,m,i,n,timeout);z=read(f/'result.json');tr=read(f/'trace.json');a=z['result'];c=d['cases'][i]
    require(z['simulator_sha256']==d['source_hashes']['new:omr/sim.py'],'Physics source mismatch')
    row=normalize(tr,dict(success=a['success'],failure=a.get('failure'),time_s=a['time'],distance_m=a['distance'],work_j=a['energy']['positive_work_j'],hazard_s=a['hazard_time'],violations=a['violations'],max_roll_deg=a.get('max_roll',0.),terminal_mechanism=metric['terminal_mechanism']),c,n,case_index=i,source=digest(m['profiles'][n]),simulation_sha=z['simulator_sha256'])
    require(row['safe']==bool(z['safe']),'Safe metric mismatch')
    ev=tr['audit'].get('escape_events',[]);opts=tr['audit'].get('anchor_options',[]);log=tr['log']['diagnostics']
    # Preserve per-event detailed diagnostic evidence without exporting multi-GB raw traces.
    csvout(f/'escape_events.csv',ev);write(f/'anchor_options.json',opts)
    event_names=Counter(q['event'] for q in ev);rev=[q for q in log if q['final_command'][0]<-.05];body=[float(q['proprio']['v']) for q in rev]
    row.update(retreats=int(a['n_mobility_returns']),retreats_completed=int(a['n_mobility_returns_completed']),strategic_returns=int(a['n_reverts']),reserve_releases=event_names['reserve_release'],forward_starts=event_names['forward_start'],forward_firm_exits=event_names['forward_confirmed_firm'],forward_aborts=sum(v for k,v in event_names.items() if k.startswith('forward_abort')),reverse_checkpoints=event_names['reverse_checkpoint'],scheduled_anchor_requests=sum(x['phase']=='actual_request' for x in opts),scheduled_anchor_selected=sum(x['phase']=='actual_request' and x['selected'] is not None for x in opts),mean_reverse_body_speed=float(statistics.mean(body)) if body else None,cohort=c.get('cohort','replay'),terminal_speed=float(log[-1]['proprio']['v']),terminal_slip=float(log[-1]['proprio']['slip_ema']))
    # Record actual final-tick native anchor decision and return-controller telemetry.
    write(f/'terminal_context.json',dict(result=a['mobility'],last_ticks=log[-20:],escape_events=ev,anchor_options=opts))
    pe=tr['audit'].get('prevention_events',[]);csvout(f/'prevention_events.csv',pe)
    row.update(speed_cap_events=sum(x['event']=='speed_cap' for x in pe),contract_requests=sum(x['event']=='contract_recovery_request' for x in pe),contract_no_anchor=sum(x['event']=='contract_no_feasible_anchor' for x in pe),local_contact_updates=sum(x['event']=='local_contact' for x in pe))
    # Truth is used only after execution, for evaluation. Include pre-contact and
    # post-contact samples for each unsafe episode, and complete replay traces.
    crit=row.get('first_critical');ct=crit.get('t') if isinstance(crit,dict) else None
    # Retrospective timing only: the evaluator never supplies these values to the policy.
    first_signal=next((float(q['pre_t']) for q in log if q['proprio'].get('slip_valid') and 0<=q['proprio'].get('slip_age_s',99)<=.21 and q['proprio']['v_wheel']>=.4 and q['proprio']['slip']>=.25),None)
    first_soft=next((float(q['post_t']) for j,q in enumerate(log) if tr['log']['soft_gt'][j]>.15),None)
    row.update(first_raw_contact_signal_s=first_signal,first_soft_sample_s=first_soft,first_critical_s=ct,signal_lead_to_critical_s=None if ct is None or first_signal is None else ct-first_signal)
    ticks=[]
    for j,q in enumerate(log):
        if out.name!='replay' and (ct is None or abs(float(q['post_t'])-ct)>4.):continue
        p=q['proprio'];ticks.append(dict(t_pre=q['pre_t'],t_post=q['post_t'],x=q['post_xy'][0],y=q['post_xy'][1],command_v=q['final_command'][0],command_w=q['final_command'][1],body_v=p['v'],wheel_v=p['v_wheel'],slip=p['slip'],slip_ema=p['slip_ema'],slip_valid=p.get('slip_valid'),slip_age_s=p.get('slip_age_s'),yaw_rate=p.get('yaw_rate'),roll=p.get('roll'),pitch=p.get('pitch'),soft_truth=tr['log']['soft_gt'][j],state=q['mobility']['state']))
    csvout(f/'contact_trace.csv',ticks)
    pred=tr['audit'].get('prediction_events',[]);csvout(f/'prediction_events.csv',pred)
    row.update(prediction_decisions=sum(x['event']=='prediction_deliberation' for x in pred),probe_starts=sum(x['event']=='probe_start' for x in pred),probe_supported=sum(x['event']=='probe_end' and x.get('reason')=='measured_progress_supported' for x in pred),probe_recoveries=sum(x['event']=='probe_checked_recovery' for x in pred))
    # Only post-contact signals count toward contact-relative lead; raw startup signal is retained separately.
    relevant=next((float(q['pre_t']) for q in log if first_soft is not None and q['pre_t']>=first_soft-1e-8 and q['proprio'].get('slip_valid') and 0<=q['proprio'].get('slip_age_s',99)<=.21 and q['proprio']['v_wheel']>=.4 and q['proprio']['slip']>=.25),None)
    row.update(first_post_contact_raw_signal_s=relevant,post_contact_signal_lead_s=None if ct is None or relevant is None else ct-relevant)
    model=next((p['mobility_prediction']['model'] for p in m['profiles'].values() if p.get('mobility_prediction')),None)
    if model is not None:
        from traction_model import Window,predict,examples
        w=Window();forecast=[];previous=(0.,0.);observations=[]
        for j,q in enumerate(log):
            t=float(q['pre_t']);p=q['proprio'];soft=float(tr['log']['soft_gt'][j]);observations.append(dict(t=t,p=p,previous=list(previous),soft_truth=soft));x=w.add(t,p,previous);previous=q['final_command']
            if x is not None:forecast.append(dict(t=t,risk=predict(model,x),body_ratio=float(x[1]),slip=float(x[3]),current_command=float(x[0]),post_soft_truth=soft,state=q['mobility']['state']))
        csvout(f/'forecast_trace.csv',forecast)
        relevant_prediction=next((x['t'] for x in forecast if first_soft is not None and x['t']>=first_soft-1e-8 and x['risk']>=model['threshold']),None)
        evals=examples(observations);row.update(forecast_windows=len(forecast),held_command_eval_windows=len(evals),first_post_contact_prediction_s=relevant_prediction,prediction_lead_s=None if ct is None or relevant_prediction is None else ct-relevant_prediction)
    from transition_nav_metrics import analyze as transition_analyze
    transition_analyze(tr,row,f,m['profiles'][n])
    write(f/'escape_metrics.json',row);write(cache,dict(manifest_id=m['manifest_id'],result_sha=sha(f/'result.json'),trace_sha=sha(f/'trace.json'),row_sha=sha(f/'escape_metrics.json')));return row

def audit(rows,names):
    groups={n:[r for r in rows if r['method']==n] for n in names}; checks=[]
    for n in names[1:]:
        base={q['case_id']:q for q in groups[B]};checks.extend(audit_pair(base[q['case_id']],q) for q in groups[n] if q['case_id'] in base)
    return checks

def report(out,rows,names,expected):
    rows=sorted(rows,key=lambda q:(q['case'],q['method']));csvout(out/'comparison.csv',rows)
    grouped={n:[q for q in rows if q['method']==n] for n in names};ss=[];pairs=[]
    for n,g in grouped.items():
        if not g:continue
        for condition in ['ALL']+sorted({q['condition'] for q in g}):
            rr=g if condition=='ALL' else [q for q in g if q['condition']==condition]
            ss.append(dict(method=n,condition=condition,**summary(rr),**{k:sum(q[k] for q in rr) for k in ('retreats','retreats_completed','strategic_returns','reserve_releases','forward_starts','forward_firm_exits','forward_aborts','reverse_checkpoints','scheduled_anchor_selected')}))
        base={q['case_id']:q for q in grouped[B]};cand={q['case_id']:q for q in g};keys=sorted(base.keys()&cand.keys())
        if n!=B and keys:pairs.append(compare_pairs([base[k] for k in keys],[cand[k] for k in keys]))
    csvout(out/'summary.csv',ss);csvout(out/'paired.csv',pairs);csvout(out/'failure_cases.csv',[q for q in rows if not q['safe']]);checks=audit(rows,names);csvout(out/'fairness_audit.csv',checks)
    breakdown=Counter((q['method'],q['condition'],q['terminal_mechanism']) for q in rows if not q['safe']);csvout(out/'failure_breakdown.csv',[dict(method=k[0],condition=k[1],terminal=k[2],n=v) for k,v in sorted(breakdown.items())])
    pairs_detail=[];div=[];design=read(out/'design.json')
    base={q['case_id']:q for q in grouped[B]}
    for n in names[1:]:
        for y in grouped[n]:
            x=base.get(y['case_id'])
            if x is None:continue
            i=y['case'];c=design['cases'][i];f=folder(out,i,c,n);bf=folder(out,i,c,B)
            a=first_divergence(read(bf/'timeline.json'),read(f/'timeline.json'))
            cmd=a['first_command_difference'];separation=a['first_pose_separation'];evt=a['first_event_difference']
            pairs_detail.append(dict(case_id=y['case_id'],case=i,world=y['seed'],condition=y['condition'],candidate=n,baseline_safe=x['safe'],candidate_safe=y['safe'],baseline_terminal=x['terminal_mechanism'],candidate_terminal=y['terminal_mechanism'],baseline_violations=x['violations'],candidate_violations=y['violations'],delta_capped_s=y['capped_time_s']-x['capped_time_s'],delta_work_j=y['work_j']-x['work_j'],delta_distance_m=y['distance_m']-x['distance_m'],delta_retreats=y['retreats']-x['retreats'],baseline_mild_crossing=x['distinct_mild_safe_crossing_no_reverse'],candidate_mild_crossing=y['distinct_mild_safe_crossing_no_reverse'],forward_starts=y['forward_starts'],forward_firm_exits=y['forward_firm_exits'],reverse_checkpoints=y['reverse_checkpoints'],reserve_releases=y['reserve_releases'],first_command_difference_s=None if cmd is None else cmd['t_s'],first_pose_separation_s=None if separation is None else separation['t_s'],first_event_difference_s=None if evt is None else evt['t_s']))
            if cmd is not None or evt is not None:div.append(dict(case_id=y['case_id'],candidate=n,**a))
    csvout(out/'paired_missions.csv',pairs_detail);write(out/'first_divergences.json',div)
    ok=all(all(v for k,v in x.items() if k not in ('case_id','reference','candidate')) for x in checks);require(ok,'Fairness audit failed')
    write(out/'status.json',dict(completed=len(rows),expected=expected,complete=len(rows)==expected,fairness_passed=ok,matched_checks=len(checks)))
    lines=['# Escape-feasibility study','',f'{len(rows)}/{expected} episodes. Fairness comparisons: {len(checks)}; passed={ok}.','', '| Method | Safe | Unsafe | Critical ticks | Capped time | Work/delivery kJ | Retreats | Confirmed forward exits |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for q in ss:
        if q['condition']=='ALL':lines.append(f"| {q['method']} | {q['safe']}/{q['n']} | {q['unsafe_missions']} | {q['critical_violation_ticks']} | {q['capped_time_s']:.2f} | {q['work_per_safe_goal_j']/1000 if q['work_per_safe_goal_j'] is not None else float('nan'):.2f} | {q['retreats']} | {q['forward_firm_exits']} |")
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    return grouped

def replay_check(grouped,out):
    expected={q['case']['id']:q['expected'] for q in read(E/'december_replay.json')};records=[]
    for q in grouped[B]:
        e=expected[q['case_id']];numeric=all(abs(float(q[k])-float(e[k]))<=tol for k,tol in [('time_s',.11),('distance_m',.15),('work_j',25.)]);same=q['safe']==(e['safe']=='True') and q['unsafe']==(e['unsafe']=='True') and q['violations']==int(e['violations']) and q['terminal_mechanism']==e['terminal_mechanism']
        sensors=q['sensor_contract']==ast.literal_eval(e['sensor_contract']);records.append(dict(case=q['case_id'],outcome_match=same,numerical_match=numeric,sensor_contract_match=sensors,passed=same and numeric and sensors))
    csvout(out/'replay_audit.csv',records);require(all(q['passed'] for q in records) and len(records)==12,'Frozen OMR-B replay mismatch; investigate before interpreting candidates')

def compare_gate(base,cand,pilot=False):
    a={q['case_id']:q for q in base};b={q['case_id']:q for q in cand};require(a.keys()==b.keys(),'Incomplete pair bank')
    sb=summary(base);sc=summary(cand);wins=sum(not a[k]['safe'] and b[k]['safe'] for k in a);losses=sum(a[k]['safe'] and not b[k]['safe'] for k in a);new_unsafe=sum(not a[k]['unsafe'] and b[k]['unsafe'] for k in a)
    benign={'nominal:visible','stress:firm_crest','stress:mild_shortcut','ladder:mild_wide','ladder:mild_narrow','ladder:mild_hidden'};benign_loss=sum(a[k]['condition'] in benign and a[k]['safe'] and not b[k]['safe'] for k in a)
    dt=sc['capped_time_s']-sb['capped_time_s'];work_ratio=sc['work_per_safe_goal_j']/sb['work_per_safe_goal_j'] if sc['work_per_safe_goal_j'] is not None and sb['work_per_safe_goal_j'] else None
    activated=sum(q['reserve_releases']+q['forward_starts']+q['scheduled_anchor_selected']+q['reverse_checkpoints'] for q in cand)
    improvement=wins>losses or dt<=-.05*sb['capped_time_s'] or sc['mild_crossings']>=sb['mild_crossings']+2
    common=(sc['unsafe_missions']==0 and sc['critical_violation_ticks']==0 and new_unsafe==0 and benign_loss==0 and wins>=losses and activated>0 and improvement)
    passes=common and (pilot or (sc['qualified_90_zero'] and dt<=2 and work_ratio is not None and work_ratio<=1.05 and sc['mild_crossings']>=sb['mild_crossings']-1))
    return dict(method=cand[0]['method'],passes=passes,wins=wins,losses=losses,new_unsafe=new_unsafe,benign_losses=benign_loss,activated=activated,delta_time_s=dt,work_ratio=work_ratio,mild_crossing_delta=sc['mild_crossings']-sb['mild_crossings'],safe=sc['safe'],n=sc['n'],unsafe=sc['unsafe_missions'],critical_ticks=sc['critical_violation_ticks'],qualified=sc['qualified_90_zero'],balanced_loss=sc['balanced_loss'])

def run_stage(root,r,env,tag,cases,bank,args,observer_check=None):
    out=root/tag;d=make_design(r,cases,'Recovery feasibility: '+tag);m=dict(family='escape_feasibility_v1',maps=False,profiles=bank,methods=list(bank),environment=digest(env),source_hashes=package_sources());write_manifest(out,d,m);preflight(out,d,m,args.timeout)
    names=list(bank);tasks=[(i,n) for i in range(len(cases)) for n in names];rows=[];errors=[];t0=time.monotonic();print(f'{tag}: {len(cases)} cases x {len(names)} profiles = {len(tasks)} episodes',flush=True)
    batches=[tasks] if observer_check is None else [[(i,n) for i,n in tasks if n in (B,'combined_escape','prediction_observer')],[(i,n) for i,n in tasks if n not in (B,'combined_escape','prediction_observer')]]
    for phase,batch in enumerate(batches):
        with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futures={ex.submit(task,out,d,m,i,n,args.timeout):(i,n) for i,n in batch}
            for future in cf.as_completed(futures):
                i,n=futures[future]
                try:q=future.result();rows.append(q);print(f'{tag} [{len(rows)}/{len(tasks)}] {i:04} {n} safe={q["safe"]} {q["terminal_mechanism"]} time={q["time_s"]:.1f} escape={q["forward_firm_exits"]}/{q["forward_starts"]}',flush=True)
                except Exception as exc:errors.append(dict(case=i,method=n,error=repr(exc)));print('ERROR',i,n,repr(exc),flush=True)
                if len(rows)%10==0 or errors:write(out/'progress.json',dict(completed=len(rows),expected=len(tasks),errors=len(errors),elapsed_s=time.monotonic()-t0))
        if observer_check is not None and phase==0:
            require(not errors and len(rows)==len(batch),'Incomplete observer phase; inspect logs and resume')
            observer_check({n:[q for q in rows if q['method']==n] for n in (B,'combined_escape','prediction_observer')},out)
    write(out/'errors.json',errors);grouped=report(out,rows,names,len(tasks));require(not errors and len(rows)==len(tasks),'Incomplete stage; inspect worker logs and resume')
    require(len(audit(rows,names))==len(cases)*(len(names)-1),'Incomplete paired audit')
    return grouped

def pack(root,path):
    target=Path(path).expanduser().resolve();target.parent.mkdir(parents=True,exist_ok=True);require(root not in target.parents,'Result ZIP must be outside the study directory');tmp=target.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p==target:continue
            rel=p.relative_to(root)
            if 'cases' in rel.parts:
                if p.name not in ('escape_events.csv','anchor_options.json','terminal_context.json','escape_metrics.json','explanation.md','actions.csv','worker.log','prevention_events.csv','contact_trace.csv','prediction_events.csv','forecast_trace.csv','transition_events.csv','transition_forecast.csv'):continue
                # Diagnostic replays retain detailed evidence for every arm; fresh
                # banks export detail for failures or actual mechanism activation.
                if rel.parts[0] not in ('pilot','replay'):
                    met=p.parent/'escape_metrics.json'
                    if not met.exists():
                        if p.name=='worker.log':z.write(p,rel)
                        continue
                    q=read(met)
                    if q['safe'] and not(q['forward_starts'] or q['reserve_releases'] or q['reverse_checkpoints'] or q.get('speed_cap_events') or q.get('contract_requests') or q.get('local_contact_updates') or q.get('prediction_decisions') or q.get('probe_starts') or q.get('transition_windows') or q.get('speed_cap_ticks')):continue
            if p.name.endswith('.lock') or p.name=='run.log':continue
            z.write(p,rel)
    os.replace(tmp,target)
    print('Packed',target,flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=('plan','pilot','screen','confirm','auto','pack'),default='auto');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--jobs',type=int,default=2);ap.add_argument('--screen-worlds',type=int,default=3);ap.add_argument('--confirm-worlds',type=int,default=6);ap.add_argument('--timeout',type=int,default=900);ap.add_argument('--zip');a=ap.parse_args();require(1<=a.jobs<=8 and 2<=a.screen_worlds<=10 and 3<=a.confirm_worlds<=25,'Invalid experiment budget');root=a.out.expanduser().resolve()
    if a.stage=='plan':print(json.dumps(counts(a.screen_worlds,a.confirm_worlds),indent=2));return
    if a.stage=='pack':require(a.zip,'--zip required');pack(root,a.zip);return
    r,prior,runtime=source_contract();safe_out(root,r);root.mkdir(parents=True,exist_ok=True);bank=profiles();env=dict(runtime=runtime,native_sources=r['source_hashes'],package_sources=package_sources(),replay_sha=sha(E/'december_replay.json'),frozen_sha=sha(E/'december_frozen_methods.json'));locked(root/'environment.json',env);locked(root/'protocol.json',dict(screen_seed=SCREEN_SEED,confirm_seed=CONFIRM_SEED,screen_worlds=a.screen_worlds,confirm_worlds=a.confirm_worlds,counts=counts(a.screen_worlds,a.confirm_worlds),profiles=bank,selection='pilot and fresh screen gates; no reselection on confirmation'))
    with (root/'campaign.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if a.stage in ('pilot','auto'):
                g=run_stage(root,r,env,'pilot',replay_cases(),{n:bank[n] for n in (B,*MODES)},a);replay_check(g,root/'pilot');p=[compare_gate(g[B],g[n],True) for n in MODES];csvout(root/'pilot'/'promotion.csv',p);locked(root/'pilot_gate.json',dict(passed=any(q['passes'] for q in p),results=p));print('Pilot gate:',read(root/'pilot_gate.json')['passed'],flush=True)
                if a.stage=='pilot' or not any(q['passes'] for q in p):return
            if a.stage in ('screen','auto'):
                require(read(root/'pilot_gate.json')['passed'],'Pilot did not demonstrate an improvement; do not launch broad sweep');passed_names=[q['method'] for q in read(root/'pilot_gate.json')['results'] if q['passes']];cases=new_bank(r,SCREEN_SEED,a.screen_worlds,'screen');g=run_stage(root,r,env,'screen',cases,{n:bank[n] for n in (B,*passed_names)},a);p=[compare_gate(g[B],g[n]) for n in passed_names];csvout(root/'screen'/'promotion.csv',p)
                eligible=[q for q in p if q['passes'] and next(x for x in read(root/'pilot_gate.json')['results'] if x['method']==q['method'])['passes']];winner=min(eligible,key=lambda q:(q['balanced_loss'],q['method']))['method'] if eligible else None
                locked(root/'selection.json',dict(winner=winner,profile=bank[winner] if winner else None,results=p,screen_cases=cases));print('Frozen candidate:',winner,flush=True)
                if a.stage=='screen' or winner is None:return
            if a.stage in ('confirm','auto'):
                sel=read(root/'selection.json');winner=sel['winner'];require(winner and sel['profile']==bank[winner],'No promoted frozen candidate');newr={**copy.deepcopy(bank[R]),'escape_study':copy.deepcopy(bank[winner]['escape_study'])};cases=new_bank(r,CONFIRM_SEED,a.confirm_worlds,'confirm',sel['screen_cases']);g=run_stage(root,r,env,'confirm',cases,{B:bank[B],R:bank[R],winner:bank[winner],'reactive_with_escape':newr},a);p=compare_gate(g[B],g[winner]);cognitive=compare_pairs(g['reactive_with_escape'],g[winner]);shared=compare_pairs(g[R],g['reactive_with_escape']);write(root/'confirmation.json',dict(candidate=winner,passes=p['passes'],improvement=p,cognitive_contrast=cognitive,shared_recovery_contrast=shared,note='No post-confirmation reselection. Simulation-only; conservative estimated return time is not a safety guarantee.'));print('Confirmation promotion:',p['passes'],flush=True)
        finally:
            if a.zip:pack(root,a.zip)
if __name__=='__main__':main()
