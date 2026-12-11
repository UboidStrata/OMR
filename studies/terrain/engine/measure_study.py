#!/usr/bin/env python3
"""479 matched simulation episodes: intervention evidence rather than threshold sweep.
Run from the same frozen native simulator environment as focused_study.
"""
import argparse,copy,json,math,os,sys,zipfile
from study_runtime import recorded
from pathlib import Path
from collections import Counter
import numpy as np
import focused_study as fs
from run_study import read,write,require,csvout
from run_campaign import digest,package_sources,safe_out
from report_campaign import folder
from focused_profiles import BASES
HERE=Path(__file__).resolve().parent
B=BASES[1];R='selected_reactive';REPLAY=[19,31,38,44]
fs.SCREEN_SEED=16081000;fs.FINAL_SEED=17081000;fs.SCREEN_WORLDS=2;fs.FINAL_WORLDS=3
fs.SCREEN_LABELS=(fs.SCREEN_LABELS-{'stress:u_turn'})|{'ladder:severe_hidden'}
ORIG_CASES=fs.create_cases;ORIG_REPORT=fs.stage_report;ORIG_EXTRA=fs.extra_diagnostics

def bank():
    p=read(HERE/'protocols/frozen_manifest.json')['profiles']
    b={n:{**copy.deepcopy(p[n]),'trigger_study':'shadow'} for n in (*BASES,R)}
    parents={}
    for mode in ('delay','early','both'):
        n='measured_'+mode;b[n]={**copy.deepcopy(b[B]),'trigger_study':mode};parents[n]=B
    b['reactive_measured_both']={**copy.deepcopy(b[R]),'trigger_study':'both'}
    return b,parents

def cases(r,prior,stage,screen=None):
    # Past focused worlds are forbidden to fresh screening/confirmation, except
    # four explicitly named diagnostic replays appended to screening only.
    old=[read(HERE/'protocols'/f'previous_{s}_design.json') for s in ('screen','confirm')]
    q=copy.deepcopy(prior)
    q['seeds']=sorted(set(q['seeds'])|{c['seed'] for d in old for c in d['cases']})
    q['physical_sha256']=sorted(set(q['physical_sha256'])|{c['physical_sha256'] for d in old for c in d['cases']})
    c=ORIG_CASES(r,q,stage,screen)
    if stage=='screen':c.extend(copy.deepcopy(old[1]['cases'][i]) for i in REPLAY)
    require(len({x['id'] for x in c})==len(c),'Duplicate case')
    return c

fs.create_cases=cases

def critical_ticks(tr):
    terr=tr['terrain'];rock=np.asarray(terr['rock'],bool);res=float(terr['res']);half=(rock.shape[0]-1)*res/2
    out=[]
    for i,q in enumerate(tr['log']['diagnostics']):
        x,y=q['post_xy'];ix=int(np.clip(round((x+half)/res),0,rock.shape[1]-1));iy=int(np.clip(round((y+half)/res),0,rock.shape[0]-1))
        if float(tr['log']['soft_gt'][i])>.85 or float(tr['log']['slope_gt'][i])>32 or rock[iy,ix]:out.append(float(q['post_t']))
    return out

def low_progress_onsets(records):
    # Observed outcome, not an online input. Five consecutive driving samples.
    run=[];out=[]
    for x in records:
        v=x['speed'];cmd=x['command'][0]
        if x['features'].get('valid') and cmd>=.4 and v<.25 and v/max(cmd,.4)<.25:
            if run and x['t']-run[-1]>.21:run=[]
            run.append(x['t'])
            if len(run)==5:out.append(run[0])
        else:run=[]
    return out

def future_label(t,records,critical,low,horizon=3.):
    # Label an observed event only while the original trajectory is still
    # exposed to the policy. Native intervention censors future no-intervention outcomes.
    end=t+horizon
    future=[x for x in records if t-1e-7<=x['t']<=end+1e-7]
    stop=next((x['t'] for x in future if x['actual_request']),math.inf)
    limit=min(end,stop)
    observed=[u for u in critical+low if t-1e-7<=u<=limit+1e-7]
    if observed:return 'observed_deterioration',min(observed)-t
    if stop<=end or not future or future[-1]['t']<end-.11 or any(b['t']-a['t']>.21 for a,b in zip(future,future[1:])) or any(not x.get('features',{}).get('valid',True) for x in future):return 'censored',None
    return 'no_observed_event_in_3s',None

def summarize_trace(tr):
    rec=tr['audit']['trigger_measurements'];critical=critical_ticks(tr);low=low_progress_onsets(rec)
    events=[];pred=[];last=-math.inf
    for x in rec:
        if x['features']['early'] and x['t']-last>.5:
            label,lead=future_label(x['t'],rec,critical,low);pred.append(dict(t=x['t'],label=label,lead_s=lead,anchor=x['anchor']));last=x['t']
        elif x['features']['early']:last=x['t']
        if x['original_request'] or x['actual_request'] or x['experiment']!='none':events.append(x)
    # Associate actual recovery requests with native completion and resumption counters.
    returns=[];ds=tr['log']['diagnostics'];goal=list(tr['terrain']['goal'][:2])
    for x in rec:
        if not x['actual_request']:continue
        t=x['t'];i=next((i for i,z in enumerate(ds) if abs(z['pre_t']-t)<1e-7),None)
        if i is None:continue
        d0=ds[i]['mobility'];prev=ds[i-1]['mobility'] if i else dict(retreats_started=0,retreats_completed=0,forward_resumptions=0)
        started=d0['retreats_started']>prev['retreats_started'];end=i
        if started:
            while end+1<len(ds) and ds[end]['mobility']['state']=='retreating':end+=1
        done=ds[end]['mobility']['retreats_completed']>prev['retreats_completed'];resumed=next((z for z in ds[end:] if z['mobility']['forward_resumptions']>prev['forward_resumptions']),None) if done else None
        # A later unrelated recovery must not be credited to an earlier one.
        if resumed is not None and resumed['mobility']['retreats_started']!=d0['retreats_started']:resumed=None
        rv=[-float(ds[k]['proprio']['v']) for k in range(max(1,i+1),end+1) if ds[k-1]['final_command'][0]<-.05]
        returns.append(dict(t=t,trigger=x['experiment'] if x['experiment']!='none' else x['original_reason'],anchor_admissible=None if x['anchor'] is None else x['anchor']['admissible'],anchor_distance_m=None if x['anchor'] is None else x['anchor']['distance_m'],started=started,completed=done,resumed=resumed is not None,return_elapsed_s=float(ds[end]['post_t'])-t if started else None,return_terminal_state=ds[end]['mobility']['state'],return_terminal_reason=ds[end]['mobility']['reason'],median_measured_reverse_m_s=None if not rv else float(np.median(rv)),p10_measured_reverse_m_s=None if not rv else float(np.quantile(rv,.1))))
    # Measure event coverage, including missed precursor detections. Group consecutive
    # evaluator critical ticks into episodes and use sustained observed slowdowns.
    starts=[t for i,t in enumerate(critical) if i==0 or t-critical[i-1]>.21]
    by_post={round(float(x['post_t']),6):x for x in ds}
    coverage=[]
    for kind,times in [('critical_entry',starts),('sustained_low_progress',low)]:
        for t in times:
            recent=[x for x in rec if t-3.-1e-7<=x['t']<t-1e-7]
            first=next((x for x in recent if x['features']['early']),None)
            prior_req=next((x for x in recent if x['actual_request']),None)
            valid=sum(bool(x['features'].get('valid')) for x in recent)
            z=by_post.get(round(t,6)) if kind=='critical_entry' else None
            phase=z['mobility']['state'] if z is not None else 'driving';command=z['final_command'][0] if z is not None else None
            outside=z is not None and (phase!='driving' or command<=.05)
            classification='outside_forward_detector_domain' if outside else 'detected' if first else 'missed_with_valid_history' if valid>=6 else 'insufficient_valid_driving_history'
            coverage.append(dict(event=kind,event_time_s=t,phase=phase,command_v=command,observed_driving_samples=valid,predictor_seen=first is not None,lead_s=None if first is None else t-first['t'],anchor_at_prediction=None if first is None else first['anchor'],prior_recovery_request_s=None if prior_req is None else prior_req['t'],classification=classification))
    return dict(records=rec,critical_times=critical,low_progress_onsets=low,prediction_episodes=pred,events=events,returns=returns,coverage=coverage,goal=goal)

def extra(row,tr,f):
    row=ORIG_EXTRA(row,tr,f);q=summarize_trace(tr);write(f/'trigger_evidence.json',q)
    request=[x for x in q['records'] if x['actual_request']];probes=[x for x in q['records'] if x['anchor'] is not None]
    row.update(trigger_requests=len(request),trigger_budget_requests=sum(x['original_request'] and x['original_reason']=='continuation_budget_limit' for x in q['records']),trigger_first_request_s=request[0]['t'] if request else None,trigger_first_critical_s=min(q['critical_times'],default=None),trigger_low_progress_onsets=len(q['low_progress_onsets']),trigger_anchor_admissible_at_request=sum(bool(x['anchor'] and x['anchor']['admissible']) for x in request),trigger_probe_count=len(probes),trigger_early_starts=sum(x['experiment']=='early_start' for x in q['records']),trigger_delay_starts=sum(x['experiment']=='delay_start' for x in q['records']),trigger_prediction_episodes=len(q['prediction_episodes']))
    return row
fs.extra_diagnostics=extra

def prehistory_equal(a,b,t):
    aa=[x for x in a if x['t']<t-1e-7];bb=[x for x in b if x['t']<t-1e-7]
    return len(aa)==len(bb) and all(abs(x['t']-y['t'])<1e-7 and np.allclose(x['command'],y['command'],rtol=0,atol=1e-6) and np.allclose(x['post_xy'],y['post_xy'],rtol=0,atol=1e-6) for x,y in zip(aa,bb))

def paired_event(a,b,ta,tb,ma,mb):
    ev=next((x for x in b['records'] if x['experiment'] in ('delay_start','early_start')),None)
    result=dict(reference_safe=ma['safe'],candidate_safe=mb['safe'],reference_violations=ma['violations'],candidate_violations=mb['violations'],reference_retreats=ma['retreats'],candidate_retreats=mb['retreats'],reference_time_s=ma['time_s'],candidate_time_s=mb['time_s'],reference_terminal=ma['terminal_mechanism'],candidate_terminal=mb['terminal_mechanism'])
    if ev is None:return {**result,'activated':False,'interpretation':'no intervention; no evidence of treatment benefit'}
    t=ev['t'];same=next((x for x in a['records'] if abs(x['t']-t)<1e-7),None)
    prefix=bool(same and prehistory_equal(ta,tb,t) and np.allclose(same['pose'],ev['pose'],rtol=0,atol=1e-6) and np.allclose(same['command'],ev['command'],rtol=0,atol=1e-6) and abs(same['speed']-ev['speed'])<1e-6 and abs(same['slip']-ev['slip'])<1e-6)
    ref_request=next((x for x in a['records'] if x['t']>=t-1e-7 and x['actual_request']),None)
    new_request=next((x for x in b['records'] if x['t']>=t-1e-7 and x['actual_request']),None)
    def window(q,tl,duration=2.):
        ticks=[x for x in tl if t-1e-7<=x['t']<t+duration-1e-7];critical=sum(t+1e-7<u<=t+duration+1e-7 for u in q['critical_times'])
        return dict(observed_s=0 if not ticks else round(ticks[-1]['t']+.1-t,6),net_displacement_m=0 if not ticks else math.dist(ticks[0]['xy'],ticks[-1]['post_xy']),goal_progress_m=0 if not ticks else math.dist(ticks[0]['xy'],q['goal'])-math.dist(ticks[-1]['post_xy'],q['goal']),path_distance_m=sum(math.dist(x['xy'],x['post_xy']) for x in ticks),plan_versions=len({x['version'] for x in ticks}),critical_ticks=critical,reverse_ticks=sum(x['command'][0]<-.05 for x in ticks),forward_ticks=sum(x['command'][0]>.05 for x in ticks))
    w1,w2=window(a,ta),window(b,tb);kind=ev['experiment'];valid=prefix and ((kind=='delay_start' and same['actual_request'] and not ev['actual_request']) or (kind=='early_start' and not same['actual_request'] and ev['actual_request']))
    trial=None
    if kind=='delay_start':
        duration=.1
        for x in b['records']:
            if x['t']<=t+1e-7:continue
            if x['experiment']!='delay_active':break
            duration=x['t']+.1-t
        trial=window(b,tb,duration)
    interpretation='prefix/trigger mismatch: do not attribute' if not valid else 'matched intervention; inspect paired outcomes'
    if valid and kind=='delay_start' and w2['observed_s']>=1.89 and w2['goal_progress_m']>=.5 and w2['critical_ticks']==0 and w2['reverse_ticks']==0 and mb['safe'] and (new_request is None or new_request['t']>=t+2.-1e-7):interpretation='bounded continuation supported by observed safe progress and safe goal; not proof retreat was universally unnecessary'
    if valid and kind=='early_start' and mb['safe'] and not ma['safe']:interpretation='early intervention recovered mission on matched counterfactual run'
    return {**result,'activated':True,'event':kind,'t_s':t,'prefix_identical':prefix,'causal_trigger_pair':valid,'original_reason':ev['original_reason'],'observed_speed':ev['speed'],'observed_slip':ev['slip'],'observed_speed_ratio':ev['features'].get('ratio'),'anchor_at_intervention':ev['anchor'],'reference_next_request_s':None if ref_request is None else ref_request['t'],'candidate_next_request_s':None if new_request is None else new_request['t'],'lead_to_reference_request_s':None if ref_request is None else ref_request['t']-t,'reference_anchor_at_request':None if ref_request is None else ref_request['anchor'],'reference_first_future_critical_s':next((u for u in a['critical_times'] if u>=t),None),'lead_to_reference_critical_s':next((u-t for u in a['critical_times'] if u>=t),None),'candidate_actual_return':next((u for u in b['returns'] if u['t']>=t-1e-7),None),'reference_actual_return':next((u for u in a['returns'] if u['t']>=t-1e-7),None),'reference_first_future_low_progress_s':next((u for u in a['low_progress_onsets'] if u>=t),None),'reference_window':w1,'candidate_window':w2,'actual_bounded_delay_window':trial,'safe_progress_during_trial':bool(valid and trial and trial['goal_progress_m']>=.3 and trial['critical_ticks']==0 and trial['reverse_ticks']==0),'interpretation':interpretation}

def check_replays(out,d):
    expected=read(recorded('replay_expected.json'));replays=[]
    for x in expected:
        i=next(i for i,c in enumerate(d['cases']) if c['id']==x['case_id']);r=read(folder(out,i,d['cases'][i],x['profile'])/'metrics.json')
        exact=all(str(r[k])==x[k] for k in ('safe','violations','retreats','retreats_completed','terminal_mechanism','resolved_config_sha256','physical_sha256','sensor_seed'))
        numeric=all(abs(float(r[k])-float(x[k]))<=1e-5 for k in ('time_s','distance_m','work_j'))
        replays.append(dict(case=i,original_case=x['case'],profile=x['profile'],matches=exact and numeric,exact=exact,numeric=numeric))
    csvout(out/'known_failure_replay_audit.csv',replays);require(all(x['matches'] for x in replays),'Passive instrumentation changed frozen replay; do not select candidates. Inspect known_failure_replay_audit.csv')
    print('12/12 historical reference replays matched.',flush=True)
fs.MEASURE_REPLAY_CHECK=check_replays

def report(out,d,m,parents,final_candidate=None):
    if final_candidate is None:check_replays(out,d)
    # All outcome rows, including failures and non-activating runs, are retained.
    comparisons=[];predictions=[];triggers=[];reverse=[];returns=[];coverage=[];anchors=[];loss_events=[]
    for i,c in enumerate(d['cases']):
        data={};timelines={};metrics={}
        for n in m['profiles']:
            f=folder(out,i,c,n);q=read(f/'trigger_evidence.json');tl=read(f/'timeline.json');row=read(f/'metrics.json');data[n]=q;timelines[n]=tl;metrics[n]=row
            prefix=dict(case=i,case_id=c['id'],seed=c['seed'],condition=c['label'],cohort='known_failure_replay' if c['seed'] in range(15081000,15081003) else 'fresh',profile=n)
            for x in q['prediction_episodes']:predictions.append({**prefix,**x})
            for x in q['events']:triggers.append({**prefix,**x})
            for x in q['returns']:returns.append({**prefix,**x})
            for x in q['coverage']:coverage.append({**prefix,**x})
            previous=None
            for x in q['records']:
                a=x['anchor']
                if a is None:continue
                anchors.append({**prefix,'t':x['t'],'speed':x['speed'],'slip':x['slip'],'early':x['features']['early'],'original_request':x['original_request'],'actual_request':x['actual_request'],**{k:v for k,v in a.items() if k!='anchor_search'}})
                if previous and x['t']-previous['t']<=.61 and previous['anchor']['admissible'] and not a['admissible']:
                    pred=next((y for y in q['records'] if x['t']-3.<=y['t']<x['t'] and y['features']['early'] and y['anchor'] and y['anchor']['admissible']),None)
                    loss_events.append({**prefix,'last_observed_admissible_s':previous['t'],'first_observed_unavailable_s':x['t'],'anchor_available':a['anchor_available'],'geometry_clear':a['geometry_clear'],'budget_available':a['budget_available'],'early_with_admissible_anchor_s':None if pred is None else pred['t'],'lead_to_observed_loss_s':None if pred is None else x['t']-pred['t']})
                previous=x
            # Actual reverse velocity is measured during ticks following a reverse command.
            rv=[-float(y['v']) for x,y in zip(tl,tl[1:]) if x['command'][0]<-.05 and y['mobility']=='retreating']
            reverse.append({**prefix,'reverse_samples':len(rv),'median_signed_reverse_speed_m_s':None if not rv else float(np.median(rv)),'p10_signed_reverse_speed_m_s':None if not rv else float(np.quantile(rv,.1)),'retreats':row['retreats'],'retreats_completed':row['retreats_completed']})
        pairs=dict(parents)
        if 'reactive_measured_both' in data:pairs['reactive_measured_both']=R
        # Confirmation includes both native and modified matched Reactive? The
        # native Reactive is not included there if modified policy is selected.
        for n,p in pairs.items():
            if n in data and p in data:comparisons.append(dict(case=i,case_id=c['id'],seed=c['seed'],condition=c['label'],cohort='known_failure_replay' if c['seed'] in range(15081000,15081003) else 'fresh',profile=n,parent=p,**paired_event(data[p],data[n],timelines[p],timelines[n],metrics[p],metrics[n])))
    for name,rows in [('trigger_events',triggers),('shadow_predictions',predictions),('intervention_pairs',comparisons),('actual_reverse_speed',reverse),('actual_recovery_attempts',returns),('deterioration_coverage',coverage),('anchor_probe_samples',anchors),('anchor_loss_events',loss_events)]:
        if rows:csvout(out/(name+'.csv'),rows)
        else:(out/(name+'.csv')).write_text('no_records\n')
    groups=[]
    for n in sorted({x['profile'] for x in comparisons}):
        for cohort in sorted({x['cohort'] for x in comparisons if x['profile']==n}):
            rr=[x for x in comparisons if x['profile']==n and x['cohort']==cohort];active=[x for x in rr if x.get('causal_trigger_pair')];groups.append(dict(profile=n,cohort=cohort,n=len(rr),activated=sum(x['activated'] for x in rr),matched_interventions=len(active),safe_wins=sum(not x['reference_safe'] and x['candidate_safe'] for x in rr),safe_losses=sum(x['reference_safe'] and not x['candidate_safe'] for x in rr),new_unsafe=sum(x['reference_violations']==0 and x['candidate_violations']>0 for x in rr),matched_safe_wins=sum(not x['reference_safe'] and x['candidate_safe'] for x in active),matched_safe_losses=sum(x['reference_safe'] and not x['candidate_safe'] for x in active),supported_delays=sum(x.get('interpretation','').startswith('bounded continuation supported') for x in active),safe_short_trial_progress=sum(bool(x.get('safe_progress_during_trial')) for x in active),early_recoveries=sum(x.get('interpretation','').startswith('early intervention recovered') for x in active),median_lead_to_reference_request_s=None if not [x['lead_to_reference_request_s'] for x in active if x.get('event')=='early_start' and x['lead_to_reference_request_s'] is not None] else float(np.median([x['lead_to_reference_request_s'] for x in active if x.get('event')=='early_start' and x['lead_to_reference_request_s'] is not None]))))
    csvout(out/'intervention_summary.csv',groups)
    lines=['# Recovery trigger evidence','', 'An identical pre-intervention trajectory is required for event-level attribution. Outcomes after divergence include the full downstream policy, not a perfect state reset. A short successful continuation is evidence for that trial, not proof every retreat was unnecessary. Predictor labels censor native intervention rather than label all prevented events as false positives. Anchor probes use native copied-map checks, not measured reverse feasibility.','', '| Profile | Cohort | Matched interventions | Safe wins/losses (all) | Safe short trials | Supported 2s delays | Early rescued missions | New unsafe |','|---|---|---:|---:|---:|---:|---:|---:|']
    for g in groups:lines.append(f'| {g["profile"]} | {g["cohort"]} | {g["matched_interventions"]} | {g["safe_wins"]}/{g["safe_losses"]} | {g["safe_short_trial_progress"]} | {g["supported_delays"]} | {g["early_recoveries"]} | {g["new_unsafe"]} |')
    lines+=['','## Shadow detector labels (baseline only)','']
    for n in (*BASES,R):
        rr=[x for x in predictions if x['profile']==n];lines.append(f'- {n}: {dict(Counter(x["label"] for x in rr))}. These are observed/censored prediction episodes, not calibrated failure probabilities or sensitivity estimates.')
    lines+=['','## Observed deterioration coverage (baseline only)']
    for n in (*BASES,R):
        rr=[x for x in coverage if x['profile']==n];lines.append(f'- {n}: {dict(Counter((x["event"],x["classification"]) for x in rr))}. Detection is descriptive on the observed trajectory; prior recovery and sparse valid history may censor opportunities.')
    lines+=['','## What to inspect','- `intervention_pairs.csv`: exact matched request, timing, anchor status and downstream results.','- `trigger_events.csv`: why native guard requested recovery and whether native anchor was admissible before action.','- `shadow_predictions.csv`: observed lead time or explicit censoring.','- `actual_reverse_speed.csv`: observed signed reverse speed, not assumed escape speed.','- `actual_recovery_attempts.csv`: actual return completion, resumption, duration and reverse speed by recovery request.','- `deterioration_coverage.csv`: detection lead time and missed/insufficient-history events.','- `failure_breakdown.csv`: terminal outcomes; do not equate terminal reason with cause.','- `ranking.csv`: mission safety, completion, time and work.','- Known failure replays are deliberately enriched diagnostic cases, not independent evidence. Confirmation is on three fresh world blocks.']
    (out/'recovery_measurement_report.md').write_text('\n'.join(lines)+'\n')
    fs.MEASURE_VALIDATION={n:bool(any(x.get('causal_trigger_pair') for x in comparisons if x['profile']==n) and not any(x['activated'] and not x.get('causal_trigger_pair') for x in comparisons if x['profile']==n)) for n in parents}
    return ORIG_REPORT(out,d,m,parents,final_candidate)
fs.stage_report=report

def pack(root,target):
    fs.pack(root,target)
    with zipfile.ZipFile(target,'a',zipfile.ZIP_DEFLATED) as z:
        for stage in ('screen','confirm'):
            o=root/stage
            for n in ('trigger_events.csv','shadow_predictions.csv','intervention_pairs.csv','actual_reverse_speed.csv','intervention_summary.csv','recovery_measurement_report.md','actual_recovery_attempts.csv','deterioration_coverage.csv','known_failure_replay_audit.csv','anchor_probe_samples.csv','anchor_loss_events.csv'):
                f=o/n
                if f.exists():z.write(f,str(f.relative_to(root)))
            if stage=='screen' and (o/'design.json').exists():
                d=read(o/'design.json');m=read(o/'manifest.json')
                for i,c in enumerate(d['cases']):
                    if c['seed'] not in range(15081000,15081003):continue
                    for n in m['profiles']:
                        f=folder(o,i,c,n)/'trigger_evidence.json'
                        if f.exists():z.write(f,str(f.relative_to(root)))
    print('Added event-level evidence to',target,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--jobs',type=int,default=2);ap.add_argument('--timeout',type=float,default=900.);ap.add_argument('--maps',action='store_true');ap.add_argument('--zip',type=Path);ap.add_argument('--stage',choices=('all','screen','confirm','pack'),default='all');a=ap.parse_args();root=a.out.expanduser().resolve()
    if a.stage=='pack':require(a.zip is not None,'Specify --zip');pack(root,a.zip);return
    r,prior,runtime=fs.source_contract();safe_out(root,r);root.mkdir(parents=True,exist_ok=True);b,parents=bank();require(len(b)==8,'Screen bank mismatch')
    protocol=dict(screen_seed=fs.SCREEN_SEED,screen_worlds=2,screen_conditions=sorted(fs.SCREEN_LABELS),replay_case_indices=REPLAY,screen_profiles=b,screen_trials=224,confirmation_seed=fs.FINAL_SEED,confirmation_worlds=3,confirmation_trials=255,total=479,parents=parents,maps=a.maps,source_hashes=package_sources(),selection_rule='Predeclared safety/completion noninferiority and balanced loss relative to OMR-B; at least one verified matching intervention and no mismatched active prefixes; exploratory if no promotion. Screening contains four known failure replays; confirmation is fresh. No re-selection.')
    fs.locked(root/'study_protocol.json',protocol)
    if a.stage in ('all','screen'):
        sd,chosen=fs.run_stage(root,'screen',r,prior,runtime,b,parents,a);fs.locked(root/'frozen_candidate.json',chosen)
    else:
        sd=read(root/'screen/design.json');chosen=read(root/'frozen_candidate.json');st=read(root/'screen/status.json');sm=read(root/'screen/manifest.json');require(st['bank_complete'] and st['errors']==0 and st['evaluator_consistency_ok'] and st['fairness_ok'] and chosen==read(root/'screen/frozen_candidate.json') and chosen['screen_manifest']==sm['manifest_id'] and chosen['profile']==b[chosen['candidate']],'Incomplete or changed screening')
    if a.stage in ('all','confirm'):
        n=chosen['candidate'];fb={k:copy.deepcopy(b[k]) for k in (*BASES,n)};fb['reactive_matched_modified']={**copy.deepcopy(b[R]),'trigger_study':b[n]['trigger_study']};require(len(fb)==5,'Confirmation bank mismatch');fs.run_stage(root,'confirm',r,prior,runtime,fb,{n:B},a,sd,chosen)
    if a.zip:pack(root,a.zip)
if __name__=='__main__':main()
