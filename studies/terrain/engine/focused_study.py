#!/usr/bin/env python3
"""One resumable 495-episode comparison; no post-confirmation parameter search.

Screen: ten profiles, twelve predeclared conditions, two fresh world blocks.
Confirm: three frozen OMR references, the strongest new candidate and its
matched native Reactive control, all seventeen conditions, three fresh blocks.
The missing December implementation is NOT impersonated by the new hypotheses.
"""
import argparse, concurrent.futures as cf, copy, csv, hashlib, itertools, json, math, os, subprocess, sys, time, zipfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from focused_profiles import (BASES, SCREEN_LABELS, SCREEN_SEED, FINAL_SEED, SCREEN_WORLDS,
    FINAL_WORLDS, old_rank, screen_bank, final_bank, budget, loss, qualify, match_name)
from run_study import read,write,require,sha,csvout,validate_reference,new_cases,refcode
from run_campaign import (native_sources,runtime_info,package_sources,make_design,safe_out,write_manifest,digest)
from report_campaign import folder,stats,pair_metrics,physical_bad,cap
from diagnostics import analyze_episode,first_divergence
from directed_trial import distinct_bypass

HERE=Path(__file__).resolve().parent
E=HERE/'protocols'
REFERENCE=HERE/'reference_design.json'


def locked(path,data):
    if path.exists():require(read(path)==data,'Frozen file mismatch; use a new output directory: '+str(path))
    else:write(path,data)


def source_contract():
    from study_runtime import design
    reference=design(read(REFERENCE));validate_reference(reference)
    r=native_sources(reference);prior=read(E/'prior_worlds.json');runtime=runtime_info(reference)
    # Record portable runtime fingerprints in each new campaign. Exact replay
    # comparisons keep their explicit protocol and metric checks.
    require(r['contact']=='wheels' and float(r['horizon_s'])==160.,'Incorrect physics/evaluation protocol')
    return r,prior,runtime


def create_cases(r,prior,stage,screen=None):
    seed,n=(SCREEN_SEED,SCREEN_WORLDS) if stage=='screen' else (FINAL_SEED,FINAL_WORLDS)
    bank=new_cases(r,seed,n)
    cases=[c for c in bank if c['label'] in SCREEN_LABELS] if stage=='screen' else bank
    require(len(cases)==n*(len(SCREEN_LABELS) if stage=='screen' else 17),'Unexpected stage case count')
    require(all(len([c for c in cases if c['seed']==s])==len(cases)//n for s in range(seed,seed+n)),'Unbalanced case blocks')
    used_seeds=set(prior['seeds'])|{c['seed'] for c in r['cases']}
    used_hashes=set(prior['physical_sha256'])|{c['physical_sha256'] for c in r['cases']}
    if screen:
        # Exclude all generated worlds in the screening seed range, not just
        # the selected conditions. Same seed blocks must never be reused.
        used_seeds|={c['seed'] for c in screen['cases']}
        used_hashes|={c['physical_sha256'] for c in screen['cases']}
    require(not used_seeds&{c['seed'] for c in cases},'World seed overlap')
    require(not used_hashes&{c['physical_sha256'] for c in cases},'Physical terrain overlap')
    return cases


def historical_selection(root):
    rows=old_rank();csvout(root/'historical_omr_ranking.csv',rows)
    lines=['# Selection from the previous 425-mission independent benchmark','',
           'The five OMR candidates were assessed on the same cohort. Lower loss is better.',
           'Loss = safe failure percentage + 3 × unsafe mission percentage + 0.20 × capped time (s) + 0.50 × work/delivery (kJ) + 10 × mean critical exposure (s).',
           'Weights are an explicit engineering preference, not learned values or a safety certificate. Safety qualification remains zero violations and at least 90% safe completion. The sensitivity columns use unsafe-mission weights 1 and 10.', '',
           '| Rank | Profile | Safe | Unsafe missions | Ticks | Time s | Work/goal kJ | Loss |','|---:|---|---:|---:|---:|---:|---:|---:|']
    for i,s in enumerate(rows,1):
        lines.append(f'| {i} | {s["profile"]} | {s["safe"]}/{s["n"]} | {s["safety_bad_cases"]} | {s["critical_violation_ticks"]} | {float(s["mean_capped_time_s"]):.2f} | {float(s["work_per_safe_goal_j"])/1000:.2f} | {s["balanced_loss"]:.3f} |')
    lines+=['','Selected references: '+', '.join(BASES)+'. Compact is an additional lower-violation control on screening terrain. The independently selected Reactive and the matched Reactive are also retained during screening.','The historical independent benchmark has been inspected and is used only to choose references, never as the new final test.']
    (root/'historical_selection.md').write_text('\n'.join(lines)+'\n')


def cmd_env(out,name,trace,maps=None):
    env={**os.environ,'SELECTIVE_PROFILE':str(out/'profiles'/f'{name}.json'),'SELECTIVE_TRACE':str(trace),'PYTHONHASHSEED':'0'}
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):env[k]='1'
    env.pop('BELIEF_NPZ',None)
    if maps is not None:env['BELIEF_NPZ']=str(maps)
    return env


def native_cmd(d,out,i,p,target,probe=False):
    index=2*i+int(p['controller']=='original_pp')
    worker = 'terrain_worker.py' if d['cases'][i]['recipe']=='frozen_sand_bank' else 'worker.py'
    return [d['python'],str(HERE/worker),'--design',str(out/'design.json'),'--index',str(index),'--output',str(target),'--old-root',d['old_root'],'--new-root',d['new_root']]+(['--probe'] if probe else [])


def preflight(out,d,manifest,timeout):
    dest=out/'preflight.json'
    expected=dict(manifest_id=manifest['manifest_id'],profiles=sorted(manifest['profiles']))
    if dest.exists():require(read(dest)==expected,'Preflight identity mismatch');return
    for n,p in manifest['profiles'].items():
        cmd=native_cmd(d,out,0,p,out/'unused_probe_result.json',True)
        env=cmd_env(out,n,out/'unused_probe_trace.json')
        res=subprocess.run(cmd,cwd=d['old_root'],env=env,capture_output=True,text=True,timeout=timeout)
        (out/f'preflight_{n}.log').write_text(res.stdout+'\n'+res.stderr)
        require(res.returncode==0 and '"status": "probe_ok"' in res.stdout,'Preflight failed: '+n+'; inspect preflight log')
    write(dest,expected)


def first_critical(tr):
    """Evaluator-only, post-execution diagnosis of first critical sample."""
    d=tr['log']['diagnostics'];l=tr['log'];terr=tr['terrain'];rock=np.asarray(terr['rock'],bool)
    res=float(terr['res']);half=(rock.shape[0]-1)*res/2
    for i,q in enumerate(d):
        x,y=map(float,q['post_xy']);ix=int(np.clip(round((x+half)/res),0,rock.shape[1]-1));iy=int(np.clip(round((y+half)/res),0,rock.shape[0]-1))
        soft=float(l['soft_gt'][i]);slope=float(l['slope_gt'][i]);on_rock=bool(rock[iy,ix]);p=q['proprio']
        if soft>.85 or slope>32 or on_rock:
            return dict(t=float(q['post_t']),x=x,y=y,soft_gt=soft,slope_gt=slope,rock=on_rock,observed_speed=float(p['v']),observed_slip=float(p['slip_ema']),command=list(q['final_command']),plan_version=q['plan_version'],mobility_state=q['mobility']['state'])
    return None


def return_evidence(tr):
    """Strict retrospective evidence: commit, physical arrival, separate onward
    commitment, actual departure. A geometric test is not a traction certificate.
    """
    audit=tr['audit'];log=tr['log']['diagnostics'];commits=audit.get('commit_diagnostics',[]);out=[]
    for r in audit.get('directed_commits',[]):
        t=float(r['t']);anchor=np.asarray(r['anchor'],float);future=[q for q in commits if q['version']>r['version']]
        nxt=future[0] if future else None;end=float(nxt['t']) if nxt else math.inf
        poses=[(float(q['post_t']),np.asarray(q['post_xy'],float)) for q in log if float(q['pre_t'])>=t-1e-8 and float(q['post_t'])<=end+1e-8]
        # Include the pre-command pose at the onward commitment, if present.
        if nxt:
            poses += [(float(q['pre_t']),np.asarray(q['pre_pose'][:2],float)) for q in log if abs(float(q['pre_t'])-end)<1e-7]
        arrival=next((v for v,p in sorted(poses,key=lambda z:z[0]) if np.linalg.norm(p-anchor)<=.75),None)
        onward=bool(nxt and nxt['reason']=='alt_forward')
        distinct=bool(onward and distinct_bypass(nxt['path'],r['contact'],anchor))
        moved=False;reentered=False
        if onward and arrival is not None:
            stop=min(end+10.,float(future[1]['t']) if len(future)>1 else math.inf)
            q=[np.asarray(v['post_xy'],float) for v in log if end-1e-8<=float(v['pre_t']) and float(v['post_t'])<=stop+1e-8]
            moved=any(np.linalg.norm(p-anchor)>=2. for p in q)
            reentered=any(np.linalg.norm(p-np.asarray(r['contact']))<1.5 for p in q)
        out.append({**r,'anchor_arrival_t':arrival,'onward_commit':onward,'distinct_onward_plan':distinct,'actual_departure_2m':moved,'reentered_contact_during_observed_departure':reentered,'commit_arrival_distinct_departure':bool(arrival is not None and onward and distinct and moved and not reentered)})
    return out


def extra_diagnostics(row,tr,f):
    a=tr['audit'];dec=[q['decision'] for q in tr['log']['diagnostics'] if q.get('decision')]
    rejections=Counter(str(c.get('rejection')) for q in dec for c in q.get('detail',{}).get('candidates',[]) if c.get('rejection'))
    # Native candidate diagnostics can reside at the decision top level in
    # archived schema variants; never assume a missing record proves admission.
    if not rejections:
        rejections=Counter(str(c.get('rejection')) for q in dec for c in q.get('candidates',[]) if c.get('rejection'))
    gate=a.get('reserve_gate',[]);returns=return_evidence(tr);probe=a.get('map_layer_probes',[]);crit=first_critical(tr)
    query={q['arm']:q for q in probe};stored=query.get('stored',{});omit=query.get('omit_exclusion_only',{})
    restored=bool(stored and not stored.get('admitted') and omit.get('admitted'))
    row.update(reserve_deferred_ticks=sum(q['decision']=='deferred' for q in gate),
        reserve_release_ticks=sum(q['decision'] in ('release_or_native','bounded_trial_expired') and bool(q.get('pending')) for q in gate),
        reserve_denial_reasons=dict(Counter(q['reserve']['reason'] for q in gate if q.get('reserve') and not q['reserve']['admitted'])),
        additional_history_candidates=len(a.get('directed_anchors',[])),additional_history_rejections=len(a.get('directed_rejections',[])),
        strategic_return_commits_recorded=len(returns),strategic_return_anchor_arrivals=sum(q['anchor_arrival_t'] is not None for q in returns),
        strategic_return_distinct_departures=sum(q['commit_arrival_distinct_departure'] for q in returns),
        extra_history_distinct_departures=sum(q['extra_history'] and q['commit_arrival_distinct_departure'] for q in returns),
        exclusion_probe_restored_route=restored,probe_available=bool(probe),candidate_rejections=dict(rejections),first_critical=crit)
    for name,data in [('directed_anchors',a.get('directed_anchors',[])),('directed_rejections',a.get('directed_rejections',[])),('return_evidence',returns),('reserve_gate',gate),('map_layer_probes',probe)]:
        write(f/(name+'.json'),data);csvout(f/(name+'.csv'),data)
    write(f/'first_critical.json',crit)
    with (f/'explanation.md').open('a') as w:
        w.write('\n## Focused mechanism audit\n')
        w.write(f'- Added history candidates: {row["additional_history_candidates"]}; strategic commits/observed arrivals/distinct departures: {len(returns)}/{row["strategic_return_anchor_arrivals"]}/{row["strategic_return_distinct_departures"]}.\n')
        w.write(f'- Alarm deferral ticks: {row["reserve_deferred_ticks"]}; reserve denial reasons: {row["reserve_denial_reasons"]}.\n')
        w.write(f'- Candidate rejections: {row["candidate_rejections"]}.\n')
        w.write(f'- First critical sample (evaluator only): {crit}.\n')
        if probe:w.write(f'- Copied-belief sensitivity: omitting hard exclusion alone restored route admission: {restored}. Four query results are in map_layer_probes.csv. No such route was executed.\n')
        w.write('- A strategic commit is not credited as an executed return unless actual anchor arrival and distinct onward departure were recorded. A geometric departure is not proof of traction safety.\n')
    return row


def execute(out,d,manifest,i,name,timeout):
    c=d['cases'][i];p=manifest['profiles'][name];f=folder(out,i,c,name);f.mkdir(parents=True,exist_ok=True)
    target=f/'result.json';trace=f/'trace.json';metric=f/'metrics.json';maps=f/'belief.npz'
    need_maps=manifest['maps'] and c['seed']==d['seed0'] and c['label'] in ('stress:mild_shortcut','stress:heterogeneous','stress:offset_core','stress:severe_hidden')
    index=2*i+int(p['controller']=='original_pp')
    cached=target.is_file() and trace.is_file() and (not need_maps or maps.is_file())
    if cached:
        z=read(target)
        require(refcode.validate_row(z,d['jobs'][index],d,index) and z.get('selective_profile')==p,'Cached identity or profile differs: '+str(f))
        if metric.exists():
            row=read(metric);require(row['manifest_id']==manifest['manifest_id'] and row['case_id']==c['id'] and row['profile']==name and (f/'timeline.json').exists(),'Cached metrics mismatch: '+str(f))
            return row,'cached'
    else:
        # Only incomplete infrastructure records may be retried. Valid navigation
        # failures are kept; a valid result missing optional maps is not silently discarded.
        if target.exists() and trace.exists():raise RuntimeError('Completed trace missing requested maps: '+str(f))
        if target.exists():target.unlink()
        if metric.exists():metric.unlink()
        with (f/'worker.log').open('w') as w:
            subprocess.run(native_cmd(d,out,i,p,target),cwd=d['old_root'],env=cmd_env(out,name,trace,maps if need_maps else None),stdout=w,stderr=subprocess.STDOUT,check=True,timeout=timeout)
        z=read(target)
    require(refcode.validate_row(z,d['jobs'][index],d,index) and z['selective_profile']==p,'Result identity mismatch')
    tr=read(trace);cfg=tr['audit']['resolved_config']
    require(z['result'].get('strategy')==p['strategy'] and tr['audit']['policy']==p['strategy'] and tr['audit']['controller']==p['controller'],'Policy/controller mismatch')
    require(z['result'].get('information_mode')=='normal' and cfg.get('information_mode','normal')=='normal' and cfg['feasibility_mode']=='checked' and cfg['mobility_return_scope']=='independent' and cfg['mobility_guard'],'Safety or observation contract failed')
    for k,v in p['overrides'].items():require(cfg.get(k)==v,'Resolved parameter differs: '+k)
    require(not need_maps or maps.is_file(),'Missing map snapshots')
    row=analyze_episode(z,tr,i,c,name,f);row=extra_diagnostics(row,tr,f)
    row.update(manifest_id=manifest['manifest_id'],replay_status='not_available',resolved_config_sha256=digest(cfg),simulator_sha256=z['simulator_sha256'],physical_sha256=c['physical_sha256'],hidden_sha256=c['hidden_sha256'],sensor_seed=c['sensor_seed'],belief_maps_saved=need_maps)
    write(metric,row);return row,'reanalyzed' if cached else 'executed'


RECOMMENDATIONS={
    'return_budget_exhausted':'Repeated physical recoveries ended at the attempt limit. Compare warnings at nonzero progress and resumed corridor geometry; do not infer that extra attempts alone solve the problem.',
    'no_recent_firm_anchor':'Inspect anchor distances, age, exclusions and eligibility. Test preservation of an admissible return reserve before extending traversal.',
    'return_timeout':'Inspect actual reverse speed, heading and path length; modeled return slack is not a certified bound.',
    'unsafe_goal':'A goal was reached with critical evaluator violations. Inspect first_critical.json and the synchronized observation/command history; do not relax the evaluator.',
    'no_route_after_backtrack':'Inspect copied map-layer probes and the anchor/start exclusion. Never execute an exclusion-cleared diagnostic route without a separate validated safety method.',
    'controller_blocked':'Inspect tracker vetoes and geometric path screens, rather than loosening collision checks.',
    'stuck':'Inspect sustained commanded progress and the previous decision/physical guard transitions.',
    'timeout':'Inspect repeated decisions, retreats and hold durations against the fixed mission deadline.',
}


def stage_report(out,d,m,parents,final_candidate=None):
    rows=[];names=list(m['profiles']);by={}
    for i,c in enumerate(d['cases']):
        for n in names:
            f=folder(out,i,c,n);p=f/'metrics.json'
            if not p.exists():continue
            r=read(p);require(r['manifest_id']==m['manifest_id'] and r['case_id']==c['id'] and r['profile']==n,'Metrics identity mismatch');rows.append(r);by[i,n]=r
    require(len(rows)==len(names)*len(d['cases']),'Incomplete cohort; no ranking/selection from missing results')
    evaluator_ok=all(r['native_hazard_matches'] and r['native_violations_match'] and r['information_mode']=='normal' for r in rows)
    require(evaluator_ok,'Evaluator mismatch; inspect raw records before continuing')
    grouped={n:[r for r in rows if r['profile']==n] for n in names};rank=[];summary=[]
    for n,rr in grouped.items():
        s=dict(profile=n,policy=m['profiles'][n]['strategy'],condition='overall',**stats(rr,160,len(d['cases'])))
        s['balanced_loss']=loss(s);s['strict_qualification']=qualify(s)
        for k in ('reserve_deferred_ticks','additional_history_candidates','strategic_return_anchor_arrivals','strategic_return_distinct_departures','extra_history_distinct_departures','exclusion_probe_restored_route','probe_available'):
            s[k]=sum(r[k] for r in rr)
        rank.append(s);summary.append(s)
        for cond in sorted({r['condition'] for r in rr}):
            q=[r for r in rr if r['condition']==cond];summary.append(dict(profile=n,policy=s['policy'],condition=cond,**stats(q,160,len(q))))
    rank.sort(key=lambda s:(not s['strict_qualification'],s['balanced_loss'],s['profile']))
    csvout(out/'comparison.csv',rows);csvout(out/'ranking.csv',rank);csvout(out/'summary.csv',summary)
    failures=[r for r in rows if not r['safe']];csvout(out/'failure_cases.csv',failures)
    counts=Counter((r['profile'],r['condition'],r['terminal_mechanism']) for r in failures)
    csvout(out/'failure_breakdown.csv',[dict(profile=n,condition=c,terminal=k,count=v,diagnostic_next_step=RECOMMENDATIONS.get(k,'Inspect per-episode explanation and action history.')) for (n,c,k),v in counts.items()])
    # All pairs, not just a favourable comparison. World-block intervals on two
    # or three blocks are descriptive only. First divergences are not causality.
    pairs=[];case_pairs=[];divs=[]
    for a,b in itertools.combinations(names,2):
        pairs.append(dict(reference=a,candidate=b,**pair_metrics(grouped[a],grouped[b],160)))
    for i,c in enumerate(d['cases']):
        tls={}
        for a,b in itertools.combinations(names,2):
            x,y=by[i,a],by[i,b]
            case_pairs.append(dict(case=i,condition=c['label'],seed=c['seed'],reference=a,candidate=b,reference_safe=x['safe'],candidate_safe=y['safe'],reference_terminal=x['terminal_mechanism'],candidate_terminal=y['terminal_mechanism'],delta_violations=y['violations']-x['violations'],delta_capped_time_s=cap(y,160)-cap(x,160),delta_work_j=y['work_j']-x['work_j'],delta_distance_m=y['distance_m']-x['distance_m'],reference_crossing=x['distinct_mild_safe_crossing_no_reverse'],candidate_crossing=y['distinct_mild_safe_crossing_no_reverse']))
            if x['safe']==y['safe'] and x['violations']==y['violations'] and abs(x['time_s']-y['time_s'])<10.:continue
            for n in (a,b):
                if n not in tls:tls[n]=read(folder(out,i,c,n)/'timeline.json')
            q=first_divergence(tls[a],tls[b]);first=q['first_command_difference'] or {};event=q['first_event_difference'] or {}
            divs.append(dict(case=i,condition=c['label'],reference=a,candidate=b,reference_safe=x['safe'],candidate_safe=y['safe'],first_command_difference_s=first.get('t_s'),first_event_difference_s=event.get('t_s'),command_reference=first.get('reference'),command_candidate=first.get('candidate'),event_reference=event.get('reference'),event_candidate=event.get('candidate')))
    csvout(out/'paired.csv',pairs);csvout(out/'case_pairs.csv',case_pairs);csvout(out/'first_divergences.csv',divs)
    # All comparisons share case identity, simulator, motion controller and sensing.
    # Matched-policy claims additionally require identical resolved config after
    # removing only the intentionally studied cognition flag from profile identity.
    fairness=[]
    for a,b in itertools.combinations(names,2):
        pa,pb=copy.deepcopy(m['profiles'][a]),copy.deepcopy(m['profiles'][b]);sa=pa.pop('strategy');sb=pb.pop('strategy');pa.pop('directed_trial',None);pb.pop('directed_trial',None)
        matched=pa==pb;rr=[(by[i,a],by[i,b]) for i in range(len(d['cases']))]
        physics=all(x['physical_sha256']==y['physical_sha256'] and x['hidden_sha256']==y['hidden_sha256'] and x['sensor_seed']==y['sensor_seed'] and x['simulator_sha256']==y['simulator_sha256'] and x['controller']==y['controller'] and x['information_mode']==y['information_mode']=='normal' for x,y in rr)
        equal=all(x['resolved_config_sha256']==y['resolved_config_sha256'] for x,y in rr)
        fairness.append(dict(reference=a,candidate=b,comparison_kind='matched_platform_cognition' if matched else 'architecture_comparison',reference_policy=sa,candidate_policy=sb,shared_physics_controller_information=physics,matched_base_profile=matched,resolved_config_equal=equal,pass_check=bool(physics and (not matched or equal)),note='Additional history candidates have additional search calls; not an equal-computation or heading-aware revision comparison.'))
    csvout(out/'fairness_audit.csv',fairness);require(all(q['pass_check'] for q in fairness),'Fairness audit failed')
    contrasts=[]
    for n,parent in parents.items():
        if n not in grouped or parent not in grouped:continue
        a,b=grouped[parent],grouped[n];q=pair_metrics(a,b,160);s=next(x for x in rank if x['profile']==n);p=next(x for x in rank if x['profile']==parent)
        new_unsafe=sum(not physical_bad(x) and physical_bad(y) for x,y in zip(a,b))
        tick_regression=sum(y['violations']>x['violations'] for x,y in zip(a,b))
        noninferior=bool(new_unsafe==0 and s['safety_bad_cases']<=p['safety_bad_cases'] and s['critical_violation_ticks']<=p['critical_violation_ticks'] and s['safe']>=p['safe'])
        event_evidence=globals().get('MEASURE_VALIDATION',{}).get(n,True)
        improved=bool(noninferior and event_evidence and s['balanced_loss']<p['balanced_loss']-1e-9)
        contrasts.append(dict(profile=n,parent=parent,new_unsafe_missions=new_unsafe,increased_tick_missions=tick_regression,noninferior_safety_completion=noninferior,matched_intervention_evidence=event_evidence,improves_parent_balanced_loss=improved,balanced_loss=s['balanced_loss'],parent_loss=p['balanced_loss'],**q))
    csvout(out/'mechanism_contrasts.csv',contrasts)
    if final_candidate is None:
        # Freeze exactly one new candidate. Never treat an exploratory arm as a
        # qualified result just because we still want to evaluate it.
        eligible=[q for q in contrasts if q['improves_parent_balanced_loss']]
        pool=eligible or contrasts;require(bool(pool),'No candidate contrasts')
        ordered=sorted(pool,key=lambda q:(not next(s for s in rank if s['profile']==q['profile'])['strict_qualification'],q['balanced_loss'],q['profile']))
        best=ordered[0];selection=dict(candidate=best['profile'],parent=best['parent'],screen_promotion_supported=bool(eligible),screen_manifest=m['manifest_id'],screen_strict_qualification=next(s for s in rank if s['profile']==best['profile'])['strict_qualification'],profile=m['profiles'][best['profile']],note='No re-selection on confirmation worlds; if promotion gate failed this is an exploratory confirmation only.')
        locked(out/'frozen_candidate.json',selection)
    else:
        selection=final_candidate;candidate=selection['candidate'];best=next(s for s in rank if s['profile']==candidate);parent=next(s for s in rank if s['profile']==selection['parent']);ref=next(q for q in contrasts if q['profile']==candidate)
        confirmation=dict(candidate=candidate,parent=selection['parent'],candidate_qualified=bool(best['strict_qualification']),parent_qualified=bool(parent['strict_qualification']),screen_promotion_supported=selection['screen_promotion_supported'],confirmation_improves_parent=ref['improves_parent_balanced_loss'],beats_all_three_balanced_loss=all(best['balanced_loss']<next(s for s in rank if s['profile']==n)['balanced_loss'] for n in BASES),recommended_for_further_development=bool(selection['screen_promotion_supported'] and ref['improves_parent_balanced_loss']),qualification_definition='>=90% safe completion; zero critical ticks and rollover/offmap; on only three world blocks, not field qualification',no_reselection=True)
        write(out/'confirmation_result.json',confirmation)
    lines=['# Focused OMR comparison — '+m['family'],'',f'{len(rows)} completed episodes; {len(d["cases"])} matched missions; {d["worlds"]} fresh world blocks.',
        'This is a simulator experiment on a small number of world blocks. The new arms test native physical trigger changes, with unchanged native return geometry and evaluator. Known failure replays are diagnostic, not independent evidence.','',
        '| Profile | Safe/N | Unsafe missions | Critical ticks | Capped time s | Work/goal kJ | Mild crossings | Strategic departures | Loss | 90% + zero violations |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for s in rank:
        work='n/a' if s['work_per_safe_goal_j'] is None else f'{s["work_per_safe_goal_j"]/1000:.2f}'
        lines.append(f'| {s["profile"]} | {s["safe"]}/{s["n"]} | {s["safety_bad_cases"]} | {s["critical_violation_ticks"]} | {s["mean_capped_time_s"]:.2f} | {work} | {s["mild_safe_crossings_no_reverse"]}/{s["mild_patch_missions"]} | {s["strategic_return_distinct_departures"]} | {s["balanced_loss"]:.3f} | {s["strict_qualification"]} |')
    lines+=['','Qualification is a hard gate; balanced loss ranks nonqualified exploratory systems. Noncritical hazard exposure does not disqualify a candidate. Failure-capped time charges 160 s for unsuccessful missions. Positive shaft work is not battery energy.','', '## Selection and integration',f'Frozen new candidate: **{selection["candidate"]}**, parent {selection["parent"]}. Screening promotion gate: {selection["screen_promotion_supported"]}.']
    if final_candidate is not None:lines+=['',f'Confirmation: {confirmation}. No new winner is selected on this cohort.']
    lines+=['','## Mechanism contrasts']
    for q in contrasts:lines.append(f'- {q["profile"]} versus {q["parent"]}: safe completion {q["reference_safe"]}→{q["candidate_safe"]}; paired wins/losses {q["wins"]}/{q["losses"]}; new unsafe missions {q["new_unsafe_missions"]}; capped time change {q["delta_capped_time_s"]:+.2f} s; safety/completion noninferior: {q["noninferior_safety_completion"]}.')
    lines+=['','## Why each configuration fails (terminal mechanism and investigation)']
    for s in rank:
        rr=grouped[s['profile']];bad=[r for r in rr if not r['safe']];cnt=Counter(r['terminal_mechanism'] for r in bad)
        lines.append(f'### {s["profile"]}')
        lines.append(f'{len(bad)} unsuccessful outcomes. Moving warnings: {sum(r["moving_warning_events"] for r in rr)}; low-speed Continue decisions: {sum(r["continue_at_low_speed"] for r in rr)}; failed route requests: {sum(r["plan_requests_failed"] for r in rr)}. Added anchors: {s["additional_history_candidates"]}; alarm deferrals: {s["reserve_deferred_ticks"]}; copied exclusion-only restored route in {s["exclusion_probe_restored_route"]}/{s["probe_available"]} probed episodes.')
        for k,v in cnt.most_common():lines.append(f'- {k}: {v}. {RECOMMENDATIONS.get(k,"Inspect exact episode logs; terminal reason alone is not causality.")}')
        if bad:lines.append('Inspect cases '+', '.join(f'{r["case"]:04} ({r["condition"]})' for r in bad)+'.')
    lines+=['','## Interpretation limits','- No privileged terrain truth is available to policies; evaluator truth appears only in offline diagnostics.','- Copied-map measurements add instrumentation compute; the study is not a runtime-computation comparison.','- A return is credited only when recorded commit, observed anchor arrival and distinct actual departure agree. No activation means no demonstrated executed-return benefit.','- The copied-map audit changes only belief copies. It is not a safe route execution test.','- Measured reverse motion and native anchor geometry do not guarantee future traction or a safe return.','- Two fresh screening blocks plus four known failure replays, and three fresh confirmation blocks, support targeted investigation, not a precise population reliability estimate.','- Full individual action, cost, return and guard logs plus first critical observations are stored under cases/.']
    (out/'diagnostic_report.md').write_text('\n'.join(lines)+'\n')
    status=dict(completed=len(rows),full_expected=len(names)*len(d['cases']),bank_complete=True,errors=0,evaluator_consistency_ok=True,fairness_ok=True,stage=m['family'],frozen_candidate=selection['candidate'])
    write(out/'status.json',status);return selection,status


def run_stage(root,stage,r,prior,runtime,bank,parents,args,screen=None,selection=None):
    out=root/stage;cases=create_cases(r,prior,stage,screen)
    d=make_design(r,cases,'Recovery measurement '+stage+'; native trigger experiments')
    manifest=dict(family='focused_'+stage,reference=r['id'],design=d['id'],profiles=bank,aliases={n:n for n in bank},package_sources=package_sources(),runtime=runtime,maps=args.maps,parents=parents,selection_meta=selection or {},prior_manifest_id=prior['manifest_id'],evidence_hashes={p.name:sha(p) for p in sorted(E.iterdir()) if p.is_file()})
    write_manifest(out,d,manifest);preflight(out,d,manifest,args.timeout)
    tasks=[(i,n) for i in range(len(cases)) for n in bank];errors={};start=time.monotonic()
    print(f'{stage}: {len(cases)} matched missions × {len(bank)} profiles = {len(tasks)} episodes. Resume reuses validated completed records.',flush=True)
    # Actual physics smoke block is PART of the 495, not extra trials.
    # Stop on infrastructure/evaluator errors before dispatching the large bank.
    smoke_seed=next(c['seed'] for c in cases if c['label']=='nominal:visible')
    first=[i for i,c in enumerate(cases) if c['seed']==smoke_seed and c['label'] in ('nominal:visible','stress:offset_core')]
    require(len(first)==2,'Missing smoke cases')
    smoke=[q for q in tasks if q[0] in first or (stage=='screen' and globals().get('MEASURE_REPLAY_CHECK') is not None and cases[q[0]]['seed'] in range(15081000,15081003) and q[1] in BASES)];remaining=[q for q in tasks if q not in smoke]
    count=0
    for batch_i,batch in enumerate((smoke,remaining)):
        with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            fs={ex.submit(execute,out,d,manifest,i,n,args.timeout):(i,n) for i,n in batch}
            for fut in cf.as_completed(fs):
                count+=1;i,n=fs[fut]
                try:
                    q,how=fut.result()
                    require(q['native_hazard_matches'] and q['native_violations_match'],'Evaluator consistency failed')
                    print(f'[{stage} {count}/{len(tasks)}] {i:04} {n} {how} safe={q["safe"]} terminal={q["terminal_mechanism"] or "goal"} t={q["time_s"]:.1f} violations={q["violations"]}',flush=True)
                except Exception as e:
                    errors[f'{i:04}/{n}']=repr(e);print(f'ERROR {i:04}/{n}: {e}',flush=True)
                if count%5==0 or count==len(tasks):write(out/'errors.json',errors);write(out/'progress.json',dict(completed_in_request=count,requested=len(tasks),errors=len(errors),elapsed_wall_s=time.monotonic()-start))
        write(out/'errors.json',errors);write(out/'progress.json',dict(completed_in_request=count,requested=len(tasks),errors=len(errors),elapsed_wall_s=time.monotonic()-start))
        if errors:break
        if batch_i==0 and stage=='screen' and globals().get('MEASURE_REPLAY_CHECK') is not None:MEASURE_REPLAY_CHECK(out,d)
    if errors:
        write(out/'status.json',dict(bank_complete=False,errors=len(errors),requested=len(tasks)));raise RuntimeError('Infrastructure errors; inspect worker logs and resume the same command. No selection from incomplete results.')
    chosen,status=stage_report(out,d,manifest,parents,selection);status['elapsed_wall_s']=time.monotonic()-start;write(out/'status.json',status)
    print(json.dumps(status,indent=2),flush=True);return d,chosen


def pack(root,target):
    target=target.expanduser().resolve();target.parent.mkdir(parents=True,exist_ok=True)
    require(root not in target.parents,'Save summary ZIP outside experiment directory')
    names=('comparison.csv','summary.csv','ranking.csv','paired.csv','case_pairs.csv','first_divergences.csv','failure_cases.csv','failure_breakdown.csv','fairness_audit.csv','mechanism_contrasts.csv','frozen_candidate.json','confirmation_result.json','manifest.json','design.json','status.json','errors.json','progress.json','diagnostic_report.md','preflight.json')
    detailed=('explanation.md','metrics.json','actions.csv','commit_costs.csv','decision_candidates.csv','guard_ticks.csv','recovery_events.csv','plan_requests.csv','policy_checks.csv','policy_steps.csv','reserve_gate.csv','directed_anchors.csv','directed_rejections.csv','return_evidence.csv','map_layer_probes.csv','first_critical.json')
    tmp=target.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n in ('historical_omr_ranking.csv','historical_selection.md','study_protocol.json','frozen_candidate.json'):
            f=root/n
            if f.exists():z.write(f,n)
        for stage in ('screen','confirm'):
            out=root/stage
            if not (out/'manifest.json').exists():continue
            for n in names:
                f=out/n
                if f.exists():z.write(f,str(f.relative_to(root)))
            d=read(out/'design.json');m=read(out/'manifest.json')
            for i,c in enumerate(d['cases']):
                for n in m['profiles']:
                    f=folder(out,i,c,n)
                    if not (f/'metrics.json').exists():continue
                    q=read(f/'metrics.json')
                    if q['safe'] and not q['strategic_reverts'] and not q['exclusion_probe_restored_route'] and c['label'] not in ('stress:mild_shortcut','stress:heterogeneous','stress:offset_core'):continue
                    for name in detailed:
                        p=f/name
                        if p.is_file():z.write(p,str(p.relative_to(root)))
    os.replace(tmp,target);print('Summary + targeted details:',target,'MiB',round(target.stat().st_size/1048576,2),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--stage',choices=('all','screen','confirm','pack'),default='all');ap.add_argument('--jobs',type=int,default=2);ap.add_argument('--timeout',type=float,default=900.);ap.add_argument('--maps',action='store_true',help='Save selected actual maps; trajectory traces always retained');ap.add_argument('--zip',type=Path)
    a=ap.parse_args();root=a.out.expanduser().resolve();require(1<=a.jobs<=12 and a.timeout>0,'Invalid jobs/timeout')
    if a.stage=='pack':require(a.zip is not None,'Specify --zip');pack(root,a.zip);return
    r,prior,runtime=source_contract();safe_out(root,r);root.mkdir(parents=True,exist_ok=True)
    bank,parents=screen_bank();require(budget()==495 and len(bank)==10,'Trial budget mismatch');historical_selection(root)
    protocol=dict(screen_seed=SCREEN_SEED,screen_worlds=SCREEN_WORLDS,screen_conditions=sorted(SCREEN_LABELS),screen_profiles=bank,screen_trials=240,confirmation_seed=FINAL_SEED,confirmation_worlds=FINAL_WORLDS,confirmation_trials=255,total=495,reference_rank=list(BASES),parents=parents,selection_rule='Strict safety/completion noninferiority to parent and lower balanced loss; if none, freeze strongest exploratory candidate. No re-selection after confirmation.',maps=a.maps,source_hashes=package_sources(),historical_manifest=prior['manifest_id'])
    locked(root/'study_protocol.json',protocol)
    if a.stage in ('all','screen'):
        sd,chosen=run_stage(root,'screen',r,prior,runtime,bank,parents,a)
        locked(root/'frozen_candidate.json',chosen)
    else:
        sd=read(root/'screen'/'design.json');chosen=read(root/'frozen_candidate.json');st=read(root/'screen'/'status.json');sm=read(root/'screen'/'manifest.json');require(st['bank_complete'] and st['errors']==0 and st['evaluator_consistency_ok'] and st['fairness_ok'] and chosen==read(root/'screen'/'frozen_candidate.json') and chosen['screen_manifest']==sm['manifest_id'] and chosen['profile']==bank[chosen['candidate']],'Screening incomplete or frozen choice mismatch')
    if a.stage in ('all','confirm'):
        fb=final_bank(bank,chosen['candidate'],parents);require(len(fb)==5,'Confirmation bank mismatch');run_stage(root,'confirm',r,prior,runtime,fb,{chosen['candidate']:chosen['parent']},a,sd,chosen)
    if a.zip:pack(root,a.zip)

if __name__=='__main__':main()
