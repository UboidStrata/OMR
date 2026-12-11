#!/usr/bin/env python3
"""Build aggregate, paired, factorial and per-case diagnostic reports from completed episodes.
No simulation calls. No selection based on hazard exposure or successful-only effort.
"""
import argparse, itertools, json, math, statistics as st
from collections import Counter,defaultdict
from pathlib import Path
from copy import deepcopy
import numpy as np
from run_study import read,write,csvout
from profiles import FACTORIAL
from diagnostics import first_divergence


def folder(out,i,c,name):return Path(out)/'cases'/f'{i:04}_{c["label"].replace(":","_")}'/name

def avg(seq):
    z=list(seq);return float(st.mean(z)) if z else None

def cap(r,h):return min(float(r['time_s']),h) if r['safe'] else h

def physical_bad(r):return int(r['violations'])>0 or bool(r.get('rollover_or_offmap',False))

def stats(rows,h,expected=None):
    n=len(rows);s=[r for r in rows if r['safe']];m=[r for r in rows if r['distinct_mild_patch_present']];
    if not n:return dict(n=0)
    by=defaultdict(list)
    for r in rows:by[r['condition']].append(r)
    totalwork=float(sum(r['work_j'] for r in rows));bad=sum(physical_bad(r) for r in rows)
    full=expected is not None and n==expected
    return dict(n=n,complete=full,safe=len(s),safe_rate=len(s)/n,goals=sum(r['success'] for r in rows),critical_violation_cases=sum(r['violations']>0 for r in rows),critical_violation_ticks=sum(r['violations'] for r in rows),rollover_offmap=sum(bool(r.get('rollover_or_offmap')) for r in rows),safety_bad_cases=bad,worst_condition_safe_rate=min(sum(r['safe'] for r in q)/len(q) for q in by.values()),mean_capped_time_s=avg(cap(r,h) for r in rows),mean_success_time_s=avg(r['time_s'] for r in s),mean_success_distance_m=avg(r['distance_m'] for r in s),mean_success_work_j=avg(r['work_j'] for r in s),total_work_j=totalwork,work_per_safe_goal_j=totalwork/len(s) if s else None,mean_work_per_attempt_j=totalwork/n,mean_hazard_s=avg(r['hazard_s'] for r in rows),mean_noncritical_hazard_s=avg(r['noncritical_hazard_s'] for r in rows),mean_noncritical_soft_s=avg(r['noncritical_soft_s'] for r in rows),mean_critical_exposure_s=avg(r['critical_exposure_s'] for r in rows),retreats=sum(r['retreats'] for r in rows),completed_retreats=sum(r['retreats_completed'] for r in rows),replans=sum(r['replans'] for r in rows),strategic_reverts=sum(r['strategic_reverts'] for r in rows),continue_without_alternative=sum(r['continue_without_finite_alternative'] for r in rows),continue_low_speed=sum(r['continue_at_low_speed'] for r in rows),guard_deferrals=sum(r['guard_deferred_ticks'] for r in rows),mild_patch_missions=len(m),mild_safe_crossings_no_reverse=sum(r['distinct_mild_safe_crossing_no_reverse'] for r in m),mild_crossing_approach_plan=sum(r['approach_plan_mild_core_contact'] for r in m),initial_mild_core_plan=sum(r['initial_plan_mild_core_contact'] for r in m),mean_mild_lateral_deviation_m=avg(r['first_mild_crossing_lateral_max_m'] for r in m if r['first_mild_crossing_lateral_max_m'] is not None and r['safe']),qualified_90=bool(full and bad==0 and len(s)/n>=.90))

def ranking(s):
    # Safety first, reliability second, then worst condition, then capped time and all-attempt work per delivered mission.
    return (s.get('safety_bad_cases',10**9)>0,s.get('safety_bad_cases',10**9),s.get('critical_violation_ticks',10**9),-s.get('safe_rate',0),-s.get('worst_condition_safe_rate',0),s.get('mean_capped_time_s',math.inf),math.inf if s.get('work_per_safe_goal_j') is None else s['work_per_safe_goal_j'],s.get('profile',''))

def bootstrap(pairs,seed=1752):
    by=defaultdict(list)
    for a,b in pairs:by[a['seed']].append(float(b['safe'])-float(a['safe']))
    if len(by)<2:return None,None,len(by)
    blocks=list(by.values());rng=np.random.default_rng(seed);n=len(blocks)
    means=[]
    for indices in rng.integers(0,n,size=(3000,n)):
        d=[v for i in indices for v in blocks[i]];means.append(float(np.mean(d))*100)
    return float(np.quantile(means,.025)),float(np.quantile(means,.975)),n

def pair_metrics(a,b,h):
    aa={r['case_id']:r for r in a};bb={r['case_id']:r for r in b};p=[(aa[k],bb[k]) for k in sorted(aa.keys()&bb.keys())]
    if not p:return dict(n=0)
    j=[(x,y) for x,y in p if x['safe'] and y['safe']];m=[(x,y) for x,y in p if x['distinct_mild_patch_present']]
    lo,hi,blocks=bootstrap(p);delta=lambda subset,k:avg(y[k]-x[k] for x,y in subset)
    xs=sum(x['safe'] for x,y in p);ys=sum(y['safe'] for x,y in p);wx=sum(x['work_j'] for x,y in p);wy=sum(y['work_j'] for x,y in p)
    return dict(n=len(p),world_blocks=blocks,reference_safe=xs,candidate_safe=ys,delta_safe_pp=100*(ys-xs)/len(p),safe_pp_ci_low=lo,safe_pp_ci_high=hi,both_safe=len(j),wins=sum(y['safe'] and not x['safe'] for x,y in p),losses=sum(x['safe'] and not y['safe'] for x,y in p),both_fail=sum(not x['safe'] and not y['safe'] for x,y in p),new_critical_cases=sum(y['violations']>x['violations'] for x,y in p),reference_safety_bad=sum(physical_bad(x) for x,y in p),candidate_safety_bad=sum(physical_bad(y) for x,y in p),delta_capped_time_s=avg(cap(y,h)-cap(x,h) for x,y in p),joint_delta_time_s=delta(j,'time_s'),joint_delta_distance_m=delta(j,'distance_m'),joint_delta_work_j=delta(j,'work_j'),reference_work_per_goal_j=wx/xs if xs else None,candidate_work_per_goal_j=wy/ys if ys else None,mean_hazard_delta_s=delta(p,'hazard_s'),noncritical_soft_delta_s=delta(p,'noncritical_soft_s'),noncritical_hazard_delta_s=delta(p,'noncritical_hazard_s'),critical_exposure_delta_s=delta(p,'critical_exposure_s'),retreat_delta=sum(y['retreats']-x['retreats'] for x,y in p),mild_n=len(m),mild_crossing_wins=sum(y['distinct_mild_safe_crossing_no_reverse'] and not x['distinct_mild_safe_crossing_no_reverse'] for x,y in m),mild_crossing_losses=sum(x['distinct_mild_safe_crossing_no_reverse'] and not y['distinct_mild_safe_crossing_no_reverse'] for x,y in m),initial_plan_core_delta_m=delta(m,'initial_plan_mild_core_length_m'),approach_plan_core_delta_m=delta(m,'approach_plan_mild_core_length_m'))


def platform(p):
    q=deepcopy(p);q.pop('strategy',None);return q

def factorial_name(f):
    g,d,l,o=f
    return ('guard_balanced' if g else 'compact')+('_direct' if d else '')+('_localmap' if l else '')+('_noprop' if o else '')


def factorial(rows,h):
    factors=('balanced_guard','lower_risk_weight','legacy_local_map','disable_slip_alarm_propagation');by={(r['case_id'],r['profile']):r for r in rows};ids=sorted({r['case_id'] for r in rows})
    # Only case-level complete 16-cell blocks are used for main and interaction effects.
    bits=list(itertools.product((0,1),repeat=4));ids=[k for k in ids if all((k,factorial_name(f)) in by for f in bits)]
    if not ids:return [],[],[]
    def value(r,k):return float(r['safe']) if k=='safe' else cap(r,h) if k=='capped_time' else float(r[k])
    metrics=('safe','capped_time','work_j','distinct_mild_safe_crossing_no_reverse','retreats','noncritical_hazard_s')
    contrast=[];main=[];inter=[]
    for i,n in enumerate(factors):
        data=defaultdict(list)
        for f in bits:
            if f[i]:continue
            ff=list(f);ff[i]=1;ff=tuple(ff);pairs=[(by[k,factorial_name(f)],by[k,factorial_name(ff)]) for k in ids];p=pair_metrics([a for a,b in pairs],[b for a,b in pairs],h)
            contrast.append(dict(factor=n,reference=factorial_name(f),candidate=factorial_name(ff),**p))
            for k in metrics:
                data[k]+=[value(b,k)-value(a,k) for a,b in pairs]
        main.append(dict(factor=n,complete_cases=len(ids),matched_contrasts=len(data['safe']),**{k+'_delta':avg(v) for k,v in data.items()}))
    for i,j in itertools.combinations(range(4),2):
        vals=defaultdict(list)
        for f in bits:
            if f[i] or f[j]:continue
            variants=[]
            for a,b in ((0,0),(1,0),(0,1),(1,1)):
                q=list(f);q[i]=a;q[j]=b;variants.append(factorial_name(q))
            for case in ids:
                rr=[by[case,n] for n in variants]
                for k in metrics:
                    a,b,c,d=[value(r,k) for r in rr];vals[k].append(d-b-c+a)
        inter.append(dict(factor_a=factors[i],factor_b=factors[j],complete_cases=len(ids),contrasts=len(vals['safe']),**{k+'_difference_of_differences':avg(v) for k,v in vals.items()}))
    return main,contrast,inter


def format_value(x,decimals=2):return '—' if x is None else f'{x:.{decimals}f}' if isinstance(x,float) else str(x)


def build(out,requested=None):
    out=Path(out);d=read(out/'design.json');m=read(out/'manifest.json');profiles=m['profiles'];h=float(d['horizon_s']);rows=[]
    for i,c in enumerate(d['cases']):
        for name in profiles:
            p=folder(out,i,c,name)/'metrics.json'
            if p.exists():
                r=read(p)
                if r.get('case_id')!=c['id'] or r.get('profile')!=name or r.get('manifest_id')!=m['manifest_id']:raise RuntimeError('Cached metrics identity mismatch: '+str(p))
                rows.append(r)
    groups=defaultdict(list)
    for r in rows:groups[r['profile']].append(r)
    summaries=[];overall=[]
    for name in profiles:
        rr=groups[name]
        if not rr:continue
        s=dict(profile=name,policy=profiles[name]['strategy'],condition='overall',**stats(rr,h,len(d['cases'])));overall.append(s);summaries.append(s)
        for label in sorted({r['condition'] for r in rr}):
            summaries.append(dict(profile=name,policy=profiles[name]['strategy'],condition=label,**stats([r for r in rr if r['condition']==label],h,sum(c['label']==label for c in d['cases']))))
    overall.sort(key=ranking);csvout(out/'comparison.csv',rows);csvout(out/'summary.csv',summaries);csvout(out/'ranking.csv',overall)
    # Pair every arm to Compact; pair all exact shared platforms across policies as well.
    pairs=[];pair_specs=set()
    if groups.get('compact'):
        for name in profiles:
            if name!='compact' and groups[name]:pair_specs.add(('compact',name,'compact_reference'))
    for a,b in itertools.product(profiles,repeat=2):
        if groups[a] and groups[b] and profiles[a]['strategy']=='reactive' and profiles[b]['strategy']=='omr' and platform(profiles[a])==platform(profiles[b]):pair_specs.add((a,b,'matched_policy'))
    for a,b,kind in sorted(pair_specs):
        pairs.append(dict(reference=a,candidate=b,comparison_type=kind,**pair_metrics(groups[a],groups[b],h)))
    csvout(out/'paired.csv',pairs)
    # Per-case contrasts for the exact core references, plus matched-policy variants.
    by={(r['case'],r['profile']):r for r in rows};divs=[];case_pairs=[]
    for i,c in enumerate(d['cases']):
        tls={}
        for a,b,kind in sorted(pair_specs):
            if (i,a) not in by or (i,b) not in by:continue
            ra,rb=by[i,a],by[i,b]
            case_pairs.append(dict(case=i,case_id=c['id'],seed=c['seed'],condition=c['label'],reference=a,candidate=b,comparison_type=kind,reference_safe=ra['safe'],candidate_safe=rb['safe'],reference_terminal=ra['terminal_mechanism'],candidate_terminal=rb['terminal_mechanism'],delta_capped_time_s=cap(rb,h)-cap(ra,h),delta_work_j=rb['work_j']-ra['work_j'],delta_distance_m=rb['distance_m']-ra['distance_m'],delta_violations=rb['violations']-ra['violations'],reference_crossing=ra['distinct_mild_safe_crossing_no_reverse'],candidate_crossing=rb['distinct_mild_safe_crossing_no_reverse']))
            # Keep detailed divergence records for all outcome disagreements, all matched-policy pairs,
            # and the four historical OMR profiles. Other per-case traces remain available.
            if kind!='matched_policy' and ra['safe']==rb['safe'] and b not in ('local_direct','local_direct_narrow','guard_balanced','reactive_compact','reactive_guard_balanced'):continue
            for q in (a,b):
                if q not in tls:tls[q]=read(folder(out,i,c,q)/'timeline.json')
            delta=first_divergence(tls[a],tls[b]);f=delta['first_command_difference'] or {};event=delta['first_event_difference'] or {};pose=delta['first_pose_separation'] or {}
            divs.append(dict(case=i,seed=c['seed'],condition=c['label'],reference=a,candidate=b,comparison_type=kind,reference_safe=ra['safe'],candidate_safe=rb['safe'],first_command_difference_s=f.get('t_s'),first_pose_separation_s=pose.get('t_s'),first_event_difference_s=event.get('t_s'),command_reference=f.get('reference'),command_candidate=f.get('candidate'),event_reference=event.get('reference'),event_candidate=event.get('candidate'),plan_version_difference=delta['first_plan_version_difference']))
    csvout(out/'case_pairs.csv',case_pairs);csvout(out/'first_divergences.csv',divs)
    failures=[r for r in rows if not r['safe']];csvout(out/'failure_cases.csv',failures)
    fr=Counter((r['profile'],r['condition'],r['terminal_mechanism']) for r in failures);csvout(out/'failure_breakdown.csv',[dict(profile=a,condition=b,terminal_reason=c,count=n) for (a,b,c),n in sorted(fr.items())])
    # Per-case best observed outcomes are diagnostic upper bounds, not a deployable oracle.
    best=[]
    for i,c in enumerate(d['cases']):
        rr=[r for r in rows if r['case']==i and r['safe']]
        if rr:best.append(dict(case=i,condition=c['label'],seed=c['seed'],safe_profiles=len(rr),fastest_profile=min(rr,key=lambda r:r['time_s'])['profile'],fastest_s=min(r['time_s'] for r in rr),least_work_profile=min(rr,key=lambda r:r['work_j'])['profile'],least_work_j=min(r['work_j'] for r in rr)))
        else:best.append(dict(case=i,condition=c['label'],seed=c['seed'],safe_profiles=0))
    csvout(out/'case_best_observed.csv',best)
    main,contrasts,inter=factorial(rows,h);csvout(out/'factorial_effects.csv',main);csvout(out/'factorial_contrasts.csv',contrasts);csvout(out/'factorial_interactions.csv',inter)
    # Qualification is independent of noncritical exposure. Do not silently relax the 90% threshold.
    replays=[r for r in rows if r.get('replay_status') in ('matched','mismatch')];replay_ok=not any(r['replay_status']=='mismatch' for r in replays)
    evaluator_ok=all(r.get('native_violations_match',False) and r.get('native_hazard_matches',False) and r.get('information_mode')=='normal' for r in rows)
    full=len(rows)==len(profiles)*len(d['cases'])
    chosen={};explore={}
    for pol in ('omr','reactive'):
        elig=[s for s in overall if s['policy']==pol and s['complete'] and (pol=='reactive' or (not profiles[s['profile']]['legacy'] and profiles[s['profile']]['overrides'].get('monitor_actions_enabled',True) and profiles[s['profile']]['overrides'].get('allow_revert',True)))]
        q=[s for s in elig if s['qualified_90']];chosen[pol]=q[0]['profile'] if full and replay_ok and evaluator_ok and q else None
        explore[pol]=elig[0]['profile'] if elig else None
    frozen_candidates=None
    if m['family']=='validate':
        # The held-out cohort may accept or reject the FROZEN candidates, never choose a new one.
        frozen_candidates={pol:m['aliases']['selected_'+pol] for pol in ('omr','reactive')}
        scores={q['profile']:q for q in overall}
        explore=dict(frozen_candidates)
        chosen={pol:(name if full and replay_ok and evaluator_ok and scores.get(name,{}).get('qualified_90') else None) for pol,name in frozen_candidates.items()}
    selection=dict(complete=full,manifest_id=m['manifest_id'],stage=m['family'],source_hashes=m['package_sources'],native_sources=d['source_hashes'],used_seeds=sorted({c['seed'] for c in d['cases']}),used_physical_sha256=sorted({c['physical_sha256'] for c in d['cases']}),selected=chosen,exploratory_best=explore,selected_profiles={k:profiles[v] for k,v in chosen.items() if v is not None},exploratory_profiles={k:profiles[v] for k,v in explore.items() if v is not None},baseline_replay_ok=replay_ok,evaluator_consistency_ok=evaluator_ok,qualified_90_definition='At least 90% native safe completion, zero critical violation ticks and zero rollover/off-map outcomes; hazard exposure is diagnostic only. No claim of formal safety.',aliases=m.get('aliases',{}),frozen_validation_candidates=frozen_candidates)
    write(out/'selection.json',selection)
    # Source / actual run contract verification, including the matched-policy resolved config.
    fairness=[]
    for a,b,kind in sorted(pair_specs):
        if kind!='matched_policy':continue
        rr=[(by[i,a],by[i,b]) for i in range(len(d['cases'])) if (i,a) in by and (i,b) in by]
        fairness.append(dict(reference=a,candidate=b,n=len(rr),identical_profile_except_strategy=platform(profiles[a])==platform(profiles[b]),all_resolved_configs_equal=all(x['resolved_config_sha256']==y['resolved_config_sha256'] for x,y in rr),same_physics_and_controller=all(x['controller']==y['controller'] and x['simulator_sha256']==y['simulator_sha256'] and x['physical_sha256']==y['physical_sha256'] and x['hidden_sha256']==y['hidden_sha256'] and x['sensor_seed']==y['sensor_seed'] for x,y in rr),normal_information=all(x['information_mode']==y['information_mode']=='normal' for x,y in rr),map_update_control=profiles[a]['propagation'],alarm_slope_floor_suppressed=profiles[a]['share_map']))
    csvout(out/'fairness_audit.csv',fairness)
    fairness_ok=all(q['identical_profile_except_strategy'] and q['all_resolved_configs_equal'] and q['same_physics_and_controller'] and q['normal_information'] for q in fairness)
    if not fairness_ok:
        selection['selected']={'omr':None,'reactive':None};selection['selected_profiles']={};write(out/'selection.json',selection)
    selection['fairness_ok']=fairness_ok;write(out/'selection.json',selection)
    # Detailed markdown with measured results and cautious interpretations.
    lines=['# OMR root-cause investigation — recorded results','','**This is a diagnostic simulation study, not a field qualification.**',f'Family: {m["family"]}. Recorded {len(rows)}/{len(profiles)*len(d["cases"])} profile–mission pairs; {len(d["cases"])} matched missions, {len({c["seed"] for c in d["cases"]})} world blocks. Missing runs are not counted as navigation failures.',f'Baseline replay checks: {len(replays)} comparable episodes; all reproduced: {replay_ok}. Evaluator sample consistency: {evaluator_ok}. Matched-policy configuration/physics contracts: {fairness_ok}.','', '## Aggregate ranking','', '| Profile | Safe / N | Critical violations | Capped time s | Work/goal kJ | Mild crossings | 90% gate |','|---|---:|---:|---:|---:|---:|---|']
    for q in overall:lines.append(f'| {q["profile"]} | {q["safe"]}/{q["n"]} | {q["critical_violation_ticks"]} | {format_value(q["mean_capped_time_s"])} | {format_value(None if q["work_per_safe_goal_j"] is None else q["work_per_safe_goal_j"]/1000)} | {q["mild_safe_crossings_no_reverse"]}/{q["mild_patch_missions"]} | {q["qualified_90"]} |')
    lines+=['','Ranking is lexicographic: safety, safe completion, worst-condition rate, capped time, all-attempt positive shaft work per safe completion. Work is not battery electrical energy. Failed missions receive the full time budget; their measured work remains in the numerator. Noncritical hazard exposure is reported, not a gate.','', '## Qualification',('Validation: candidates frozen from calibration; ranking below is descriptive, not re-selection.' if frozen_candidates else 'Development/calibration selection only.'),f'- Selected OMR: {selection["selected"]["omr"] or "none"}; exploratory best: {explore["omr"] or "none"}.',f'- Selected Reactive: {selection["selected"]["reactive"] or "none"}; exploratory best: {explore["reactive"] or "none"}.','- A 90% observed rate on two development worlds does not establish a 90% population reliability. Validation uses disjoint worlds.','', '## Reactive fairness and mechanism attribution','Reactive is the native `Reactive` policy, not ROS2 Nav2. It has the same checked motion stack, raw sensing model, wheel-contact simulator, physical recovery and mission evaluator. It replans on blockage/off-path/controller stop; OMR additionally has commitment monitoring and strategic candidate scoring. Equal initial seeds do not imply identical future observations after trajectories diverge. No legitimate Reactive capability is removed. The `common` and `contact_only` controls equalize the *map update rules*, not the realized maps; `contact_only` suppresses OMR-only slope alarm propagation too. `no_monitor` preserves raw monitor scores but disables alarm-driven decisions; blocked-path deliberation remains. `no_revert` disables strategic return but retains physical recovery. `original_pp` is paired across both strategies.','', '## Most frequent terminal mechanisms (all arms, descriptive)','']
    for reason,n in Counter(r['terminal_mechanism'] for r in failures).most_common():lines.append(f'- {reason or "unspecified"}: {n} failed attempts. These counts span repeated cases and are not independent samples.')
    lines+=['','## Matched policy contrasts','', '| Reactive | OMR | N | Safe R → O | OMR-only wins | Reactive-only wins | OMR − R pp |','|---|---|---:|---|---:|---:|---:|']
    for p in pairs:
        if p['comparison_type']=='matched_policy' and p['n']:lines.append(f'| {p["reference"]} | {p["candidate"]} | {p["n"]} | {p["reference_safe"]} → {p["candidate_safe"]} | {p["wins"]} | {p["losses"]} | {p["delta_safe_pp"]:.2f} |')
    lines+=['','`first_divergences.csv` records the earliest measured command/event/pose difference; subsequent observation differences are endogenous. This locates where to inspect the logs, not an automatic causal verdict.','', '## Factorial mechanism study','The 16 OMR arms cross guard (native/balanced), risk weights (.7/.35), old local-contact moments (off/on), and alarm-driven slip propagation (on/off). The old local model still inherits a shared prior in unvisited cells. The separate mixture prior arms reproduce the unsuccessful spatial-belief experiment. These are not assumed to improve performance.','']
    for q in main:lines.append(f'- {q["factor"]}: averaged paired safe-success change {100*q["safe_delta"]:+.2f} pp, capped time {q["capped_time_delta"]:+.2f} s, work per attempt {q["work_j_delta"]:+.1f} J, using {q["complete_cases"]} complete case blocks.')
    lines+=['','Main effects are averaged over other factor levels; inspect `factorial_contrasts.csv` and `factorial_interactions.csv` because combining two improvements can worsen performance. The crossing contrast is averaged over all cases, so use the mild-patch-specific paired columns for that objective.','', '## Reading the individual explanations','Open `cases/<case>/<profile>/explanation.md`, `actions.csv`, `decision_candidates.csv`, `commit_costs.csv`, `plan_requests.csv`, `guard_ticks.csv` and `trace.json`. Belief snapshots and offline region summaries exist only for requested map-capture runs. Plan-cost probes compare the selected route and straight line on a copied belief; the straight line is not claimed executable, and costs exclude temporary endpoint relaxation/search-specific masks. The original raw scores and actual geometry checks remain authoritative.','', '## Next action','If diagnosis is complete, run calibration on new development worlds, then freeze the selected settings for independent validation. Do not change parameters while inspecting validation results. If no configuration meets the gate, report that outcome rather than choosing a convenient success subset.']
    (out/'diagnostic_report.md').write_text('\n'.join(lines)+'\n')
    return dict(completed=len(rows),full_expected=len(profiles)*len(d['cases']),bank_complete=full,baseline_replay_ok=replay_ok,evaluator_consistency_ok=evaluator_ok,fairness_ok=fairness_ok,selected=selection['selected'],exploratory_best=explore)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();print(json.dumps(build(a.out),indent=2))
