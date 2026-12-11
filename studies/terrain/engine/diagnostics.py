"""Offline-only interpretation of measured runs. No policy imports or feedback.
All cause labels distinguish terminal mechanism from hypotheses. Terrain truth is
used only after execution, never in parameter selection during an episode.
"""
from collections import Counter
from pathlib import Path
import math, json, statistics as st
import numpy as np
from run_study import row_from, csvout, write, read
from run_belief import extra_metrics


def fmt(x):
    return f'{x:.2f}' if isinstance(x,(int,float)) else str(x)

def finite(x):
    return isinstance(x,(int,float)) and math.isfinite(x)


def reason_counts(seq):
    return dict(Counter(str(x) for x in seq if x is not None and x!=''))


def exposure(tr):
    """Use the *native* evaluator's centre-cell definitions; do not infer real sand safety."""
    d=tr['log']['diagnostics']; l=tr['log']; terr=tr['terrain']
    soft=np.asarray(l['soft_gt'],float); slope=np.asarray(l['slope_gt'],float);haz=np.asarray(l['hazard'],bool)
    dt=np.array([float(q['post_t'])-float(q['pre_t']) for q in d]);
    assert len(dt)==len(soft)==len(slope)==len(haz)
    rock=np.asarray(terr['rock'],bool);res=float(terr['res']);half=(rock.shape[0]-1)*res/2
    xy=np.asarray([q['post_xy'] for q in d],float);ij=np.clip(np.rint((xy+half)/res).astype(int),0,rock.shape[0]-1);on_rock=rock[ij[:,1],ij[:,0]]
    lethal=(soft>.85)|(slope>32.)|on_rock
    tm=lambda mask:float(dt[mask].sum())
    # Disjoint primary time categories; extra diagnostics may overlap.
    mild=(soft>=.15)&(soft<=.50)&~haz&~lethal
    mod=(soft>.50)&(soft<=.85)&~lethal
    other=haz&~lethal&~mod
    firm=~(lethal|mild|mod|other)
    return dict(critical_exposure_s=tm(lethal),critical_sample_ticks=int(lethal.sum()),noncritical_hazard_s=tm(haz&~lethal),noncritical_soft_s=tm((soft>=.15)&~lethal),mild_nonhazard_s=tm(mild),moderate_noncritical_soft_s=tm(mod),other_noncritical_hazard_s=tm(other),remaining_noncritical_s=tm(firm),sampled_native_hazard_s=tm(haz),soft_above_085_s=tm(soft>.85),slope_above_32_s=tm(slope>32.),rock_contact_s=tm(on_rock),sampled_duration_s=float(dt.sum()))


def diagnosis(z,tr):
    r=z['result'];d=tr['log']['diagnostics'];audit=tr['audit'];gate=audit.get('gate_ticks',[])
    events=[(float(t),str(e)) for t,e in r.get('events',[])];last=d[-1];mob=r.get('mobility',{})
    warning=[q for q in d if any(e[1]=='mobility_warning' for e in q.get('events',[]))]
    releases=[q for q in gate if q.get('native_due') and not q.get('deferred')]
    raw=Counter(x for q in d if q.get('policy_called') for x in q.get('raw_alarms',[]))
    decisions=[q for q in d if q.get('decision')];continues=[q for q in decisions if q['decision']['action']=='continue'];noalt=[q for q in continues if not finite(q['decision'].get('J_revise')) and not finite(q['decision'].get('J_revert'))]
    slow_continue=[q for q in continues if q['proprio'].get('v',0)<.25]
    # Terminal failure is not a causal attribution to a module.
    failure=r.get('failure') or ('unsafe_goal' if not z['safe'] else '')
    reason=mob.get('reason') or ''
    terminal=reason if failure=='recovery_failed' and reason else failure
    stop_counts=reason_counts(q.get('controller_stop_reason') for q in d)
    plans=audit.get('plan_requests',[]);commits=audit.get('commit_diagnostics',[])
    first_warn=warning[0] if warning else None
    goal=np.asarray(tr['terrain']['goal'][:2],float);xy=np.array([d[0]['pre_pose'][:2]]+[q['post_xy'] for q in d]);dist=np.linalg.norm(xy-goal,axis=1)
    native_count=sum(q.get('native_due',False) for q in gate)
    return dict(terminal_mechanism=terminal,terminal_mobility_reason=reason,final_goal_distance_m=float(dist[-1]),min_goal_distance_m=float(dist.min()),goal_progress_m=float(dist[0]-dist[-1]),raw_map_alarm_ticks=raw['map'],raw_slip_alarm_ticks=raw['slip'],raw_att_alarm_ticks=raw['att'],accepted_alarms=int(r.get('n_alarms',0)),mobility_warning_events=len(warning),moving_warning_events=sum(q['proprio'].get('v',0)>=.50 for q in warning),first_warning_s=None if first_warn is None else first_warn['pre_t'],first_warning_speed_m_s=None if first_warn is None else float(first_warn['proprio']['v']),first_warning_slip=None if first_warn is None else float(first_warn['proprio']['slip_ema']),guard_native_due_ticks=native_count,guard_deferral_release_reasons=reason_counts(q.get('reason') for q in releases),legacy_gate_active_ticks=sum(q.get('mode') in ('trial','stable') for q in gate) if 'legacy' in audit.get('policy_variant','') else 0,continue_without_finite_alternative=len(noalt),continue_at_low_speed=len(slow_continue),controller_stop_ticks=sum(stop_counts.values()),controller_stop_reasons=stop_counts,controller_replan_attempts=int(r.get('controller_replan_attempts',0)),plan_requests=len(plans),plan_requests_failed=sum(not q['found'] for q in plans),failed_replan_requests=sum(not q['success'] for q in audit.get('replan_requests',[])),commit_count=len(commits),mobility_override_ticks=sum(not q.get('policy_called',True) for q in d),zero_command_ticks=sum(abs(q['final_command'][0])+abs(q['final_command'][1])<1e-8 for q in d),stalled_command_ticks=sum(abs(q['final_command'][0])>=.4 and abs(q['proprio']['v'])<.25 for q in d),max_hold_s=max(q.get('supervisor_hold_s',0) for q in d),final_exclusion_cells=int(mob.get('avoidance_cells',0)),rollover_or_offmap=failure in ('rollover','off_map'),last_pose=last['post_xy'])


def event_rows(tr):
    """Export measured decisions and events, with the observation at that tick."""
    rows=[];candidates=[];gate=tr['audit'].get('gate_ticks',[])
    for i,q in enumerate(tr['log']['diagnostics']):
        p=q['proprio'];g=gate[i] if i<len(gate) else {};base=dict(t_s=q['pre_t'],x_m=q['pre_pose'][0],y_m=q['pre_pose'][1],v_m_s=p['v'],slip_ema=p['slip_ema'],raw_slip=p.get('slip'),cmd_v=q['final_command'][0],cmd_w=q['final_command'][1],plan_version=q['plan_version'],raw_alarms='|'.join(q.get('raw_alarms',[])),controller_stop=q.get('controller_stop_reason'),mobility_state=q['mobility']['state'],mobility_reason=q['mobility'].get('reason'),guard_reason=g.get('reason'),guard_deferred=g.get('deferred',False))
        for t,e in q.get('events',[]):rows.append({**base,'event_t_s':t,'event':e})
        dec=q.get('decision')
        if dec:
            detail=dec.get('detail') or {}
            rows.append({**base,'event_t_s':q['pre_t'],'event':'decision:'+dec['action'],'J_continue':dec.get('J_cont'),'J_revise':dec.get('J_revise'),'J_revert':dec.get('J_revert'),'switch_margin_s':detail.get('switch_margin_s')})
            for c in detail.get('candidates',[]):
                # Full candidate geometries remain in trace.json. Keep tabular report compact.
                candidates.append({**base,'chosen':dec['action'],**{k:v for k,v in c.items() if not k.endswith('path_xy') and k!='path_xy'}})
    return rows,candidates


def timeline(tr):
    ds=tr['log']['diagnostics'];g=tr['audit'].get('gate_ticks',[])
    out=[]
    for i,q in enumerate(ds):
        z=g[i] if i<len(g) else {};p=q['proprio'];out.append(dict(t=round(float(q['pre_t']),6),xy=q['pre_pose'][:2],post_xy=q['post_xy'],command=q['final_command'],v=p['v'],slip=p['slip_ema'],version=q['plan_version'],event=q.get('event'),events=[e[1] for e in q.get('events',[])],decision=(q.get('decision') or {}).get('action'),alarms=q.get('raw_alarms',[]),guard=z.get('reason'),deferred=z.get('deferred',False),mobility=q['mobility']['state'],reason=q['mobility'].get('reason'),controller_stop=q.get('controller_stop_reason')))
    return out


def first_divergence(a,b):
    """Same-clock evidence; different action histories cause different observations thereafter."""
    result=dict(first_command_difference=None,first_pose_separation=None,first_event_difference=None,first_plan_version_difference=None)
    for x,y in zip(a,b):
        if abs(x['t']-y['t'])>1e-6:break
        if result['first_command_difference'] is None and max(abs(x['command'][i]-y['command'][i]) for i in (0,1))>.10:
            result['first_command_difference']=dict(t_s=x['t'],reference=x,candidate=y)
        if result['first_pose_separation'] is None and math.dist(x['post_xy'],y['post_xy'])>.50:
            result['first_pose_separation']=dict(t_s=x['t'],distance_m=math.dist(x['post_xy'],y['post_xy']))
        if result['first_event_difference'] is None and (x['events']!=y['events'] or x['decision']!=y['decision']):
            result['first_event_difference']=dict(t_s=x['t'],reference=x,candidate=y)
        if result['first_plan_version_difference'] is None and x['version']!=y['version']:
            result['first_plan_version_difference']=dict(t_s=x['t'],reference_version=x['version'],candidate_version=y['version'])
    return result


def belief_regions(folder,tr):
    """Offline region averages, only if actual passive arrays were saved."""
    from scipy.ndimage import label
    path=folder/'belief.npz'
    if not path.exists():return []
    soft=np.array(tr['terrain']['soft']);haz=np.array(tr['terrain']['hazard']);ids,n=label(soft>=.15,structure=np.ones((3,3),int));rows=[]
    with np.load(path,allow_pickle=False) as a:
        for k in range(1,n+1):
            m=ids==k;peak=float(soft[m].max());core=m&(soft>=min(.30,peak))
            if peak<.30:continue
            kind='distinct_mild' if peak<=.50 and not haz[m].any() else 'severe' if peak>.85 else 'intermediate'
            for i,t in enumerate(a['t']):
                item=dict(t_s=float(t),region=k,truth_peak=peak,region_kind=kind,region_cells=int(core.sum()))
                for key in ('soft','slip','stuck','cost','exclusion','blocked','evidence','local_evidence'):
                    if key in a:item[key+'_mean']=float(a[key][i][core].mean())
                rows.append(item)
    return rows


def explain(row,z,tr,folder):
    r=z['result'];a=tr['audit'];d=tr['log']['diagnostics'];events,cands=event_rows(tr)
    lines=[f'# Case {row["case"]:04} | {row["condition"]} | {row["profile"]}', '',f'World {row["seed"]}; policy {r.get("strategy")}; safe goal: {row["safe"]}.',f'Completion time {row["time_s"]:.2f} s, distance {row["distance_m"]:.2f} m, positive shaft work {row["work_j"]:.1f} J. Failure: {row["failure"] or "none"}.',f'Critical violation ticks: {row["violations"]}. Noncritical hazardous exposure {row["noncritical_hazard_s"]:.2f} s; noncritical soft-ground exposure {row["noncritical_soft_s"]:.2f} s. These are different quantities.', '', '## Terminal mechanism and measured evidence',f'- Terminal reason: {row["terminal_mechanism"] or "goal reached"}; final distance to goal {row["final_goal_distance_m"]:.2f} m.',f'- Physical retreats initiated/completed: {row["retreats"]}/{row["retreats_completed"]}; final inferred exclusion: {row["final_exclusion_cells"]} cells.',f'- Guard warning events: {row["mobility_warning_events"]}; while speed >=0.50 m/s: {row["moving_warning_events"]}. Rejected due warnings: {row["guard_deferral_release_reasons"]}.',f'- Native plan search failures: {row["plan_requests_failed"]}/{row["plan_requests"]}; unsuccessful fresh replans: {row["failed_replan_requests"]}.',f'- Controller-stop ticks: {row["controller_stop_ticks"]}; reasons {row["controller_stop_reasons"]}. Commanded-motion low-speed ticks: {row["stalled_command_ticks"]}.',f'- Continue with neither alternative finite: {row["continue_without_finite_alternative"]}; Continue with measured v <0.25 m/s: {row["continue_at_low_speed"]}.', '', '## What to investigate (hypotheses, not proven root causes)']
    term=row['terminal_mechanism']
    if term=='return_budget_exhausted':lines.append('- Recovery: the native attempt budget ended the mission. Inspect all prior anchors, resumed paths and repeated warnings. Raising the budget is an ablation, not necessarily a repair.')
    if term=='no_recent_firm_anchor':lines.append('- Recovery: no admissible recent firm anchor met native distance/history criteria. Inspect anchor-search candidates; compare shorter-firm fallback and longer-backtrack arms.')
    if term in ('backtrack_geometry_blocked','backtrack_geometry_changed','alignment_disc_unverified_or_blocked','alignment_timeout','reverse_heading_incompatible','backtrack_deviation','return_timeout'):lines.append('- Recovery feasibility/execution: terminal reason names the failing check; do not remove that safety check. Inspect native recovery diagnostic and compare measured retreat paths.')
    if term=='no_route_after_backtrack':lines.append('- Map/planner interface: physical return completed but replanning from the anchor failed. Inspect exclusions, start cell, endpoint fallback and plan request log.')
    if term=='controller_blocked' or row['controller_stop_ticks']>0:lines.append('- Tracking: a grid route is not proof of a trackable trajectory. Inspect stop reasons, checked commands, arc-rescue counters and original-vs-hybrid control pair.')
    if row['continue_without_finite_alternative'] or row['continue_at_low_speed']:lines.append('- Supervisory decisions: some Continue choices lack alternatives or occur at low speed. These are not evidence of confident traversal; inspect candidate rejections, current-path feasibility and the reactive/monitor ablations.')
    if row['moving_warning_events']:lines.append('- Mobility guard: warning during nonzero progress may be premature or may anticipate severe deterioration. Inspect subsequent velocity/slip trend and matched guard arms before classifying it unnecessary.')
    if row['distinct_mild_patch_present']:
        lines.append(f'- Mild patch plan geometry: initial core length {row["initial_plan_mild_core_length_m"]:.2f} m; approach core length {row["approach_plan_mild_core_length_m"]:.2f} m; full safe crossing without return in crossing interval: {row["distinct_mild_safe_crossing_no_reverse"]}.')
    if row['distinct_mild_patch_present'] and not row['distinct_mild_safe_crossing_no_reverse']:lines.append('- Mild crossing: no qualifying full traversal without reversal/return during crossing. Inspect initial versus approach path and local belief, rather than inferring from shorter distance.')
    if row['raw_map_alarm_ticks']:lines.append('- Mapping/monitoring: compare map-alarm-disabled and native arms; inspect plan costs before the first map-triggered decision and whether changes come from predicted time, uncertainty, risk or exclusion.')
    if z['safe']:lines.append('- Success mechanism: observed safe goal delivery is the primary result. Compare actual crossing, retreat history and effort with matched alternatives before crediting any component.')
    lines+=['','## Commitment sequence (actual plans; straight path is an offline scoring probe)','', '| Time | Reason | Length m | Committed J | Straight J | Straight blocked | Shared severity | Excluded cells |','|---:|---|---:|---:|---:|---|---:|---:|']
    for q in a.get('commit_diagnostics',[]):
        c,s=q['committed'],q['straight_counterfactual'];lines.append(f'| {q["t"]:.1f} | {q["reason"]} | {q["length_m"]:.2f} | {fmt(c["score_s"])} | {fmt(s["score_s"])} | {s["blocked"]} | {q["shared_severity"]:.3f} | {q["exclusion_cells"]} |')
    lines+=['','The straight probe is not a feasible trajectory or a new plan. The committed-route score here is recomputed on a copied belief at commit time, not a reconstruction of every candidate search or earlier decision. See decision_candidates.csv for actual supervisory candidate scores.','', '## Event sequence','', '| Time | Event | Slip | Speed m/s | Guard / controller |','|---:|---|---:|---:|---|']
    for e in events:lines.append(f'| {float(e["event_t_s"]):.1f} | {e["event"]} | {e["slip_ema"]:.3f} | {e["v_m_s"]:.3f} | {e.get("guard_reason") or ""} / {e.get("controller_stop") or ""} |')
    lines+=['','Full native decisions, candidate paths, guard ticks, observations and recovery anchor diagnostics are in trace.json. Measured motion may differ from command. No report label proves causality; use controlled counterfactual arms.']
    (folder/'explanation.md').write_text('\n'.join(lines)+'\n')
    csvout(folder/'actions.csv',events);csvout(folder/'decision_candidates.csv',cands);csvout(folder/'guard_ticks.csv',a.get('gate_ticks',[]));csvout(folder/'plan_requests.csv',a.get('plan_requests',[]));csvout(folder/'replan_requests.csv',a.get('replan_requests',[]));csvout(folder/'propagation_events.csv',a.get('propagation_events',[]))
    commits=[]
    for q in a.get('commit_diagnostics',[]):commits.append({**{k:v for k,v in q.items() if k not in ('path','committed','straight_counterfactual')},**{'committed_'+k:v for k,v in q['committed'].items()},**{'straight_'+k:v for k,v in q['straight_counterfactual'].items()}})
    csvout(folder/'commit_costs.csv',commits);csvout(folder/'belief_regions.csv',belief_regions(folder,tr));csvout(folder/'policy_checks.csv',a.get('policy_checks',[]));csvout(folder/'policy_steps.csv',a.get('policy_steps',[]))
    recovery=[]
    for q in d:
        for t,e in q.get('events',[]):
            if e.startswith('mobility'):
                recovery.append(dict(t_s=t,event=e,pose=q['pre_pose'],speed=q['proprio']['v'],slip=q['proprio']['slip_ema'],**q['mobility']))
    csvout(folder/'recovery_events.csv',recovery);write(folder/'timeline.json',timeline(tr))


def analyze_episode(z,tr,i,c,name,folder):
    tr['audit'].setdefault('gate_ticks',[]);tr['audit'].setdefault('propagation_suppressed',[])
    row=row_from(z,tr,i,c,name);row.update(extra_metrics(tr,c,z['safe']));row.update(exposure(tr));row.update(diagnosis(z,tr))
    row.update(policy=z['result'].get('strategy'),controller=z.get('arm'),information_mode=z['result'].get('information_mode'),wall_s=z['wall_s'],roll_deg=float(z['result'].get('max_roll',0.)),native_hazard_matches=abs(row['sampled_native_hazard_s']-row['hazard_s'])<.15,native_violations_match=row['critical_sample_ticks']==row['violations'])
    explain(row,z,tr,folder)
    return row
