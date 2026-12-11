"""One post-execution evaluator for all policies. All truth fields are offline.
No missing infrastructure run counts as a navigation failure or zero work.
"""
from collections import Counter,defaultdict
import math,statistics as st,itertools
import numpy as np
from diagnostics import exposure
from run_belief import extra_metrics
from observation_audit import compare

H=160.

def common_trace(tr):
    # Comparable physical reversal measure: negative body velocity or command.
    # A forward-facing strategic backtrack is NOT inferred from a Nav2 action name.
    d=[{**q,'mobility':{'state':'unknown'},'events':[],'decision':None} for q in tr['log']['diagnostics']]
    return {**tr,'log':{**tr['log'],'diagnostics':d}}

def normalize(tr,r,c,method,*,case_index,source,simulation_sha):
    ds=tr['log']['diagnostics']; assert ds,'Missing tick trace'
    safe=bool(r['success'] and int(r['violations'])==0 and r.get('failure') not in ('rollover','off_map'))
    e=exposure(tr);assert e['critical_sample_ticks']==int(r['violations']),('Violation count mismatch',method,c['id'])
    assert abs(e['sampled_native_hazard_s']-float(r['hazard_s']))<.15,('Hazard mismatch',method,c['id'])
    assert abs(e['sampled_duration_s']-float(r['time_s']))<.15
    audit=tr['audit']['sensor_contract'];n=len(ds)
    count=audit['counts'];every=audit['vehicle']['lidar_every']
    sensor_schedule=(count.get('proprio')==n and count.get('lidar')==1+(n+every-1)//every and count.get('semantic_obs')==count.get('lidar'))
    assert sensor_schedule,('Unexpected sensor schedule',method,c['id'],count,n)
    assert audit['vehicle']['contact_argument']=='wheels' and audit['vehicle']['sub']==12 and every==2 and abs(audit['vehicle']['control_dt']-.1)<1.e-8 and audit['vehicle']['physics_dt']==round(1/120,7)
    assert audit['commands']['out_of_envelope']==0,('Native command exceeded declared envelope',method,c['id'],audit['commands'])
    goal=np.asarray(tr['terrain']['goal'][:2]);last=np.asarray(ds[-1]['post_xy']);final_goal=float(np.linalg.norm(last-goal))
    assert not r['success'] or final_goal<1.5+1.e-7,('Success outside external goal',method,c['id'])
    mild=extra_metrics(common_trace(tr),c,safe)
    cmd=np.asarray([q['final_command'] for q in ds],float);v=np.asarray([q['proprio']['v'] for q in ds],float)
    firstcrit=None
    for q,soft,slope in zip(ds,tr['log']['soft_gt'],tr['log']['slope_gt']):
        x,y=q['post_xy'];terr=tr['terrain'];res=terr['res'];nrock=len(terr['rock']);half=(nrock-1)*res/2
        ix=int(np.clip(round((x+half)/res),0,nrock-1));iy=int(np.clip(round((y+half)/res),0,nrock-1));rock=bool(terr['rock'][iy][ix])
        if float(soft)>.85 or float(slope)>32 or rock:
            firstcrit=dict(t=q['post_t'],x=x,y=y,soft_gt=soft,slope_gt=slope,rock=rock,measured_v=q['proprio']['v'],slip=q['proprio'].get('slip_ema'),cmd=q['final_command']);break
    physical_bad=bool(r['violations']>0 or r.get('failure') in ('rollover','off_map'))
    return dict(method=method,case=case_index,case_id=c['id'],seed=c['seed'],condition=c['label'],physical_sha256=c['physical_sha256'],hidden_sha256=c['hidden_sha256'],sensor_seed=c['sensor_seed'],success=bool(r['success']),safe=safe,unsafe=physical_bad,violations=int(r['violations']),time_s=float(r['time_s']),capped_time_s=min(float(r['time_s']),H) if safe else H,work_j=float(r['work_j']),distance_m=float(r['distance_m']),hazard_s=float(r['hazard_s']),failure=r.get('failure') or ('unsafe_goal' if not safe else ''),terminal_mechanism=r.get('terminal_mechanism') or r.get('failure') or ('unsafe_goal' if not safe else 'goal'),max_roll_deg=float(r.get('max_roll_deg',0.)),final_goal_distance_m=final_goal,reverse_command_ticks=int((cmd[:,0]<-.05).sum()),reverse_body_ticks=int((v<-.05).sum()),zero_command_ticks=int((np.abs(cmd).sum(axis=1)<.01).sum()),low_progress_ticks=int(((cmd[:,0]>=.4)&(v<.25)).sum()),first_critical=firstcrit,sensor_schedule=sensor_schedule,sensor_contract=audit,simulator_sha256=simulation_sha,source=source,**e,**mild)

def summary(rr):
    n=len(rr);assert n
    ns=sum(x['safe'] for x in rr);bad=sum(x['unsafe'] for x in rr);ww=sum(x['work_j'] for x in rr)
    avg=lambda key:st.mean(x[key] for x in rr)
    joint=[x for x in rr if x['safe']];m=[x for x in rr if x['distinct_mild_patch_present']]
    w=ww/ns if ns else None
    capped=avg('capped_time_s');exposure=avg('critical_exposure_s');fail_pct=100*(1-ns/n);unsafe_pct=100*bad/n
    def loss(weight):return fail_pct+weight*unsafe_pct+.2*capped+.5*w/1000+10*exposure if w is not None else None
    return dict(n=n,safe=ns,safe_rate=ns/n,goals=sum(x['success'] for x in rr),unsafe_missions=bad,critical_violation_ticks=sum(x['violations'] for x in rr),mean_critical_exposure_s=exposure,capped_time_s=capped,success_time_s=st.mean(x['time_s'] for x in joint) if joint else None,success_distance_m=st.mean(x['distance_m'] for x in joint) if joint else None,mean_work_j=ww/n,work_per_safe_goal_j=w,mean_hazard_s=avg('hazard_s'),mean_noncritical_hazard_s=avg('noncritical_hazard_s'),mild_crossings=sum(x['distinct_mild_safe_crossing_no_reverse'] for x in m),mild_n=len(m),reverse_command_ticks=sum(x['reverse_command_ticks'] for x in rr),low_progress_ticks=sum(x['low_progress_ticks'] for x in rr),qualified_90_zero=bool(ns/n>=.9 and bad==0),balanced_loss=loss(3),loss_safety_weight_1=loss(1),loss_safety_weight_10=loss(10))

def compare_pairs(a,b):
    aa={x['case_id']:x for x in a};bb={x['case_id']:x for x in b};assert aa.keys()==bb.keys() and len(aa)==len(a)==len(b)
    pairs=[(aa[k],bb[k]) for k in sorted(aa)];joint=[(x,y) for x,y in pairs if x['safe'] and y['safe']]
    delta=lambda pp,k:st.mean(y[k]-x[k] for x,y in pp) if pp else None
    blocks=defaultdict(list)
    for x,y in pairs:blocks[x['seed']].append(int(y['safe'])-int(x['safe']))
    vals=np.array([st.mean(q) for q in blocks.values()]);rng=np.random.default_rng(289172)
    ci=np.quantile(100*vals[rng.integers(len(vals),size=(10000,len(vals)))].mean(axis=1),[.025,.975]).tolist() if len(vals)>1 else [None,None]
    return dict(n=len(pairs),world_blocks=len(vals),reference=a[0]['method'],candidate=b[0]['method'],delta_safe_pp=100*delta(pairs,'safe'),ci_low_pp=ci[0],ci_high_pp=ci[1],reference_only=sum(x['safe'] and not y['safe'] for x,y in pairs),candidate_only=sum(y['safe'] and not x['safe'] for x,y in pairs),both_safe=len(joint),neither_safe=sum(not x['safe'] and not y['safe'] for x,y in pairs),delta_unsafe_cases=sum(y['unsafe'] for x,y in pairs)-sum(x['unsafe'] for x,y in pairs),delta_capped_time_s=delta(pairs,'capped_time_s'),joint_safe_time_delta_s=delta(joint,'time_s'),joint_safe_distance_delta_m=delta(joint,'distance_m'),joint_safe_work_delta_j=delta(joint,'work_j'))

def audit_pair(a,b):
    return dict(case_id=a['case_id'],reference=a['method'],candidate=b['method'],terrain_match=all(a[k]==b[k] for k in ('case_id','physical_sha256','hidden_sha256','sensor_seed')),physics_match=a['simulator_sha256']==b['simulator_sha256'],both_sensor_schedules=bool(a['sensor_schedule'] and b['sensor_schedule']),**compare(a['sensor_contract'],b['sensor_contract']))
