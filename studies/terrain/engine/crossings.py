"""Offline-only measured crossing assessment. Never imported by worker policy."""
import numpy as np
from scipy.ndimage import label
MILD={'stress:mild_shortcut','ladder:mild_narrow','ladder:mild_wide','ladder:mild_hidden'}

def crossing_metrics(tr,condition,safe):
    d=tr['log']['diagnostics'];terr=tr['terrain']
    # pre-proprio and final dispatched command describe the same control interval
    # (measured body speed is at the interval start). Use both for reverse detection.
    cmd=np.array([q['final_command'][0] for q in d],float)
    v=np.array([q['proprio']['v'] for q in d],float)
    retreat=np.array([q['mobility']['state']=='retreating' or any(e[1]=='mobility_retreat' for e in q['events']) for q in d])
    strategic=np.array([bool(q.get('decision') and q['decision']['action']=='revert') for q in d])
    reverse=(cmd<-.05)|(v<-.05)|retreat
    # A strategic return may use forward commands; report that separately.
    result=dict(reverse_command_ticks=int((cmd<-.05).sum()),reverse_body_ticks=int((v<-.05).sum()),retreat_state_ticks=int(retreat.sum()),mission_no_reverse=bool(not reverse.any()),mission_no_return=bool(not(reverse|strategic).any()),mild_target=condition in MILD,mild_entered=False,mild_core_contact=False,mild_complete_crossing=False,mild_crossing_no_reverse=False,mild_safe_crossing_no_reverse=False,mild_safe_crossing_no_mission_reverse=False,mild_safe_crossing_no_mission_return=False,mild_crossing_count=0,mild_crossing_details=[])
    if condition not in MILD:return result
    soft=np.asarray(terr['soft'],float);haz=np.asarray(terr['hazard'],bool);res=float(terr['res']);n=soft.shape[0];half=(n-1)*res/2
    components,count=label((soft>=.15)&(soft<=.5)&~haz,structure=np.ones((3,3),int))
    start=np.asarray(terr['start'][:2],float);goal=np.asarray(terr['goal'][:2],float);direction=goal-start;direction/=np.linalg.norm(direction)
    # Include initial pre-pose, then measured post-pose at every tick.
    xy=np.array([d[0]['pre_pose'][:2]]+[q['post_xy'] for q in d],float)
    ix=np.clip(np.rint((xy[:,0]+half)/res).astype(int),0,n-1);iy=np.clip(np.rint((xy[:,1]+half)/res).astype(int),0,n-1)
    ids=components[iy,ix];proj=xy@direction;levels=soft[iy,ix]
    for k in range(1,count+1):
        cells=np.argwhere(components==k)
        if not np.any(soft[components==k]>=.30):continue
        cp=np.c_[cells[:,1]*res-half,cells[:,0]*res-half]@direction;lo=float(cp.min());hi=float(cp.max());span=hi-lo
        if span<res:continue
        inside=ids==k;edges=np.diff(np.r_[False,inside,False].astype(int));starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
        for a,b in zip(starts,ends): # inside samples a..b-1, b is first outside sample
            result['mild_entered']=True;core=bool(levels[a:b].max()>=.30);result['mild_core_contact']|=core
            # Must enter and exit opposite ends of the same connected patch;
            # a grazing entry or partial incursion does not qualify.
            full=bool(a>0 and b<len(xy) and core and proj[a]<=lo+.30*span+res/2 and proj[b-1]>=hi-.30*span-res/2 and proj[b]-proj[a-1]>=max(.75,.60*span))
            if not full:continue
            lo_tick=max(0,a-1);hi_tick=min(len(d),b)
            nr=bool(not (reverse[lo_tick:hi_tick]|strategic[lo_tick:hi_tick]).any())
            result['mild_complete_crossing']=True;result['mild_crossing_count']+=1;result['mild_crossing_no_reverse']|=nr
            result['mild_crossing_details'].append(dict(component=k,entry_s=float(d[lo_tick]['pre_t']),exit_s=float(d[hi_tick-1]['post_t']),forward_extent_m=float(proj[b]-proj[a-1]),patch_span_m=span,peak_softness=float(levels[a:b].max()),no_reverse_or_return=nr))
    result['mild_safe_crossing_no_reverse']=bool(safe and result['mild_crossing_no_reverse'])
    result['mild_safe_crossing_no_mission_reverse']=bool(safe and result['mild_crossing_no_reverse'] and result['mission_no_reverse'])
    result['mild_safe_crossing_no_mission_return']=bool(safe and result['mild_crossing_no_reverse'] and result['mission_no_return'])
    return result
