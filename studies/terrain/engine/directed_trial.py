"""Directed-return-inspired hypotheses on the OLD frozen Unified stack.

Not the missing December directed-return implementation. No simulator truth,
no changes to hard exclusion, geometry, evaluator, or physical recovery.
The only active interventions are extra chronological candidate anchors and
bounded selective alarm delivery. All selected paths use the native checked
selector and native tracker. The time reserve is a heuristic, not a certificate.
"""
import copy, math
from collections import deque
from contextlib import contextmanager
import numpy as np


def length(path):
    a=np.asarray(path,float)
    return float(np.linalg.norm(np.diff(a,axis=0),axis=1).sum()) if len(a)>1 else 0.


def sample_backtrack(traversed,pose,history,used,max_distance=12.,targets=(3.,5.)):
    """Newest chronological path suffix, not a nearest historical loop shortcut.
    Endpoints must match recent measured firm recovery breadcrumbs. At most two
    extra candidates. Does not claim the reverse motion has been verified.
    """
    tr=np.asarray(traversed,float)
    if tr.ndim!=2 or tr.shape[1]!=2 or len(tr)<2 or not np.isfinite(tr).all():return []
    xy=np.asarray(pose[:2],float);rev=np.vstack([xy,tr[::-1]])
    keep=[rev[0]];distance=0.;arc=[0.]
    for p in rev[1:]:
        step=float(np.linalg.norm(p-keep[-1]))
        if step<.5-1e-9:continue
        if step>1.0:break
        if distance+step>max_distance:break
        distance+=step;keep.append(p);arc.append(distance)
    if len(keep)<3:return []
    firm=np.asarray([s['xy'] for s in history if s.get('firm')],float)
    if not len(firm):return []
    out=[];a=np.asarray(keep);ds=np.asarray(arc)
    for target in targets:
        # Allow a narrow range around the target; prefer most recent first.
        for i in np.where((ds>=target)&(ds<=target+2.))[0]:
            p=a[i]
            if np.linalg.norm(p-xy)<2. or i+1>12:continue  # Native strategic reverse authority: first 12 samples only.
            if np.min(np.linalg.norm(firm-p,axis=1))>.45:continue
            if any(np.linalg.norm(p-np.asarray(u,float))<2. for u in used):continue
            if any(np.linalg.norm(p-q[-1])<2. for q in out):continue
            # Keep chronology and exact endpoint. Native route grids may differ.
            out.append(a[:i+1].copy());break
    return out


def distinct_bypass(path,contact,anchor):
    """Geometric surrogate: leave the anchor, avoid re-entering a 1.5 m disc
    about the current contradicted pose. Does not establish safe traction.
    """
    if path is None:return False
    a=np.asarray(path,float)
    if len(a)<3 or length(a)<3.:return False
    # Densify segments so a sparse path cannot skip through the contact disc.
    for x,y in zip(a[:-1],a[1:]):
        n=max(2,int(math.ceil(np.linalg.norm(y-x)/.25))+1)
        if np.min(np.linalg.norm(np.linspace(x,y,n)-np.asarray(contact[:2]),axis=1))<1.5:return False
    return np.linalg.norm(a[0]-np.asarray(anchor))<=1.0


class EvidenceWindow:
    """Fresh forward driving evidence, independent of evaluator and map labels."""
    def __init__(self):self.samples=deque()
    def update(self,t,pose,p,cmd,driving):
        keys=('v','v_wheel','slip','slip_ema','roll','pitch','yaw_rate','slip_age_s')
        valid=(driving and all(k in p and math.isfinite(float(p[k])) for k in keys)
               and bool(p.get('slip_valid')) and 0<=p['slip_age_s']<=.21
               and all(math.isfinite(float(x)) for x in (*pose[:3],*cmd[:2]))
               and cmd[0]>=.4 and p['v_wheel']>=.4 and abs(cmd[1])<=.75
               and abs(p['yaw_rate'])<=.5 and max(abs(p['roll']),abs(p['pitch']))<=math.radians(8))
        if not valid:self.samples.clear();return
        if self.samples and not 0<t-self.samples[-1][0]<=.21:self.samples.clear()
        self.samples.append((float(t),*map(float,pose[:3]),float(p['v']),float(p['slip_ema']),float(p['slip']),float(p['v']/max(cmd[0],.4))))
        while len(self.samples)>1 and t-self.samples[0][0]>.71:self.samples.popleft()
    def summary(self):
        if len(self.samples)<5:return dict(stable=False,reason='insufficient_fresh_forward_history')
        a=np.asarray(self.samples,float);dt=a[-1,0]-a[0,0]
        if dt<.39:return dict(stable=False,reason='insufficient_window')
        progress=float(np.sum(np.diff(a[:,1])*np.cos(a[:-1,3])+np.diff(a[:,2])*np.sin(a[:-1,3]))/dt)
        k=len(a)//2;rise=float(a[k:,5].mean()-a[:k,5].mean());drop=float(a[:k,4].mean()-a[k:,4].mean())
        stable=bool(progress>=.45 and a[:,4].min()>=.48 and a[:,7].min()>=.43 and a[:,5].max()<=.48 and a[:,6].max()<=.55 and rise<=.07 and drop<=.18)
        return dict(stable=stable,reason='stable_forward' if stable else 'deteriorating_or_insufficient_motion',progress_m_s=progress,slip_rise=rise,speed_drop=drop,mean_slip=float(a[:,5].mean()),latest_slip=float(a[-1,5]),latest_raw=float(a[-1,6]),latest_speed=float(a[-1,4]))


def reserve_estimate(recovery,pose,goal,lam,t,raw_plan,planner):
    """Noncertifying estimate of a particular fallback using an untouched copy.
    Native firm anchor choice; measured geometry + path block checks; estimated
    reverse and onward time. No modification of the actual recovery state.
    """
    if recovery is None:return dict(admitted=False,reason='no_recovery_state')
    if recovery.retreats_started>=recovery.value('mobility_max_returns',3):return dict(admitted=False,reason='physical_return_budget_exhausted')
    r=copy.copy(recovery);r.diagnostic={};r.belief=copy.deepcopy(recovery.belief);r.belief._read_cache=None
    path=r.choose_backtrack(pose)
    if path is None:return dict(admitted=False,reason='no_native_firm_anchor')
    d=length(path)
    if not r.geometry_clear(pose,path) or planner.path_blocked(r.belief,path,skip_block_m=1.6):
        return dict(admitted=False,reason='return_geometry_or_exclusion',distance_m=d)
    # The reverse speed is a hypothesis, not an observed lower bound.
    reverse_speed=min(.40,float(r.value('mobility_reverse_speed',.6)))
    reverse_s=d/max(.05,reverse_speed)+3.
    local_slack=float(r.value('mobility_return_timeout_s',20.))-reverse_s
    if local_slack<2.0:return dict(admitted=False,reason='insufficient_local_return_reserve',distance_m=d,estimated_reverse_s=reverse_s,local_slack_s=local_slack)
    alt=raw_plan(r.belief,tuple(path[-1]),goal,lam=lam,t_now=t)
    if alt is None:return dict(admitted=False,reason='no_onward_route_from_anchor',distance_m=d,local_slack_s=local_slack)
    m,s,risk,blocked=planner.evaluate_path(r.belief,alt.path_xy,skip_block_m=1.6)
    onward=m+lam*s
    slack=160.-t-reverse_s-onward
    ok=bool(not blocked and risk<=r.value('max_candidate_stuck',1.) and slack>=3.)
    return dict(admitted=ok,reason='estimated_fallback_available' if ok else 'onward_or_mission_reserve',distance_m=d,estimated_reverse_s=reverse_s,estimated_onward_score_s=float(onward),local_slack_s=local_slack,mission_slack_s=float(slack),onward_risk_surrogate=float(risk),anchor=list(map(float,path[-1])))


class AlarmBudget:
    """At most one bounded deferral window per commitment. Latch raw alarms.
    A safety/attitude alarm is never deferred. Once a deferred alarm is due for
    release, do not silently discard it before native acceptance.
    """
    def __init__(self):self.version=None;self.start=None;self.xy=None;self.pending=set();self.release=False;self.distance=0.;self.last_xy=None
    def reset(self,version=None):self.version=version;self.start=None;self.xy=None;self.pending=set();self.release=False;self.distance=0.;self.last_xy=None
    def step(self,version,t,pose,alarms,eligible):
        if self.version!=version:self.reset(version)
        raw=set(alarms)
        if self.start is not None and self.last_xy is not None:
            self.distance+=float(np.linalg.norm(np.asarray(pose[:2])-self.last_xy));self.last_xy=np.asarray(pose[:2],float).copy()
        if not raw and not self.pending:return raw,'no_alarm'
        combined=raw|self.pending
        if self.release or 'att' in combined or not combined<={'map','slip'} or not eligible:
            if self.pending:self.release=True;self.pending=combined
            return combined,'release_or_native'
        if self.start is None:
            self.start=float(t);self.xy=np.asarray(pose[:2],float).copy();self.last_xy=self.xy.copy()
        if t-self.start>=1.5-1e-9 or self.distance>=1.5:
            self.release=True;self.pending=combined;return combined,'bounded_trial_expired'
        self.pending=combined
        return set(),'deferred'
    def accepted(self):
        # A commitment change is reset on next tick; a Continue decision consumes
        # the single deferral allowance for the existing commitment.
        self.pending.clear();self.release=True


@contextmanager
def quiet_action_log():
    from omr import actionlog
    old=actionlog.get_logger();actionlog.set_logger(None)
    try:yield
    finally:actionlog.set_logger(old)


def map_probe(belief,pose,goal,lam,t,raw_plan,planner,back=None):
    """Read-only sensitivity experiment on four independent belief copies.
    Older Unified has a hard exclusion layer but no separate mobility_extent.
    The live belief is never cleared, and these routes are never executed.
    """
    from omr.mapping import BeliefMap
    results=[]
    with quiet_action_log():
        for name,reset,omit in [('stored',False,False),('severity_prior_only',True,False),('omit_exclusion_only',False,True),('both',True,True)]:
            b=copy.deepcopy(belief);b._read_cache=None
            if reset:
                prior=BeliefMap(b.N,b.res,v_max=b.v_max,cfg=b.cfg,soft_prior_level=b.cfg.get('soft_prior_level',.75))
                b.L_post=prior.L_post.copy()
            if omit:b.mobility_exclusion.fill(False)
            b.invalidate_reads()
            route=raw_plan(b,tuple(pose[:2]),goal,lam=lam,t_now=t)
            out=dict(t=float(t),arm=name,shared_severity=float(b.soft_level),hard_exclusion_cells=int(b.mobility_exclusion.sum()),route_found=route is not None,admitted=False,backtrack_blocked=None)
            if route is not None:
                m,s,risk,blocked=planner.evaluate_path(b,route.path_xy,skip_block_m=1.6)
                out.update(admitted=bool(not blocked and risk<=b.cfg.get('max_candidate_stuck',1.)),mean_s=m,std_s=s,risk=float(risk),route_length_m=length(route.path_xy))
            if back is not None:
                m,s,risk,blocked=planner.evaluate_path(b,np.asarray(back,float),skip_block_m=1.6)
                out.update(backtrack_blocked=bool(blocked),backtrack_risk=float(risk),backtrack_mean_s=m)
            results.append(out)
    return results


def install(profile,audit,raw_plan):
    """Called after all native/local-map wrappers; in-memory per episode."""
    from omr import mobility,strategies,monitor,planner
    flags=profile.get('directed_trial',{})
    use_history=bool(flags.get('history'));use_gate=bool(flags.get('reserve_gate'))
    audit.update(directed_anchors=[],directed_rejections=[],directed_commits=[],reserve_gate=[],map_layer_probes=[])
    state=dict(recovery=None,pose=None,extra={},strategy=None)
    window=EvidenceWindow();budget=AlarmBudget()
    orig_mob=mobility.MobilityRecovery.update
    def mobility_update(self,t,pose,p,cmd):
        result=orig_mob(self,t,pose,p,cmd)
        state['recovery']=self;state['pose']=tuple(pose[:3])
        if use_gate:
            window.update(t,pose,p,cmd,self.state=='driving' and result is None)
            if self.state!='driving' or result is not None:budget.reset()
        return result
    mobility.MobilityRecovery.update=mobility_update
    # Record native and extra strategic commitments; never count a commit as
    # completed return. All actual trajectories are evaluated offline.
    orig_commit=strategies.Strategy._commit
    def commit(self,plan,t,reason):
        ok=orig_commit(self,plan,t,reason)
        if ok and reason=='revert':
            k=int(getattr(plan,'alt_start_index',0) or 0);path=np.asarray(plan.path_xy,float)
            if 1<=k<=len(path):
                anchor=path[k-1];extra=any(np.linalg.norm(anchor-np.asarray(key))<.01 for key in state['extra'])
                audit['directed_commits'].append(dict(t=float(t),version=int(self.plan_version),anchor=anchor.tolist(),extra_history=extra,contact=list(state['pose'][:2]) if state['pose'] is not None else path[0].tolist(),planned_back_m=length(path[:k]),planned_onward_m=length(path[k-1:])))
        return ok
    strategies.Strategy._commit=commit
    if use_history:
        orig_dps=strategies.OMR._candidate_dps
        orig_back=monitor._traversed_segment_back
        def candidates(self,pose,idx,traversed_xy):
            cands=orig_dps(self,pose,idx,traversed_xy);state['extra']={}
            r=state['recovery']
            if r is None or not self.allow_revert or self.plan.kind!='forward' or r.state!='driving':return cands
            history=[s for s in r.history if r.last_time is None or r.last_time-s['t']<=40.]
            used=[dp.xy for dp in cands]+list(self.used_dps)
            for back in sample_backtrack(traversed_xy,pose,history,used,max_distance=min(12.,r.value('mobility_max_backtrack_m',8.))):
                key=tuple(map(float,back[-1]));b=self.belief
                # Do not reopen memory or weaken existing screening.
                if not r.geometry_clear(pose,back) or planner.path_blocked(b,back,skip_block_m=1.6) or b.mobility_exclusion[b.xy_to_ij(*key)]:
                    audit['directed_rejections'].append(dict(t=float(r.last_time),anchor=list(key),reason='backtrack_geometry_or_exclusion'));continue
                # Native meta_decide computes the actual onward candidate and score.
                dp=planner.DecisionPoint(-1,key,np.empty((0,2)),0.,0.,0.,0.)
                cands.append(dp);state['extra'][key]=back
                audit['directed_anchors'].append(dict(t=float(r.last_time),anchor=list(key),back_m=length(back),native_candidates=len(cands)-len(state['extra'])))
            return cands
        def chronological(traversed_xy,anchor,*args,**kw):
            key=tuple(map(float,anchor))
            if key in state['extra']:return state['extra'][key].copy()
            return orig_back(traversed_xy,anchor,*args,**kw)
        strategies.OMR._candidate_dps=candidates;monitor._traversed_segment_back=chronological
    orig_meta=monitor.meta_decide
    def meta(belief,plan,idx,pose,traversed_xy,decision_points,goal_xy,t_now,*args,**kw):
        # Only the extra chronological anchors receive this additional distinct-
        # departure screen. Native current-pose revision is left untouched.
        native=planner.plan_path
        def distinct_plan(b,start,goal,*a,**k):
            p=native(b,start,goal,*a,**k)
            key=tuple(map(float,start))
            if key in state['extra'] and p is not None and not distinct_bypass(p.path_xy,pose,key):
                audit['directed_rejections'].append(dict(t=float(t_now),anchor=list(key),reason='onward_reenters_contact_or_not_distinct'));return None
            return p
        if use_history:planner.plan_path=distinct_plan
        try:dec=orig_meta(belief,plan,idx,pose,traversed_xy,decision_points,goal_xy,t_now,*args,**kw)
        finally:planner.plan_path=native
        cs=dec.detail.get('candidates',[])
        rejects=[c for c in cs if c.get('rejection') in ('no_route','backtrack_blocked_or_risky','alternative_blocked_or_risky')]
        # At most ONE four-query sensitivity panel per episode. Active candidate
        # selection is already complete. Planner output cannot alter dec.
        if rejects and not audit['map_layer_probes']:
            back=next((c.get('path_xy') for c in rejects if c.get('rejection')=='backtrack_blocked_or_risky' and c.get('path_xy')),None)
            audit['map_layer_probes'].extend({**q,'trigger':'native_candidate_rejection'} for q in map_probe(belief,pose,goal_xy,kw.get('lam',.7),t_now,raw_plan,planner,back))
        return dec
    monitor.meta_decide=meta
    # Replan failures can occur in both policies, including after physical recovery.
    # The same one-panel cap applies; return the original result unchanged.
    old_replan=strategies.Strategy.replan
    def replan(self,pose,t,reason='replan',lam=None):
        ok=old_replan(self,pose,t,reason,lam)
        if not ok and not audit['map_layer_probes']:
            probe_lam=self.lam_plan if lam is None else lam
            audit['map_layer_probes'].extend({**q,'trigger':'failed_replan:'+reason} for q in map_probe(self.belief,pose,self.goal,probe_lam,t,raw_plan,planner))
        return ok
    strategies.Strategy.replan=replan
    if use_gate:
        old_step=strategies.OMR._policy_step;old_update=monitor.AssumptionMonitor.update
        def step(self,t,pose,proprio,map_updated,traversed_xy):
            state['strategy']=self;state['pose']=tuple(pose[:3]);before=self.n_alarms;version=self.plan_version
            try:ret=old_step(self,t,pose,proprio,map_updated,traversed_xy)
            finally:state['strategy']=None
            if self.plan_version!=version:budget.reset(self.plan_version)
            elif self.n_alarms>before:budget.accepted()
            return ret
        def update(self,b,plan,idx,p,map_updated,t_now=None):
            raw=old_update(self,b,plan,idx,p,map_updated,t_now)
            s=state['strategy'];pose=state['pose']
            if s is None or pose is None or t_now is None:return raw
            if budget.version!=s.plan_version:budget.reset(s.plan_version)
            combined=set(raw)|budget.pending
            if not combined:return raw
            evidence=window.summary();eligible=bool(evidence['stable'] and not s.hold and plan is not None and plan.kind=='forward' and combined<={'map','slip'} and not budget.release)
            reserve=None;near_risk=None
            if eligible:
                # Keep checked blockage, near-route risk and hard physical guard.
                near=plan.path_xy[idx:min(len(plan.path_xy),idx+max(3,int(4./b.res)))]
                _,_,near_risk,blocked=planner.evaluate_path(b,near,skip_block_m=1.6)
                eligible=bool(not blocked and near_risk<=.40)
            if eligible:
                firm_map_only=combined=={'map'} and evidence['latest_slip']<=.20 and evidence['latest_raw']<=.25
                if firm_map_only:
                    reserve=dict(admitted=True,reason='bounded_firm_map_only_trial_no_return_certificate')
                else:
                    with quiet_action_log():reserve=reserve_estimate(state['recovery'],pose,s.goal,s.lam,float(t_now),raw_plan,planner)
                eligible=bool(reserve['admitted'])
            delivered,why=budget.step(s.plan_version,float(t_now),pose,raw,eligible)
            audit['reserve_gate'].append(dict(t=float(t_now),version=s.plan_version,raw=sorted(raw),pending=sorted(budget.pending),delivered=sorted(delivered),decision=why,near_risk=near_risk,**evidence,reserve=reserve))
            return delivered
        strategies.OMR._policy_step=step;monitor.AssumptionMonitor.update=update
