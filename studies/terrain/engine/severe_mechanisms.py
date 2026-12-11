"""Experimental prevention layer. No terrain truth, no changed evaluator/physics.
All settings are fixed development hypotheses. Install once per worker process.
"""
import math, copy
from collections import deque
import numpy as np
from escape_mechanisms import valid, anchors, ranked

class MotionContract:
    """Short observation window; sustained wheel/body discrepancy, not route cost."""
    def __init__(self): self.samples=deque()
    def update(self,t,p,cmd):
        if not valid(p,cmd) or (self.samples and not 0<t-self.samples[-1][0]<=.21): self.samples.clear()
        if not valid(p,cmd): return None
        v=float(p['v']);wheel=float(p['v_wheel']);s=float(p['slip_ema']);raw=float(p['slip'])
        self.samples.append((t,v,wheel,s,raw))
        while len(self.samples)>1 and t-self.samples[0][0]>.61:self.samples.popleft()
        a=np.asarray(self.samples);dt=t-a[0,0]
        if dt<.39:return None
        ratio=np.clip(a[:,1]/a[:,2],0,1)
        lost=float(np.sum(np.maximum(0,a[1:,2]-a[1:,1])*np.diff(a[:,0])))
        poor=bool(np.mean(ratio<=.50)>=.8 and np.mean(a[:,1])<.38 and np.mean(a[:,3])>=.28 and lost>=.18)
        return dict(poor=poor,mean_ratio=float(ratio.mean()),mean_speed=float(a[:,1].mean()),lost_wheel_m=lost,window_s=float(dt))

def speed_limit(b,pose,path,idx,p,previous,mode):
    """Limit forward command using observed soft-class evidence along the first
    3m of route, plus fresh contact. Do not equate appearance with certainty."""
    if mode=='fixed':return 1.0,'fixed_speed_control'
    xy=np.asarray(pose[:2]);points=np.asarray(path)[max(0,idx):];points=np.vstack([xy,points]);cap=2.;why='clear_observed_route'
    if len(points)>1:
        ds=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        sample=np.arange(0,min(3.,ds[-1])+.001,.25)
        # Repeated distances are harmless for interpolation.
        xx=np.interp(sample,ds,points[:,0]);yy=np.interp(sample,ds,points[:,1]);iy,ix=np.array([b.xy_to_ij(x,y) for x,y in zip(xx,yy)]).T
        ps=b.p_soft[iy,ix];obs=b.n_obs[iy,ix]>0;strength=(b.a_soft+b.a_firm)[iy,ix]
        risk=np.where(obs & (strength>=3.),ps,0.)
        # Desired speed at a soft observation is 0.8m/s; slow before entry
        # with nominal deceleration 1.2m/s^2 and 0.3s latency allowance.
        hits=np.flatnonzero(risk>=.40)
        if len(hits):
            d=float(sample[hits[0]]);cap=min(cap,math.sqrt(.8**2+2*1.2*max(0.,d-.6)));why='observed_soft_approach'
    if p is not None and valid(p,previous):
        # Use raw slip to avoid waiting for EMA alone; cap still >=.65 so
        # native forward-intent eligibility is not disabled by the cap.
        raw=max(float(p['slip']),float(p['slip_ema'])); ratio=max(0.,float(p['v'])/float(p['v_wheel']))
        if raw>=.25 and ratio<.85:
            contact=max(.65,1.25-1.2*(raw-.25))
            if contact<cap:cap=contact;why='fresh_contact_disagreement'
    return float(cap),why

def install(profile,audit):
    flags=profile.get('prevention',{});mode=flags.get('speed');contract=flags.get('contract',False);local=flags.get('local',False)
    audit['prevention_events']=[]
    if not (mode or contract or local):return
    from omr import mobility,strategies,mapping,planner,monitor
    from legacy_selective import install_local,local_observe
    state=dict(p=None,cmd=(0.,0.),t=0.,last_probe=-1e9,cap_reason=None,last_cap=-1e9)
    window=MotionContract()
    def emit(t,event,**kw):audit['prevention_events'].append(dict(t=float(t),event=event,**kw))
    if local:
        # Keep native class evidence and propagation, but stop a single soft
        # encounter from changing conditional severity everywhere. Observed
        # cells use the existing contact-local estimator, uncontacted cells
        # retain the native initial conditional prior. Not a new learned model.
        original_contact=mapping.BeliefMap.update_proprio
        def contact(self,*a,**kw):
            prior=self.L_post.copy();n=self.level_n
            try:return original_contact(self,*a,**kw)
            finally:self.L_post=prior;self.level_n=n;self.invalidate_reads()
        mapping.BeliefMap.update_proprio=contact
        install_local(mapping,planner,monitor)
    orig_update=mobility.MobilityRecovery.update
    def update(self,t,pose,p,cmd):
        state.update(p=p,cmd=tuple(cmd),t=t)
        active=self.enabled and self.state=='driving'
        if not active:window.samples.clear()
        evidence=window.update(t,p,cmd) if active and contract else None
        if local and active and valid(p,cmd):
            before=getattr(self.belief,'_local_last',None);local_observe(self.belief,t,pose,p,cmd)
            after=getattr(self.belief,'_local_last',None)
            if before!=after:emit(t,'local_contact',xy=list(map(float,pose[:2])),slip=float(p['slip_ema']))
        # Existing mobility, reserve, geometry and timeout rules retain priority.
        out=orig_update(self,t,pose,p,cmd)
        if out is not None or self.state!='driving':window.samples.clear();return out
        if not evidence or not evidence['poor'] or t-state['last_probe']<.49 or self.retreats_started>=self.value('mobility_max_returns',3):return out
        state['last_probe']=t
        # Reject continued forward execution only if a checked, time-feasible
        # physical escape exists. Probe on copy; never clear live exclusions.
        q=copy.copy(self);q.belief=copy.deepcopy(self.belief);q.belief._read_cache=None;q.history=copy.deepcopy(self.history);q.diagnostic={};q.last_time=t
        q.avoidance(pose);best=ranked(anchors(q,pose,t))
        if best is None:emit(t,'contract_no_feasible_anchor',**evidence);return out
        emit(t,'contract_recovery_request',anchor=best['path'][-1].tolist(),slack_s=best['slack'],**evidence)
        # Shared physical recovery, not a strategic return or a new monitor alarm.
        window.samples.clear();return self.start(t,pose)
    mobility.MobilityRecovery.update=update
    if mode:
        orig_command=strategies.Strategy.command
        def command(self,pose):
            v,w,idx=orig_command(self,pose)
            if v<=0 or self.plan is None:return v,w,idx
            cap,reason=speed_limit(self.belief,pose,self.plan.path_xy,idx,state['p'],state['cmd'],mode)
            if v<=cap:return v,w,idx
            # preserve commanded curvature; native zero/negative commands untouched
            if reason!=state['cap_reason'] or state['t']-state['last_cap']>=.5:
                emit(state['t'],'speed_cap',reason=reason,requested_v=float(v),limited_v=float(cap));state.update(cap_reason=reason,last_cap=state['t'])
            return cap,float(w)*cap/v,idx
        strategies.Strategy.command=command
