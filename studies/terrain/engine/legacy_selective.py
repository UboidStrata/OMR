"""Experimental observation-only continuation guard and local traction evidence.
No terrain truth is accepted by any policy function. All thresholds are provisional.
"""
from collections import deque
import math, inspect, textwrap
import numpy as np

COMPACT=dict(mobility_avoid_forward_m=6.,mobility_avoid_lateral_m=3.,patch_radius_m=4.,patch_decay_m=2.,corridor_length_m=4.,corridor_decay_m=2.)
DIRECT=dict(lam_plan=.35,lam=.35)
NARROW=dict(mobility_avoid_forward_m=4.5,mobility_avoid_lateral_m=2.,patch_radius_m=3.,patch_decay_m=1.5,corridor_length_m=3.,corridor_decay_m=1.5)
# Only native, recognized config keys go to configuration.load().
PROFILES={
 'compact':dict(overrides=COMPACT,gate=False,selective=False,local=False),
 'progress':dict(overrides=COMPACT,gate=True,selective=False,local=False),
 'selective':dict(overrides=COMPACT,gate=True,selective=True,local=False),
 'local':dict(overrides=COMPACT,gate=True,selective=True,local=True),
 'direct_only':dict(overrides={**COMPACT,**DIRECT},gate=False,selective=False,local=False),
 'selective_direct':dict(overrides={**COMPACT,**DIRECT},gate=True,selective=True,local=False),
 'local_direct':dict(overrides={**COMPACT,**DIRECT},gate=True,selective=True,local=True),
 'local_direct_narrow':dict(overrides={**COMPACT,**DIRECT,**NARROW},gate=True,selective=True,local=True),
 'selective_continue':dict(overrides=COMPACT,gate=True,selective=True,local=False,continue_margin=True),
 'local_direct_continue':dict(overrides={**COMPACT,**DIRECT},gate=True,selective=True,local=True,continue_margin=True),
}

class ProgressGate:
    """A bounded entry trial followed by rolling evidence of adequate progress.
    Never authorizes motion; the existing planner/controller retain authority.
    """
    def __init__(self):
        self.samples=deque(); self.onset=None; self.last=None
    def reset(self): self.samples.clear(); self.onset=None; self.last=None
    @staticmethod
    def valid(p,cmd):
        keys=('v','v_wheel','slip_ema','roll','pitch','yaw_rate','slip_age_s')
        return (all(k in p and math.isfinite(float(p[k])) for k in keys)
                and bool(p.get('slip_valid',False)) and p['slip_age_s']<=.21
                and cmd[0]>=.4 and p['v_wheel']>=.4 and abs(cmd[1])<=.40
                and abs(p['yaw_rate'])<=.50
                and max(abs(p['roll']),abs(p['pitch']))<=math.radians(8))
    def observe(self,t,pose,p,cmd):
        if not self.valid(p,cmd) or not all(math.isfinite(float(x)) for x in pose[:3]):
            self.reset();return dict(mode='native',reason='ineligible_measurement')
        if self.last is not None and (t<=self.last or t-self.last>.21):self.reset()
        self.last=t
        slip=float(p['slip_ema']);v=float(p['v']);ratio=v/max(float(cmd[0]),.4)
        self.samples.append((t,float(pose[0]),float(pose[1]),slip,v,ratio))
        while len(self.samples)>1 and t-self.samples[0][0]>.85:self.samples.popleft()
        out=dict(mode='native',reason='native_guard',slip=slip,speed=v,speed_ratio=ratio)
        if slip<.25:
            self.onset=None;out['reason']='low_slip';return out
        if self.onset is None:self.onset=t
        # Neither a single benign observation nor slow wheel spinning is enough.
        if slip>.52 or v<.50 or ratio<.55:
            out['reason']='high_slip_or_poor_progress';return out
        if len(self.samples)<3 or t-self.samples[0][0]<.19:
            out['reason']='insufficient_motion_history';return out
        arr=np.asarray(self.samples);dt=t-arr[0,0]
        progress=((arr[-1,1]-arr[0,1])*math.cos(pose[2])+(arr[-1,2]-arr[0,2])*math.sin(pose[2]))/dt
        out['forward_progress_m_s']=float(progress)
        if progress<.45 or np.min(arr[-3:,4])<.45 or np.min(arr[-3:,5])<.50:
            out['reason']='poor_measured_progress';return out
        # A short, bounded entry trial can accommodate a rise in slip at a patch edge.
        if t-self.onset<=.60+1e-8:
            out.update(mode='trial',reason='bounded_entry_trial');return out
        recent=arr[arr[:,0]>=t-.65-1e-8]
        if recent[-1,0]-recent[0,0]<.49:
            out['reason']='insufficient_stable_window';return out
        split=len(recent)//2
        rise=float(recent[split:,3].mean()-recent[:split,3].mean())
        drop=float(recent[:split,4].mean()-recent[split:,4].mean())
        out.update(slip_rise=rise,speed_drop=drop)
        if recent[:,3].max()>.54 or rise>.08 or drop>.15 or recent[:,4].min()<.45:
            out['reason']='deteriorating_motion';return out
        out.update(mode='stable',reason='sustained_traversable_motion');return out


def install(profile, trace):
    """Install in-memory wrappers after the frozen worker validates source hashes."""
    from omr import mobility,monitor,planner,mapping,strategies
    gate=ProgressGate(); current={'mode':'native','reason':'initial'}; last_mode=None
    original=mobility.MobilityRecovery.update
    native_inject=monitor.inject_configured_evidence
    def update(self,t,pose,p,cmd):
        nonlocal current,last_mode
        if self.state!='driving' or not self.enabled:
            gate.reset(); current={'mode':'native','reason':'recovery_or_disabled'}
        else:
            current=gate.observe(t,pose,p,cmd)
            if profile['local'] and ProgressGate.valid(p,cmd):
                local_observe(self.belief,t,pose,p,cmd)
        mode=current['mode'] if profile['gate'] else 'native'
        # Do not change the native warning threshold for severe/slowing motion,
        # invalid evidence, turning, recovery, geometry or attitude warnings.
        if mode in ('trial','stable'):
            key='mobility_slip_threshold'; old=self.cfg.get(key,.30); had=key in self.cfg
            self.cfg[key]=max(old,.55)
            try: ret=original(self,t,pose,p,cmd)
            finally:
                if had:self.cfg[key]=old
                else:self.cfg.pop(key,None)
        else:ret=original(self,t,pose,p,cmd)
        if mode!=last_mode:
            trace['gate_transitions'].append(dict(t=float(t),x=float(pose[0]),y=float(pose[1]),mode=mode,reason=current['reason']))
            last_mode=mode
        trace['gate_ticks'].append(dict(t=float(t),**{**current,'mode':mode},command_v=float(cmd[0]),command_w=float(cmd[1]),recovery_state=self.state))
        return ret
    def inject(belief,plan,idx,slip,heading,cfg):
        if profile['selective'] and current['mode'] in ('trial','stable'):
            # Keep native contact evidence and actual monitor alarm and decision.
            # Only withhold the extra spatial extrapolation for manageable slip.
            trace['propagation_suppressed'].append(dict(t=gate.last,slip=float(slip),mode=current['mode']))
            return None
        return native_inject(belief,plan,idx,slip,heading,cfg)
    if profile['gate'] or profile['local']:mobility.MobilityRecovery.update=update
    if profile['selective']:monitor.inject_configured_evidence=inject
    if profile['local']:install_local(mapping,planner,monitor)
    if profile.get('continue_margin',False):
        native_decide=strategies.OMR.decide
        def decide(self,t,pose,traversed_xy,reason):
            # Only modest, stable slip can justify an extra switching cost.
            # A map/attitude/blocked alarm, hold, revert, or estimated high
            # route risk never receives this preference. No action is forced.
            if current['mode']!='stable' or reason!='slip' or self.plan is None or self.plan.kind!='forward' or self.hold:
                return native_decide(self,t,pose,traversed_xy,reason)
            idx=self.tracker.idx
            _,_,risk,blocked=planner.evaluate_path(self.belief,self.plan.path_xy[idx:],skip_block_m=1.6)
            if not continuation_margin_eligible(current['mode'],reason,blocked,risk):
                return native_decide(self,t,pose,traversed_xy,reason)
            key='switch_margin_s';had=key in self.cfg;old=self.cfg.get(key,3.0);new=max(old,5.0)
            self.cfg[key]=new
            try:
                action=native_decide(self,t,pose,traversed_xy,reason)
                trace.setdefault('margin_events',[]).append(dict(t=float(t),risk=float(risk),old_margin_s=old,new_margin_s=new,action=action))
                return action
            finally:
                if had:self.cfg[key]=old
                else:self.cfg.pop(key,None)
        strategies.OMR.decide=decide


def continuation_margin_eligible(mode,reason,blocked,risk):
    return mode=='stable' and reason=='slip' and not blocked and math.isfinite(risk) and 0<=risk<=.35


def local_observe(b,t,pose,p,cmd):
    """Contact-local empirical severity; samples are spaced, never spread to unvisited patches."""
    if not hasattr(b,'_local_n'):
        b._local_n=np.zeros((b.N,b.N));b._local_sum=np.zeros_like(b._local_n);b._local_sq=np.zeros_like(b._local_n)
        b._local_bad=np.zeros_like(b._local_n);b._local_peak=np.zeros_like(b._local_n);b._local_last=None
    s=float(np.clip(p['slip_ema'],0,1)); x,y=map(float,pose[:2]); bad=(s>=.65 or p['v']/max(cmd[0],.4)<.35)
    last=b._local_last
    if last is not None and math.hypot(x-last[1],y-last[2])<.45 and (not bad or t-last[0]<.8):return
    b._local_last=(t,x,y)
    iy,ix=b.xy_to_ij(x,y)
    # Only the contacted grid cell; do not claim nearby cells were traversed.
    if b._local_n[iy,ix]<12:
        b._local_n[iy,ix]+=1;b._local_sum[iy,ix]+=s;b._local_sq[iy,ix]+=s*s;b._local_bad[iy,ix]+=float(bad)
    b._local_peak[iy,ix]=max(b._local_peak[iy,ix],float(bad))
    b.invalidate_reads()


def local_moments(b,mean,var):
    if not hasattr(b,'_local_n'):return mean,var
    n=b._local_n; denom=np.maximum(n,1); m=b._local_sum/denom
    vv=np.maximum(b._local_sq/denom-m*m,.02**2)
    w=np.minimum(n/(n+2.),.8)
    mixed=(1-w)*mean+w*m
    mixed_var=(1-w)*var+w*vv+w*(1-w)*(mean-m)**2
    return np.clip(mixed,0,.95),mixed_var


def local_risk(b,prior):
    """Uncalibrated bounded risk surrogate, not probability of real-world failure."""
    if not hasattr(b,'_local_n'):return prior
    n=b._local_n;w=np.minimum(n/(n+2.),.8); bad=b._local_bad/np.maximum(n,1)
    q=(1-w)*prior+w*bad
    # A severe contact is never washed out by later benign evidence.
    return np.clip(np.maximum(q,.75*b._local_peak),0,1)


def replace_method(module,owner,name,replacements):
    obj=getattr(owner,name); source=textwrap.dedent(inspect.getsource(inspect.unwrap(obj)))
    # inspect.unwrap may strip the decorators from source on some Python versions;
    # explicitly retrieve from the outer function if needed and preserve decorator text.
    for old,new in replacements:
        if source.count(old)!=1:raise RuntimeError('Unexpected native source for '+name+': '+old)
        source=source.replace(old,new)
    ns={};exec(compile(source,'<selective:'+name+'>','exec'),module.__dict__,ns);setattr(owner,name,ns[name])


def install_local(mapping,planner,monitor):
    mapping.BeliefMap.local_slip_moments=local_moments
    mapping.BeliefMap.local_risk=local_risk
    replace_method(mapping,mapping.BeliefMap,'expected_slip', [('return mean, var','return self.local_slip_moments(mean, var)')])
    replace_method(mapping,mapping.BeliefMap,'cost_maps', [('p_stuck = self.p_soft * self.p_level_above(0.85)','p_stuck = self.local_risk(self.p_soft * self.p_level_above(0.85))')])
    replace_method(planner,planner,'evaluate_path',[('stuck_term(belief.p_soft[iy, ix], belief.p_level_above(0.85))','stuck_term(p_stuck[iy, ix], 1.0)')])
    replace_method(monitor,monitor,'snapshot',[('cell_psoft=belief.p_soft[iy, ix].copy(),','cell_psoft=p_stuck[iy, ix].copy(),'),('p_level_high=belief.p_level_above(0.85)','p_level_high=1.0')])
    replace_method(monitor,monitor.AssumptionMonitor,'update',[('pl.stuck_term(belief.p_soft[iy, ix], belief.p_level_above(0.85))','pl.stuck_term(p_stuck[iy, ix], 1.0)')])
