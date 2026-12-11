"""Guard-only experiment. No policy input from simulator terrain truth.
Native guard retains its complete warning, history, retreat and resume code.
The sole behavioral change is deferring an already-due native warning when
fresh measured motion supports a bounded trial or stable continuation.
"""
from collections import deque
import math
import numpy as np
COMPACT=dict(mobility_avoid_forward_m=6.,mobility_avoid_lateral_m=3.,patch_radius_m=4.,patch_decay_m=2.,corridor_length_m=4.,corridor_decay_m=2.)
# Provisional settings, calibrated only by the separate development study.
PROFILES={
 'compact':dict(overrides=COMPACT,guard=None),
 'guard_cautious':dict(overrides=COMPACT,guard=dict(min_speed=.50,min_ratio=.48,min_progress=.45,max_ema=.52,max_raw=.65,trial_s=.8,trial_m=1.,rise=.07,ratio_drop=.10,speed_drop=.16,max_defer_s=12.,max_defer_m=6.)),
 'guard_balanced':dict(overrides=COMPACT,guard=dict(min_speed=.38,min_ratio=.38,min_progress=.35,max_ema=.60,max_raw=.72,trial_s=1.1,trial_m=1.4,rise=.09,ratio_drop=.13,speed_drop=.20,max_defer_s=20.,max_defer_m=7.)),
}

def native_due(self,t,p,cmd):
    dt=0. if self.last_time is None else max(0.,t-self.last_time)
    forward=self.forward_elapsed+dt if cmd[0]>=.4 else 0.
    warning=(t>=1. and cmd[0]>=.4 and p['v_wheel']>=.4 and forward+1e-9>=self.value('mobility_forward_settle_s',.8) and p['slip_ema']>=self.value('mobility_slip_threshold',.3) and p['v']<.75*cmd[0])
    return bool(warning),bool(warning and self.warning_elapsed+dt+1e-9>=self.value('mobility_warning_s',.3))

class ProgressGate:
    def __init__(self,cfg):
        self.cfg=cfg; self.reset()
    def reset(self):
        self.samples=deque();self.onset=None;self.last=None;self.firm_since=None;self.deferrals=0;self.distance=0.;self.trial_distance=0.
    def observe(self,t,pose,p,cmd,warning,due):
        c=self.cfg;out=dict(mode='native',reason='warning_not_due',warning=warning,native_due=due,deferred=False)
        keys=('v','v_wheel','slip','slip_ema','roll','pitch','yaw_rate','slip_age_s')
        # Unlike the old gate, evaluate measured yaw; a commanded turn need not be actual turning.
        valid=(all(k in p and math.isfinite(float(p[k])) for k in keys) and bool(p.get('slip_valid')) and 0<=p['slip_age_s']<=.21 and all(math.isfinite(float(x)) for x in (*pose[:3],*cmd[:2])) and cmd[0]>=.4 and p['v_wheel']>=.4 and abs(p['yaw_rate'])<=.50 and abs(cmd[1])<=.75 and max(abs(p['roll']),abs(p['pitch']))<=math.radians(8))
        if not valid or (self.last is not None and (t<=self.last or t-self.last>.21)):
            self.samples.clear();self.last=None;self.firm_since=None
            out['reason']='invalid_or_discontinuous_motion';return out
        v=float(p['v']);s=float(p['slip_ema']);raw=float(p['slip']);ratio=v/max(float(cmd[0]),.4)
        step=0.;along=0.
        if self.samples:
            prev=self.samples[-1];dx=float(pose[0])-prev[1];dy=float(pose[1])-prev[2]
            step=math.hypot(dx,dy);along=dx*math.cos(prev[3])+dy*math.sin(prev[3])
        self.last=t
        if s<.20 and raw<.25 and v>.45:
            if self.firm_since is None:self.firm_since=t
            if t-self.firm_since>=.5:self.onset=None;self.deferrals=0;self.distance=0.;self.trial_distance=0.
        else:self.firm_since=None
        if warning and self.onset is None:self.onset=t
        if self.onset is not None:
            self.distance+=step
            if t-self.onset<=c['trial_s']+1e-9:self.trial_distance+=step
        self.samples.append((t,float(pose[0]),float(pose[1]),float(pose[2]),s,v,ratio,along))
        while len(self.samples)>1 and t-self.samples[0][0]>.71:self.samples.popleft()
        out.update(slip=s,raw_slip=raw,speed=v,speed_ratio=ratio,elapsed_since_warning_s=None if self.onset is None else t-self.onset,distance_since_warning_m=self.distance)
        if not due:return out
        if s>c['max_ema'] or raw>c['max_raw'] or v<c['min_speed'] or ratio<c['min_ratio']:
            out['reason']='hard_slip_or_speed_limit';return out
        if self.onset is None or t-self.onset>c['max_defer_s'] or self.distance>c['max_defer_m']:
            out['reason']='continuation_budget_limit';return out
        a=np.asarray(self.samples,float)
        if len(a)<4 or t-a[0,0]<.29:
            out['reason']='insufficient_motion_history';return out
        recent=a[a[:,0]>=t-.31]
        progress=float(recent[1:,7].sum()/max(t-recent[0,0],1e-6)) if len(recent)>1 else 0.
        out['forward_progress_m_s']=progress
        if progress<c['min_progress'] or recent[:,5].min()<c['min_speed']*.85 or recent[:,6].min()<c['min_ratio']*.85:
            out['reason']='insufficient_measured_progress';return out
        # Forecast from the last short window, not from firm-ground speed before entry.
        slope=(recent[-1,5]-recent[0,5])/max(recent[-1,0]-recent[0,0],1e-6)
        out['speed_forecast_m_s']=v+min(0.,float(slope))*.35
        if out['speed_forecast_m_s']<.22:
            out['reason']='rapidly_deteriorating_speed';return out
        if t-self.onset<=c['trial_s']+1e-9 and self.trial_distance<=c['trial_m']:
            out.update(mode='trial',reason='bounded_entry_trial',deferred=True)
        else:
            # Demand stable recent progress after the entry transient.
            if t-a[0,0]<.49:
                out['reason']='insufficient_stability_history';return out
            m=len(a)//2;rise=float(a[m:,4].mean()-a[:m,4].mean());drop=float(a[:m,5].mean()-a[m:,5].mean());rd=float(a[:m,6].mean()-a[m:,6].mean())
            out.update(slip_rise=rise,speed_drop=drop,ratio_drop=rd)
            if rise>c['rise'] or (drop>c['speed_drop'] and rd>c['ratio_drop']) or a[:,5].min()<c['min_speed']*.85:
                out['reason']='unstable_progress';return out
            out.update(mode='stable',reason='sustained_progress',deferred=True)
        self.deferrals+=1
        return out

def install(profile,trace):
    from omr import mobility
    original=mobility.MobilityRecovery.update
    cfg=profile['guard']
    gate=ProgressGate(cfg) if cfg else None
    last_mode=None
    from recovery_measure import TriggerStudy,anchor_probe
    study=TriggerStudy(profile.get("trigger_study","shadow")) if profile.get("trigger_study") else None
    if study:trace["trigger_measurements"]=[]
    def update(self,t,pose,p,cmd):
        nonlocal last_mode
        out=dict(mode='native',reason='reference_or_recovery',warning=False,native_due=False,deferred=False)
        if self.enabled and self.state=='driving':
            warning,due=native_due(self,t,p,cmd)
            out.update(warning=warning,native_due=due,reason='reference')
            if gate:out=gate.observe(t,pose,p,cmd,warning,due)
            if hasattr(self,"escape_reserve_check"):out=self.escape_reserve_check(t,pose,p,cmd,out)
        elif gate:gate.reset()
        force=False
        if study:
            if self.enabled and self.state=='driving':
                f=study.observe(t,pose,p,cmd)
                f['early']=bool(f['early'] and t>=1. and self.forward_elapsed>=.8)
                request=bool(out['native_due'] and not out['deferred'])
                probe=None
                if request or f['early'] or (f['valid'] and t-study.last_probe>=.5):
                    probe=anchor_probe(self,t,pose,p);study.last_probe=t
                event,force,delay=study.decide(t,pose,f,out,probe)
                record=dict(t=float(t),pose=list(map(float,pose[:3])),command=list(map(float,cmd[:2])),speed=float(p['v']),slip=float(p['slip_ema']),native_due=bool(out['native_due']),original_request=request,original_reason=out['reason'],features=f,anchor=probe,experiment=event)
                if delay:out.update(deferred=True,mode='measured_trial',reason=event)
                if force:out.update(deferred=False,mode='early_trigger',reason=event)
            else:
                study.reset_motion();record=None
        before=float(self.warning_elapsed)
        if out['deferred']:
            # Preserve the native warning accumulator; don't call start on this tick.
            # Restore the native trigger immediately, even if update raises.
            key='mobility_warning_s';had=key in self.cfg;old=self.cfg.get(key,.3)
            self.cfg[key]=float('inf')
            try:ret=original(self,t,pose,p,cmd)
            finally:
                if had:self.cfg[key]=old
                else:self.cfg.pop(key,None)
        elif force:
            key='mobility_warning_s';had=key in self.cfg;old=self.cfg.get(key,.3)
            self.cfg[key]=0.
            try:ret=original(self,t,pose,p,cmd)
            finally:
                if had:self.cfg[key]=old
                else:self.cfg.pop(key,None)
        else:ret=original(self,t,pose,p,cmd)
        if study and record is not None:
            record.update(actual_request=self.state!='driving',state_after=self.state,reason_after=self.reason)
            trace['trigger_measurements'].append(record)
        mode=out['mode']
        if mode!=last_mode:
            trace['gate_transitions'].append(dict(t=float(t),x=float(pose[0]),y=float(pose[1]),**out));last_mode=mode
        trace['gate_ticks'].append(dict(t=float(t),**out,command_v=float(cmd[0]),command_w=float(cmd[1]),warning_before_s=before,warning_after_s=float(self.warning_elapsed),recovery_state=self.state))
        return ret
    mobility.MobilityRecovery.update=update
    if profile.get("belief"):
        from local_belief import install as install_belief
        install_belief(profile["belief"])

# Two-factor development study: guard x belief model.
for guard_name in ('compact','guard_balanced'):
    for model in ('prior','local'):
        PROFILES[guard_name+'_'+model]={**PROFILES[guard_name], 'belief':model}
