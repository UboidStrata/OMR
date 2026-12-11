"""Frozen transition predictor in native OMR. Causal observations only.
All additions run after the original Combined Escape recovery and checked tracker.
No model fitting, evaluator truth, new sensor queries or mask clearing.
"""
from collections import deque
import inspect, textwrap
import numpy as np
from transition_study import features, probabilities, valid, FEATURES
from mobility_prediction import aligned, observed_soft, escape_option

class Window:
    def __init__(self): self.rows=deque(maxlen=5)
    def reset(self): self.rows.clear()
    def add(self,t,p,cmd):
        r=dict(t=float(t),p=dict(p),previous=list(cmd))
        self.rows.append(r)
        return features(list(self.rows))

def risk(bundle,x,name):
    return float(probabilities(bundle,np.atleast_2d(x),name)[0])

def declining(x):
    # Context gate, NOT a new training label or a guarantee of safe traversal.
    return bool(x is not None and (x[2]<=.25 or (x[2]<=.85 and x[3]<=-.20)))

def stable(x):
    return bool(x is not None and .30<=x[2]<=.85 and abs(x[3])<=.20 and x[12]<=.15)

def install(profile,audit):
    f=profile.get('transition_navigation');audit['transition_events']=[];audit['transition_forecasts']=[]
    if not f:return
    from omr import strategies,monitor,mobility
    bundle=f['bundle'];name=f.get('predictor',bundle['selected']);threshold=float(bundle['thresholds'][name]);assert tuple(bundle['features'])==FEATURES
    decision=bool(f.get('deliberation'));probe=bool(f.get('probe'));control=bool(f.get('cap_control'));efficient=bool(f.get('efficient_speed'));assert not(probe and control)
    win=Window();s=dict(t=0.,x=None,p=None,r=None,risk=None,high=0,probe=None,attempts=0,locations=[],last_admit=-1e9,last_decide=-1e9,cap=False,cap_version=None,cap_since=0.,firm_ticks=0)
    def emit(event,**kw):audit['transition_events'].append(dict(t=float(s['t']),event=event,**kw))
    def end(why):
        q=s['probe']
        if q is not None:
            emit('probe_end',reason=why,duration_s=s['t']-q['start'],distance_m=q['distance'],risk=s['risk']);s['probe']=None
    def end_cap(why):
        if s['cap']:emit('efficient_speed_end',reason=why,duration_s=s['t']-s['cap_since']);s['cap']=False;s['firm_ticks']=0
    def contextual():return s['high']>=3 and declining(s['x'])
    orig_update=mobility.MobilityRecovery.update
    def update(self,t,pose,p,cmd):
        s.update(t=float(t),p=p,r=self);active=self.enabled and self.state=='driving'
        if not active:win.reset()
        x=win.add(t,p,cmd) if active else None;pr=risk(bundle,x,name) if x is not None else None;s.update(x=x,risk=pr)
        s['high']=s['high']+1 if pr is not None and pr>=threshold else 0
        if x is not None:
            audit['transition_forecasts'].append(dict(t=float(t),x=x.tolist(),probability=pr,threshold=threshold,predictor=name,alarm=bool(pr>=threshold),contextual=bool(contextual()),stable_context=stable(x),previous=list(cmd)))
        out=orig_update(self,t,pose,p,cmd)
        if out is not None or self.state!='driving':
            end('native_recovery_priority');end_cap('native_recovery_priority');win.reset();s.update(x=None,risk=None,high=0);return out
        q=s['probe']
        if q is None:return out
        xy=np.asarray(pose[:2]);q['distance']+=float(np.linalg.norm(xy-q['last']));q['last']=xy.copy()
        # Identical reserve and distance/time checks in probe and matched cap.
        best=escape_option(self,t,pose)
        if best is None:end('lost_modeled_anchor');return (0.,0.)
        if best['slack']<1.5 or (probe and contextual()):
            why='reserve_depleted' if best['slack']<1.5 else 'predicted_deterioration';end(why);emit('probe_checked_recovery',reason=why,slack_s=best['slack']);win.reset();s.update(x=None,risk=None,high=0);return self.start(t,pose)
        if q['distance']>=1.0 or t-q['start']>=1.5:end('bounded_window_complete');return out
        if probe and pr is not None and pr<threshold and stable(x) and t-q['start']>=.6:end('measured_progress_supported')
        return out
    mobility.MobilityRecovery.update=update
    if decision:
        def penalty(path,pose):
            # A local forecast only applies to a locally aligned candidate; no claim
            # that an unobserved alternative is firm or that its risk is zero.
            return float(12.*s['risk']) if contextual() and aligned(path,pose) else 0.
        outer=monitor.meta_decide;native=getattr(outer,'native_meta',outer);src=textwrap.dedent(inspect.getsource(native));src=src[src.index('def meta_decide('):]
        replacements={
          '    describe("continue", remaining, m, s, ps, J_cont,':'    J_cont += _transition_penalty(remaining, pose)\n    detail["transition_risk"] = _transition_risk()\n    detail["transition_context"] = _transition_context()\n    describe("continue", remaining, m, s, ps, J_cont,',
          '            describe("revise", new.path_xy, m2, s2, ps2, J_revise, turn,':'            J_revise += _transition_penalty(new.path_xy, pose)\n            describe("revise", new.path_xy, m2, s2, ps2, J_revise, turn,',
          '                J = t_back + ma + lam * (sa + sb)':'                J = t_back + ma + lam * (sa + sb) + _transition_penalty(back, pose)'}
        for a,b in replacements.items():
            if src.count(a)!=1:raise RuntimeError('Native decision source mismatch: '+a)
            src=src.replace(a,b)
        scope=dict(monitor.__dict__,_transition_penalty=penalty,_transition_risk=lambda:s['risk'],_transition_context=contextual);exec(compile(src,'<transition_scores>','exec'),scope);scored=monitor.timed('supervisor.meta_decide')(scope['meta_decide'])
        if hasattr(outer,'native_meta'):outer.native_meta=scored
        else:monitor.meta_decide=scored
        original= strategies.OMR.step
        def step(self,t,pose,p,map_updated,traversed_xy):
            before=self.last_decision;result=original(self,t,pose,p,map_updated,traversed_xy)
            if self.last_decision is not before and contextual():emit('native_prediction_scoring',risk=s['risk'],action=self.last_decision.action)
            if result is not None or not contextual() or self.plan is None or self.plan.kind!='forward' or self.hold or self.navigation_failure or t-self.t_last_decision<self.cfg.get('decision_interval_s',1.) or t-s['last_decide']<1.:return result
            s['last_decide']=t;action=self.decide(t,pose,traversed_xy,'transition_predicted_deterioration');emit('prediction_deliberation',risk=s['risk'],action=action,plan_version=self.plan_version);return action
        strategies.OMR.step=step
    if probe or control or efficient:
        original=strategies.Strategy.command
        def command(self,pose):
            v,w,idx=original(self,pose);r=s['r'];p=s['p'];q=s['probe'];t=s['t'];x=s['x'];pr=s['risk'];xy=np.asarray(pose[:2]);
            if v<.4 or abs(w)>.10 or self.plan is None or self.plan.kind!='forward' or self.hold or r is None or r.state!='driving':end('native_command_or_plan_veto');end_cap('native_command_or_plan_veto');return v,w,idx
            if q is not None and self.plan_version!=q['version']:end('plan_version_changed');q=None
            if s['cap'] and self.plan_version!=s['cap_version']:end_cap('plan_version_changed')
            # Probe and cap-control admission is identical. Bound number of attempts.
            if (probe or control) and q is None and s['attempts']<2 and t-s['last_admit']>=.5 and v>.8 and pr is not None and pr>=.5*threshold and not contextual() and all(np.linalg.norm(xy-a)>=3. for a in s['locations']):
                s['last_admit']=t
                evidence=observed_soft(self.belief,self.plan.path_xy,idx,pose) or (p.get('slip_valid') and p['slip']>=.25)
                if evidence:
                    best=escape_option(r,t,pose)
                    if best is not None and best['slack']>=4.:
                        q=dict(start=t,last=xy.copy(),distance=0.,version=self.plan_version);s['probe']=q;s['attempts']+=1;s['locations'].append(xy.copy());emit('probe_start',risk=pr,slack_s=best['slack'],control=control,xy=xy.tolist())
                    else:emit('probe_rejected_reserve',risk=pr,slack_s=None if best is None else best['slack'])
            # Energy-only policy, independent of prediction probability. Never increase
            # native command or override a turn/stop. Sticky cap avoids speed chatter.
            if efficient:
                fresh=bool(p.get('slip_valid') and 0<=p.get('slip_age_s',99)<=.21)
                if s['cap']:
                    s['firm_ticks']=s['firm_ticks']+1 if fresh and p['slip']<=.15 and p['slip_ema']<=.20 else 0
                    if not fresh or declining(x) or s['firm_ticks']>=5:end_cap('evidence_changed')
                if not s['cap'] and v>.8 and fresh and stable(x) and p['slip']>=.25 and not declining(x):
                    s.update(cap=True,cap_version=self.plan_version,cap_since=t,firm_ticks=0);emit('efficient_speed_start',body_speed=float(x[2]),slip=float(p['slip']))
            if q is not None or s['cap']:
                capped=min(v,.8)
                if capped<v:emit('speed_cap_applied',native_v=float(v),applied_v=float(capped),probe=q is not None,efficient=s['cap'])
                return capped,float(w)*capped/v,idx
            return v,w,idx
        strategies.Strategy.command=command
