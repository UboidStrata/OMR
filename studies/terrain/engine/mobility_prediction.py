"""Experimental local forecast and bounded probing, installed per mission process.
Native recovery runs first. No ground truth, no new sensor calls, no clearing exclusions.
The forecast is conditional on sustained current forward command, not a global terrain model.
"""
import copy, inspect, math, textwrap
import numpy as np
from traction_model import Window,predict,FEATURES
from escape_mechanisms import anchors,ranked

def aligned(path,pose):
    """Does the first ~2m of candidate travel continue into the same local direction?"""
    if path is None or len(path)<2:return False
    xy=np.asarray(pose[:2]);points=np.vstack([xy,np.asarray(path,float)]);dist=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))];j=min(len(points)-1,int(np.searchsorted(dist,2.)));d=points[j]-xy
    if np.linalg.norm(d)<.25:return False
    return float(np.dot(d/np.linalg.norm(d),[math.cos(pose[2]),math.sin(pose[2])]))>=.7

def observed_soft(b,path,idx,pose):
    if path is None:return False
    pts=np.vstack([np.asarray(pose[:2]),np.asarray(path)[max(0,idx):]]);ds=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))];sample=np.arange(0,min(2.,ds[-1])+.001,.25)
    xx=np.interp(sample,ds,pts[:,0]);yy=np.interp(sample,ds,pts[:,1]);iy,ix=np.array([b.xy_to_ij(x,y) for x,y in zip(xx,yy)]).T
    return bool(np.any((b.n_obs[iy,ix]>0)&(b.p_soft[iy,ix]>=.40)&((b.a_firm+b.a_soft)[iy,ix]>=3.)))

def escape_option(r,t,pose):
    """Copied native avoidance and geometry, no speculative mutation of live map."""
    if r is None or r.retreats_started>=r.value('mobility_max_returns',3):return None
    q=copy.copy(r);q.belief=copy.deepcopy(r.belief);q.belief._read_cache=None;q.history=copy.deepcopy(r.history);q.diagnostic={};q.last_time=t;q.avoidance(pose)
    return ranked(anchors(q,pose,t))

def install(profile,audit):
    flags=profile.get('mobility_prediction',{});audit['prediction_events']=[]
    if not flags:return
    from omr import strategies,monitor,mobility
    model=flags['model'];assert model['features']==FEATURES
    decision=flags.get('deliberation',False);probe=flags.get('probe',False);control=flags.get('cap_control',False)
    assert not (probe and control)
    win=Window();state=dict(t=0.,risk=None,features=None,r=None,p=None,cmd=(0.,0.),probe=None,attempts=0,locations=[],last_admit=-1e9,last_decide=-1e9)
    def emit(event,**kw):audit['prediction_events'].append(dict(t=float(state['t']),event=event,**kw))
    def finish(reason):
        q=state['probe']
        if q is not None:emit('probe_end',reason=reason,duration_s=state['t']-q['start'],distance_m=q['distance'],risk=state['risk']);state['probe']=None
    orig_update=mobility.MobilityRecovery.update
    def update(self,t,pose,p,cmd):
        state.update(t=float(t),r=self,p=p,cmd=tuple(cmd));active=self.enabled and self.state=='driving'
        if not active:win.reset()
        x=win.add(t,p,cmd) if active else None;state['features']=x;state['risk']=predict(model,x) if x is not None else None
        out=orig_update(self,t,pose,p,cmd)
        if out is not None or self.state!='driving':finish('native_recovery_priority');win.reset();state['risk']=None;return out
        q=state['probe']
        if q is None:return out
        xy=np.asarray(pose[:2]);q['distance']+=float(np.linalg.norm(xy-q['last']));q['last']=xy.copy()
        # Check the modeled reserve at every active probe tick. A missing reserve
        # does not authorize a blind reverse or a newly invented return path.
        best=escape_option(self,t,pose)
        if best is None:finish('lost_modeled_anchor');return (0.,0.)
        if best['slack']<1.5 or (probe and state['risk'] is not None and state['risk']>=model['threshold']):
            why='reserve_depleted' if best['slack']<1.5 else 'predicted_low_progress';finish(why)
            emit('probe_checked_recovery',reason=why,slack_s=best['slack']);win.reset();return self.start(t,pose)
        # Both probe and matched cap control have the same hard distance/time budgets.
        if q['distance']>=1.0 or t-q['start']>=1.5:finish('bounded_window_complete');return out
        if probe and state['risk'] is not None and state['risk']<model['uncertain_low'] and x[1]>=.65 and t-q['start']>=.6:
            finish('measured_progress_supported');return out
        return out
    mobility.MobilityRecovery.update=update
    if decision:
        # Insert candidate-local mobility penalties BEFORE the native comparison,
        # not by replacing its selected decision afterwards. Existing geometry,
        # stuck vetoes, return margins and hysteresis remain authoritative.
        def penalty(path,pose):
            risk=state['risk'];return float(model['penalty_s']*risk) if risk is not None and risk>=model['threshold'] and aligned(path,pose) else 0.
        outer=monitor.meta_decide;native=getattr(outer,"native_meta",outer);src=textwrap.dedent(inspect.getsource(native));src=src[src.index('def meta_decide('):]
        replacements={
            '    describe("continue", remaining, m, s, ps, J_cont,':'    J_cont += _mobility_penalty(remaining, pose)\n    detail["mobility_risk"] = _mobility_risk()\n    describe("continue", remaining, m, s, ps, J_cont,',
            '            describe("revise", new.path_xy, m2, s2, ps2, J_revise, turn,':'            J_revise += _mobility_penalty(new.path_xy, pose)\n            describe("revise", new.path_xy, m2, s2, ps2, J_revise, turn,',
            '                J = t_back + ma + lam * (sa + sb)':'                J = t_back + ma + lam * (sa + sb) + _mobility_penalty(back, pose)'}
        for a,b in replacements.items():
            if src.count(a)!=1:raise RuntimeError('Native decision-source mismatch: '+a)
            src=src.replace(a,b)
        scope=dict(monitor.__dict__,_mobility_penalty=penalty,_mobility_risk=lambda:state['risk']);exec(compile(src,'<mobility_candidate_scores>','exec'),scope);scored=monitor.timed('supervisor.meta_decide')(scope['meta_decide'])
        if hasattr(outer,"native_meta"):outer.native_meta=scored
        else:monitor.meta_decide=scored
        orig_step=strategies.OMR.step
        def step(self,t,pose,p,map_updated,traversed_xy):
            result=orig_step(self,t,pose,p,map_updated,traversed_xy)
            risk=state['risk'];high=risk is not None and risk>=model['threshold'];q=state['probe']
            if result is not None and q is not None and self.plan_version!=q['version']:finish('native_plan_change')
            if result is not None or not high or self.plan is None or self.plan.kind!='forward' or self.hold or self.navigation_failure or t-self.t_last_decision<self.cfg.get('decision_interval_s',1.) or t-state['last_decide']<1.:return result
            state['last_decide']=t;action=self.decide(t,pose,traversed_xy,'predicted_local_mobility_loss');emit('prediction_deliberation',risk=risk,action=action,plan_version=self.plan_version);return action
        strategies.OMR.step=step
    if probe or control:
        orig_command=strategies.Strategy.command
        def command(self,pose):
            v,w,idx=orig_command(self,pose);t=state['t'];q=state['probe'];r=state['r'];risk=state['risk'];p=state['p'];xy=np.asarray(pose[:2])
            if v<.4 or abs(w)>.45 or self.plan is None or self.plan.kind!='forward' or self.hold or r is None or r.state!='driving':finish('native_command_or_plan_veto');return v,w,idx
            if q is not None and self.plan_version!=q['version']:finish('plan_version_changed');q=None
            if q is None and state['attempts']<2 and t-state['last_admit']>=.5 and v>.8 and risk is not None and model['uncertain_low']<=risk<model['threshold'] and all(np.linalg.norm(xy-a)>=3. for a in state['locations']):
                state['last_admit']=t
                evidence=observed_soft(self.belief,self.plan.path_xy,idx,pose) or (p.get('slip_valid') and p['slip']>=.25)
                if evidence:
                    best=escape_option(r,t,pose)
                    if best is not None and best['slack']>=4.:
                        q=dict(start=t,last=xy.copy(),distance=0.,version=self.plan_version);state['probe']=q;state['attempts']+=1;state['locations'].append(xy.copy());emit('probe_start',risk=risk,slack_s=best['slack'],control=control,xy=xy.tolist())
                    else:emit('probe_rejected_reserve',risk=risk,slack_s=None if best is None else best['slack'])
            if q is not None:
                cap=model['probe_speed'];return min(v,cap),float(w)*min(v,cap)/v,idx
            return v,w,idx
        strategies.Strategy.command=command
