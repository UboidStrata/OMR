"""Experimental graded continuation and goal-directed preferences. No terrain truth.
Installed only inside an isolated worker, after Combined Escape. Native hard checks
and commands remain active. Confidence is a heuristic mobility score, not probability.
"""
from collections import deque
import math
import numpy as np


def severity(slip, raw, ratio):
    return float(np.clip(max(slip, raw-.05, .8*(1-ratio)),0,1))


def confidence(slip, raw, ratio, speed_drop=0., slip_rise=0.):
    return float(np.clip(1-severity(slip,raw,ratio)-.5*max(0,speed_drop)-.5*max(0,slip_rise),0,1))


def route_geometry(path, pose, goal):
    a=np.vstack([np.asarray(pose[:2],float),np.asarray(path,float)])
    d=np.linalg.norm(a-np.asarray(goal),axis=1)
    length=float(np.linalg.norm(np.diff(a,axis=0),axis=1).sum())
    return length, float(max(0,d.max()-d[0])), float(max(0,length-d[0]))


class GradedGuard:
    def __init__(self):self.reset()
    def reset(self):
        self.hist=deque();self.last=None;self.warning_t=None;self.warning_distance=0.;self.firm_since=None
    def observe(self,t,pose,p,cmd,warning):
        keys=('v','v_wheel','slip','slip_ema','yaw_rate','roll','pitch','slip_age_s')
        valid=all(k in p and math.isfinite(float(p[k])) for k in keys) and bool(p.get('slip_valid')) and 0<=p['slip_age_s']<=.21 and cmd[0]>=.4 and p['v_wheel']>=.4 and abs(p['yaw_rate'])<=.50 and abs(cmd[1])<=.75 and max(abs(p['roll']),abs(p['pitch']))<=math.radians(8)
        valid=valid and all(math.isfinite(float(x)) for x in (*pose[:3],*cmd[:2]))
        xy=np.asarray(pose[:2],float)
        if self.last is not None:
            pt,prev=self.last;step=float(np.linalg.norm(xy-prev));continuous=0<t-pt<=.21
            if self.warning_t is not None:self.warning_distance+=step
            if not continuous:self.hist.clear();self.firm_since=None
        self.last=(t,xy)
        if warning and self.warning_t is None:self.warning_t=t;self.warning_distance=0.
        if not valid:
            self.hist.clear();self.firm_since=None;return dict(valid=False,eligible=False,reason='invalid_motion',confidence=None)
        v=float(p['v']);s=float(p['slip_ema']);raw=float(p['slip']);ratio=v/max(float(cmd[0]),.4)
        if s<.20 and raw<.25 and v>.45:
            if self.firm_since is None:self.firm_since=t
            if t-self.firm_since>=.5:self.warning_t=None;self.warning_distance=0.
        else:self.firm_since=None
        self.hist.append((t,*xy,float(pose[2]),v,s,raw,ratio))
        while self.hist and t-self.hist[0][0]>.81:self.hist.popleft()
        a=np.asarray(self.hist);out=dict(valid=True,eligible=False,reason='insufficient_history',confidence=confidence(s,raw,ratio),severity_proxy=severity(s,raw,ratio),speed=v,slip=s,raw=raw,ratio=ratio)
        if len(a)<6 or t-a[0,0]<.49:return out
        n=len(a)//2;early=a[:n];late=a[n:];drop=float(early[:,4].mean()-late[:,4].mean());rise=float(late[:,5].mean()-early[:,5].mean())
        delta=np.diff(a[:,1:3],axis=0);along=float(np.sum(delta[:,0]*np.cos(a[:-1,3])+delta[:,1]*np.sin(a[:-1,3]))/max(t-a[0,0],1e-6))
        c=confidence(s,raw,ratio,drop,rise);out.update(confidence=c,speed_drop=drop,slip_rise=rise,along_m_s=along,warning_distance_m=self.warning_distance,warning_age_s=None if self.warning_t is None else t-self.warning_t)
        # Strict upper bounds at least as conservative as Combined Escape's hard limits.
        if s>.49 or raw>.60 or v<.50 or ratio<.43 or late[:,4].min()<.45 or along<.45:
            out['reason']='low_confidence_or_hard_limit';return out
        if drop>.18 or (rise>.10 and drop>.06) or v-max(0,drop)*.75<.38:
            out['reason']='deteriorating_motion';return out
        # Lower severity gets longer permission. No renewal without measured firm motion.
        budget_s=18+34*c;budget_m=8+32*c
        out.update(budget_s=budget_s,budget_m=budget_m)
        if self.warning_t is None or t-self.warning_t>budget_s or self.warning_distance>budget_m or c<.48:
            out['reason']='confidence_budget';return out
        out.update(eligible=True,reason='stable_measured_forward_motion');return out


def install(profile,audit):
    flags=profile.get('graded_goal',{});graded=flags.get('graded',False);goal_pref=flags.get('goal',False)
    audit['graded_guard_ticks']=[];audit['goal_preferences']=[]
    if not (graded or goal_pref):return
    from omr import mobility,strategies,planner
    state={'strategy':None,'best':math.inf,'away_since':None,'last_probe':-math.inf,'probes':0};g=GradedGuard()
    init_original=strategies.Strategy.__init__
    def init(self,*args,**kwargs):
        init_original(self,*args,**kwargs);state.update(strategy=self,best=math.inf,away_since=None,last_probe=-math.inf,probes=0);g.reset()
    strategies.Strategy.__init__=init
    if graded:
        reserve_original=mobility.MobilityRecovery.escape_reserve_check
        def reserve(self,t,pose,p,cmd,out):
            native=reserve_original(self,t,pose,p,cmd,out)
            evidence=g.observe(t,pose,p,cmd,native.get('warning',False))
            s=state['strategy'];admitted=False;reason='native_not_due';ahead_slip=None
            if native.get('native_due') and not native.get('deferred') and evidence['eligible']:
                reason='no_checked_forward_route'
                if s is not None and s.plan is not None and s.plan.kind=='forward' and not s.hold and s.controller_stop_reason is None:
                    route=np.asarray(s.plan.path_xy[max(0,min(s.tracker.idx,len(s.plan.path_xy)-1)):],float)
                    route=np.vstack([np.asarray(pose[:2]),route]);lengths=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
                    end=min(len(route),max(2,int(np.searchsorted(lengths,3.5,side='left'))+1));ahead=route[:end]
                    d=ahead[-1]-ahead[0];b=self.belief
                    if np.linalg.norm(d)>.4 and np.dot(d,[math.cos(pose[2]),math.sin(pose[2])])>.25 and not planner.path_blocked(b,ahead,skip_block_m=1.6):
                        iy,ix,_,dist=planner._path_projection(b,ahead);mask=dist>.5
                        if mask.any():
                            obs=b.n_obs[iy[mask],ix[mask]]>0;expected=b.expected_slip()[0][iy[mask],ix[mask]];ahead_slip=float(expected.max())
                            # Conservative observed-route veto. No evaluator softness or hidden mask.
                            if obs.mean()>=.60 and ahead_slip<=.66 and not b.mobility_exclusion[iy[mask],ix[mask]].any():
                                admitted=True;reason='graded_checked_continuation'
                            else:reason='forward_risk_or_unknown'
            elif native.get('native_due'):reason='native_deferral' if native.get('deferred') else evidence['reason']
            audit['graded_guard_ticks'].append(dict(t=float(t),original_reason=native['reason'],native_due=bool(native.get('native_due')),native_deferred=bool(native.get('deferred')),admitted=admitted,decision=reason,ahead_expected_slip=ahead_slip,**evidence))
            if admitted:return {**native,'deferred':True,'mode':'stable','reason':'graded_checked_continuation'}
            return native
        mobility.MobilityRecovery.escape_reserve_check=reserve
        update_original=mobility.MobilityRecovery.update
        def update(self,t,pose,p,cmd):
            if self.state!='driving':g.reset()
            return update_original(self,t,pose,p,cmd)
        mobility.MobilityRecovery.update=update
    if goal_pref:
        # Two checked searches. Add only a nonnegative distance/outward penalty
        # to the alternate search grid; never remove a lethal mask or relax risk.
        grid_original=planner._cost_grid;plan_original=planner.plan_path;context={'value':None}
        def cost_grid(b,lam,avoid_mask,avoid_penalty):
            maps,cost=grid_original(b,lam,avoid_mask,avoid_penalty)
            if context['value'] is None:return maps,cost
            start,goal=context['value'];coords=np.arange(b.N)*b.res-(b.N-1)*b.res/2
            radial=np.hypot(coords[None,:]-goal[0],coords[:,None]-goal[1]);r0=np.linalg.norm(start-goal)
            penalty=b.res*(.65+.10*np.maximum(0,radial-r0))
            return maps,np.where(cost>0,cost+penalty,cost)
        planner._cost_grid=cost_grid
        def quality(b,plan,start,goal,lam):
            if plan is None or len(plan.path_xy)<2:return None
            path=np.asarray(plan.path_xy,float);m,sd,risk,blocked=planner.evaluate_path(b,path,skip_block_m=1.6)
            if blocked or not all(math.isfinite(x) for x in (m,sd,risk)) or np.linalg.norm(path[-1]-goal)>1.5:return None
            L,away,extra=route_geometry(path,start,goal);return dict(score=float(m+lam*sd),risk=float(risk),length=L,away=away,extra=extra,utility=float(m+lam*sd+.65*extra+1.5*away))
        def plan_path(b,start_xy,goal_xy,*args,**kwargs):
            base=plan_original(b,start_xy,goal_xy,*args,**kwargs);s=state['strategy']
            if context['value'] is not None or s is None or not np.allclose(goal_xy,s.goal,atol=1e-6,rtol=0) or base is None:return base
            lam=float(kwargs.get('lam',args[0] if args else 0.));start=np.asarray(start_xy);goal=np.asarray(goal_xy);q=quality(b,base,start,goal,lam)
            if q is None or (q['extra']<3 and q['away']<1):return base
            context['value']=(start,goal)
            try:alt=plan_original(b,start_xy,goal_xy,*args,**kwargs)
            finally:context['value']=None
            a=quality(b,alt,start,goal,lam)
            ok=bool(a and a['risk']<=q['risk']+1e-8 and a['score']<=q['score']*1.05+1. and a['utility']<q['utility']-.5 and (a['length']<q['length']-.75 or a['away']<q['away']-.75))
            audit['goal_preferences'].append(dict(event='route_comparison',t=float(kwargs.get('t_now',0)),selected=ok,base=q,alternative=a))
            return alt if ok else base
        planner.plan_path=plan_path
        step_original=strategies.OMR.step
        def step(self,t,pose,p,map_updated,traversed_xy):
            d=float(np.linalg.norm(np.asarray(pose[:2])-self.goal));state['best']=min(state['best'],d)
            if d-state['best']>=4:
                if state['away_since'] is None:state['away_since']=t
            else:state['away_since']=None
            result=step_original(self,t,pose,p,map_updated,traversed_xy)
            if result is not None or self.hold or self.plan is None or self.plan.kind!='forward' or self.controller_stop_reason is not None or self.navigation_failure or state['away_since'] is None or t-state['away_since']<2 or t-state['last_probe']<8 or state['probes']>=4 or not self.can_replan(t):return result
            state['last_probe']=t;state['probes']+=1;start=np.asarray(pose[:2]);goal=np.asarray(self.goal);current=quality(self.belief, type('Route',(),{'path_xy':self.plan.path_xy[self.tracker.idx:]})(),start,goal,self.lam_plan)
            alt=planner.plan_path(self.belief,tuple(start),self.goal,lam=self.lam_plan,t_now=t);a=quality(self.belief,alt,start,goal,self.lam_plan)
            ok=bool(current and a and a['risk']<=current['risk']+1e-8 and a['score']<=current['score']*1.05+1. and a['utility']<current['utility']-1. and (a['length']<current['length']-1.5 or a['away']<current['away']-1.5))
            audit['goal_preferences'].append(dict(event='outward_reassessment',t=float(t),selected=ok,away_from_best=d-state['best'],base=current,alternative=a))
            if ok and self._commit(alt,t,'goal_progress_replan'):
                self.t_last_replan=t;self.t_last_decision=t;return 'goal_progress_replan'
            return result
        strategies.OMR.step=step
