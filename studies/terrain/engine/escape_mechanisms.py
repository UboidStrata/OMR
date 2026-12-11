"""New physical recovery options. Observation-only, per-episode installation.
No evaluator terrain, no modified physics, no safety-mask clearing. Experimental.
"""
import copy, math
from collections import deque
import numpy as np


def length(path):
    return float(np.linalg.norm(np.diff(np.asarray(path),axis=0),axis=1).sum())

def wrap(x): return (x+math.pi)%(2*math.pi)-math.pi

def anchors(r, pose, now):
    """Enumerate chronological backtracks, not straight-line shortcuts. Keep native
    age, firm evidence, minimum separation, maximum distance and geometry rules.
    Estimate time with a declared conservative speed, never call it a bound."""
    pts=[np.asarray(pose[:2],float)]; d=0.; out=[]
    for s in reversed(r.history):
        if now-s['t']>40.: break
        p=np.asarray(s['xy'],float); step=float(np.linalg.norm(p-pts[-1]))
        if step<.1: continue
        d+=step
        if d>r.value('mobility_max_backtrack_m',8.)+1e-9: break
        pts.append(p)
        if not s['firm'] or d<r.value('mobility_anchor_fallback_m',1.5): continue
        path=np.array(pts); iy,ix=r.belief.xy_to_ij(*p)
        excluded=bool(r.belief.mobility_exclusion[iy,ix])
        # Initial reverse tangent is based on the same .8m target rule as native control.
        j=next((j for j,q in enumerate(path[1:],1) if np.linalg.norm(q-path[0])>=.8),len(path)-1)
        q=path[j]-path[0]; err=abs(wrap(math.atan2(q[1],q[0])-pose[2]-math.pi))
        alignment=err>.8
        align_ok=not alignment or r.rotation_clear(pose)
        geometry=not excluded and align_ok and r.geometry_clear(pose,path)
        # Constant .6m/s is a command, not achieved speed. .4m/s is an explicit
        # design hypothesis for screening; it will be checked against telemetry.
        eta=d/min(.4,r.value('mobility_reverse_speed',.6))+ (4. if alignment else 1.)
        slack=min(r.value('mobility_return_timeout_s',20.),160.-now)-eta
        out.append(dict(path=path,distance=d,slack=slack,eta=eta,geometry=bool(geometry),preferred=d>=r.value('mobility_backoff_m',3.),heading_error=err,excluded=excluded,age=now-s['t']))
    return out

def ranked(candidates):
    ok=[x for x in candidates if x['geometry'] and x['slack']>=0]
    if not ok:return None
    comfortable=[x for x in ok if x['preferred'] and x['slack']>=2.]
    return min(comfortable,key=lambda x:x['eta']) if comfortable else max(ok,key=lambda x:x['slack'])

def public(rows):
    return [{k:v for k,v in x.items() if k!='path'}|{'anchor':x['path'][-1].tolist()} for x in rows]

def valid(p,cmd):
    keys=('v','v_wheel','slip','slip_ema','yaw_rate','roll','pitch','slip_age_s')
    return bool(all(k in p and math.isfinite(float(p[k])) for k in keys) and p.get('slip_valid') and 0<=p['slip_age_s']<=.21 and cmd[0]>=.4 and p['v_wheel']>=.4 and abs(p['yaw_rate'])<=.5 and abs(cmd[1])<=.75 and max(abs(p['roll']),abs(p['pitch']))<=math.radians(8))

class ForwardEvidence:
    def __init__(self): self.samples=deque()
    def add(self,t,p,cmd):
        if not valid(p,cmd) or (self.samples and not 0<t-self.samples[-1][0]<=.21): self.samples.clear()
        if valid(p,cmd):
            self.samples.append((t,float(p['v']),float(p['slip_ema']),float(p['slip']),float(p['v']/max(cmd[0],.4))))
            while self.samples and t-self.samples[0][0]>.71:self.samples.popleft()
    def stable(self):
        if len(self.samples)<5 or self.samples[-1][0]-self.samples[0][0]<.39:return False
        a=np.array(self.samples); n=len(a)//2
        return bool(a[-3:,1].min()>=.45 and a[-3:,4].min()>=.38 and a[-3:,2].max()<=.60 and a[-3:,3].max()<=.72 and a[n:,2].mean()-a[:n,2].mean()<=.09 and a[:n,1].mean()-a[n:,1].mean()<=.20)

def install(profile,audit):
    from omr import mobility, strategies, planner
    flags=profile.get('escape_study',{})
    schedule=bool(flags.get('schedule')); reserve=bool(flags.get('reserve')); forward=bool(flags.get('forward')); checkpoint=bool(flags.get('checkpoint'))
    audit['escape_events']=[]; audit['anchor_options']=[]
    if not (schedule or reserve or forward or checkpoint):return
    state={'strategy':None,'evidence':ForwardEvidence(),'used':False,'trial':None,'last_reserve_probe':-1e9,'reverse_firm_since':None,'previous_command':(0.,0.),'last_checkpoint_probe':-1e9}
    orig_init=strategies.Strategy.__init__
    def init(self,*a,**k):
        orig_init(self,*a,**k);state['strategy']=self
    strategies.Strategy.__init__=init
    orig_choose=mobility.MobilityRecovery.choose_backtrack
    orig_start=mobility.MobilityRecovery.start
    orig_update=mobility.MobilityRecovery.update
    def emit(t,event,**kw):audit['escape_events'].append(dict(t=float(t),event=event,**kw))
    def choose(self,pose):
        if not schedule:return orig_choose(self,pose)
        rows=anchors(self,pose,self.last_time); best=ranked(rows)
        audit['anchor_options'].append(dict(t=self.last_time,phase='actual_request',options=public(rows),selected=None if best is None else best['path'][-1].tolist()))
        # Do not make a modeled time estimate an additional fatal safety veto.
        # If no candidate passes the estimate, retain native behavior.
        if best is None:return orig_choose(self,pose)
        self.diagnostic['anchor_search']=dict(selection='time_feasible_rank',selected_distance_m=best['distance'],estimated_slack_s=best['slack'],candidates=public(rows))
        return best['path']
    mobility.MobilityRecovery.choose_backtrack=choose
    def probe(self,t,pose,p):
        # Emulate native avoidance on a copy; never paint the live map merely to probe.
        q=copy.copy(self);q.belief=copy.deepcopy(self.belief);q.belief._read_cache=None;q.history=copy.deepcopy(self.history);q.last_time=t;q.diagnostic={}
        q.remember(t,pose,p);q.avoidance(pose)
        return anchors(q,pose,t)
    def reserve_check(self,t,pose,p,cmd,out):
        if not reserve or not out['deferred'] or not state['evidence'].stable() or self.retreats_started>=self.value('mobility_max_returns',3):return out
        # Only act near estimated expiration of a currently feasible reverse option.
        # No extra warning if there is no feasible option or ample slack.
        if t-state['last_reserve_probe']<.29:return out
        state['last_reserve_probe']=t
        rows=probe(self,t,pose,p);best=ranked(rows)
        if best is None or max(x['slack'] for x in rows if x['geometry'])>2.:return out
        audit['anchor_options'].append(dict(t=t,phase='reserve_release',options=public(rows),selected=best['path'][-1].tolist()))
        emit(t,'reserve_release',distance_m=best['distance'],slack_s=best['slack'])
        return {**out,'deferred':False,'mode':'reserve_release','reason':'estimated_return_window_closing'}
    if reserve:mobility.MobilityRecovery.escape_reserve_check=reserve_check
    def target(self,t,pose):
        """Observed low-softness forward exits, not confirmed firm anchors. Bounded
        search. The current belief and native exclusion/geometry remain intact."""
        s=state['strategy'];b=self.belief;xy=np.array(pose[:2]);goals=[]
        soft=b.p_soft; strength=b.a_soft+b.a_firm
        for d in (2.,3.,4.):
            for angle in (0.,-.35,.35,-.70,.70):
                g=xy+d*np.array([math.cos(pose[2]+angle),math.sin(pose[2]+angle)])
                if np.any(np.abs(g)>((b.N-1)*b.res/2-1.5)):continue
                iy,ix=b.xy_to_ij(*g)
                if b.n_obs[iy,ix]<=0 or strength[iy,ix]<3. or soft[iy,ix]>.25 or b.mobility_exclusion[iy,ix]:continue
                if b.measured_obstacles()[iy,ix] or b.p_lethal_slope()[iy,ix]>.3:continue
                goals.append(tuple(b.ij_to_xy(iy,ix)))
        goals=list(dict.fromkeys(goals)); candidates=[]
        if not goals:return None
        for goal,plan in zip(goals,planner.plan_many(b,tuple(xy),goals,lam=s.lam_plan,t_now=t)):
            if plan is None or len(plan.path_xy)<2:continue
            path=np.asarray(plan.path_xy);d=length(path)
            if d>4.5 or d<1.5 or np.linalg.norm(path[-1]-goal)>.75:continue
            delta=path[min(2,len(path)-1)]-xy
            if np.linalg.norm(delta)<.1 or abs(wrap(math.atan2(delta[1],delta[0])-pose[2]))>.75:continue
            m,sd,risk,blocked=planner.evaluate_path(b,path,skip_block_m=1.6)
            if blocked or risk>self.value('max_candidate_stuck',1.):continue
            iy,ix=b.xy_to_ij(*goal)
            candidates.append((float(m+s.lam_plan*sd),d,float(soft[iy,ix]),path))
        if not candidates:return None
        return min(candidates,key=lambda z:z[:3])
    def start(self,t,pose):
        if forward and not state['used'] and state['strategy'] is not None and state['evidence'].stable() and self.retreats_started<self.value('mobility_max_returns',3) and t<150.:
            rows=probe(self,t,pose,self.last_proprio);best=ranked(rows)
            # Forward escape is an alternative to an unavailable/costly retreat,
            # not an unconditional extra continuation window.
            alt=target(self,t,pose)
            if alt is not None and (best is None or alt[1]+1.<best['distance']):
                state['used']=True; tracker=copy.deepcopy(state['strategy'].tracker);tracker.reset();tracker.goal_tol=.45
                state['trial']=dict(path=alt[3],tracker=tracker,start=t,last=np.array(pose[:2]),distance=0.,firm_since=None,initial_goal_distance=float(np.linalg.norm(np.array(pose[:2])-alt[3][-1])))
                self.state='forward_escape';self.started_at=t;self.reason='bounded_observed_forward_exit';self.contact=list(map(float,pose)); self.events.append((t,'mobility_forward_escape_start'))
                emit(t,'forward_start',target=alt[3][-1].tolist(),path=alt[3].tolist(),length_m=alt[1],score=alt[0],backtrack_distance_m=None if best is None else best['distance'])
                return escape_tick(self,t,pose,self.last_proprio,None,initial=True)
            emit(t,'forward_not_admitted',reverse_available=best is not None,forward_candidate=alt is not None)
        return orig_start(self,t,pose)
    mobility.MobilityRecovery.start=start
    if checkpoint:
        orig_retreat=mobility.MobilityRecovery.retreat_command
        def retreat(self,t,pose):
            # The native controller retains priority: never override an existing
            # deviation, obstacle, timeout, alignment or arrival decision.
            cmd=orig_retreat(self,t,pose)
            p=self.last_proprio or {};prev=state['previous_command']
            valid_reverse=(self.state=='retreating' and cmd[0]<-.05 and prev[0]<-.3 and p.get('slip_valid',False)
                and all(k in p and math.isfinite(float(p[k])) for k in ('v','v_wheel','slip','slip_ema','slip_age_s','yaw_rate','roll','pitch'))
                and p['v']<=-.30 and p['v_wheel']<=-.3 and p['slip_ema']<=self.value('mobility_firm_slip',.15) and p['slip']<=.20
                and 0<=p['slip_age_s']<=.21 and abs(p['yaw_rate'])<=.35 and max(abs(p['roll']),abs(p['pitch']))<=math.radians(8))
            if not valid_reverse or self.contact is None:
                state['reverse_firm_since']=None;return cmd
            if state['reverse_firm_since'] is None:state['reverse_firm_since']=t
            if t-state['reverse_firm_since']<.7 or t-state['last_checkpoint_probe']<.5:return cmd
            xy=np.asarray(pose[:2]);contact=np.asarray(self.contact[:2]);s=state['strategy'];b=self.belief
            if s is None or np.linalg.norm(xy-contact)<self.value('mobility_backoff_m',3.):return cmd
            if np.linalg.norm(xy-self.anchor)<=.75:return cmd # let the native arrival finish
            iy,ix=b.xy_to_ij(*xy)
            if b.mobility_exclusion[iy,ix] or b.measured_obstacles()[iy,ix] or b.p_lethal_slope()[iy,ix]>.3:return cmd
            state['last_checkpoint_probe']=t
            route=planner.plan_path(b,tuple(xy),s.goal,lam=s.lam_plan,t_now=t)
            if route is None:return cmd
            m,sd,risk,blocked=planner.evaluate_path(b,route.path_xy,skip_block_m=1.6)
            if blocked or risk>self.value('max_candidate_stuck',1.) or m+s.lam_plan*sd>160.-t:return cmd
            if np.min(np.linalg.norm(np.asarray(route.path_xy)-contact,axis=1))<1.5:return cmd
            emit(t,'reverse_checkpoint',old_anchor=self.anchor.tolist(),new_anchor=xy.tolist(),remaining_original_m=float(np.linalg.norm(xy-self.anchor)),slip=float(p['slip_ema']),reverse_speed=float(-p['v']),onward_score_s=float(m+s.lam_plan*sd),onward_path=route.path_xy.tolist())
            self.anchor=xy.copy();self.state='replan';self.reason=None;self.retreats_completed+=1
            self.events.append((t,'mobility_reverse_checkpoint'));self.events.append((t,'mobility_anchor_reached'));state['reverse_firm_since']=None
            return 0.,0.
        mobility.MobilityRecovery.retreat_command=retreat
    def escape_tick(self,t,pose,p,cmd,initial=False):
        q=state['trial'];xy=np.array(pose[:2]);q['distance']+=float(np.linalg.norm(xy-q['last']));q['last']=xy.copy();rem=float(np.linalg.norm(xy-q['path'][-1]));self.last_time=t;self.last_proprio=dict(p)
        self.remember(t,pose,p)
        if not initial:
            # Preserve the original guard's hard bounds; no motion after bad samples.
            bad=(not valid(p,cmd) or p['slip_ema']>.60 or p['slip']>.72 or p['v']<.38 or p['v']/max(cmd[0],.4)<.38)
            if not bad and p['slip_ema']<=self.value('mobility_firm_slip',.15) and p['v']>=.3:
                if q['firm_since'] is None:q['firm_since']=t
                if t-q['firm_since']>=.5 and q['distance']>=.75:
                    self.anchor=xy.copy(); self.state='replan';self.reason=None;state['trial']=None;self.events.append((t,'mobility_forward_escape_firm'));emit(t,'forward_confirmed_firm',distance_m=q['distance'],remaining_m=rem,duration_s=t-q['start']);return 0.,0.
            else:q['firm_since']=None
            if bad or t-q['start']>=6. or q['distance']>=4.5 or (t-q['start']>=2. and q['initial_goal_distance']-rem<.5):
                emit(t,'forward_abort',bad_motion=bool(bad),distance_m=q['distance'],duration_s=t-q['start'],remaining_m=rem)
                state['trial']=None;self.state='driving';self.events.append((t,'mobility_forward_escape_abort'));return orig_start(self,t,pose)
        if rem<=.45 or planner.path_blocked(self.belief,q['path'][q['tracker'].idx:],skip_block_m=1.6):
            emit(t,'forward_abort_path_or_unconfirmed_arrival',distance_m=q['distance']);state['trial']=None;self.state='driving';return orig_start(self,t,pose)
        v,w,_=q['tracker'].step(pose,q['path'],self.belief,speed_scale=.65,reverse_ok=False)
        if not (math.isfinite(v) and math.isfinite(w) and v>=.4 and abs(w)<=.75):
            emit(t,'forward_abort_tracker_veto',reason=getattr(q['tracker'],'last_stop_reason',None));state['trial']=None;self.state='driving';return orig_start(self,t,pose)
        return float(v),float(w)
    def update(self,t,pose,p,cmd):
        state['previous_command']=tuple(cmd[:2])
        if self.enabled and self.state=='forward_escape':
            ret=escape_tick(self,t,pose,p,cmd)
            audit['gate_ticks'].append(dict(t=float(t),mode='forward_escape',reason='bounded_exit',warning=False,native_due=False,deferred=False,command_v=float(cmd[0]),command_w=float(cmd[1]),recovery_state=self.state))
            return ret
        if self.enabled and self.state=='driving':state['evidence'].add(t,p,cmd)
        else:state['evidence'].samples.clear()
        return orig_update(self,t,pose,p,cmd)
    mobility.MobilityRecovery.update=update
