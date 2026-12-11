"""Persistent observation-only mapping; no simulator truth or evaluator input."""
import os, math, hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt, maximum_filter
N=161; RES=.5; HALF=40.
KEYS=('sem_n','sem_soft','sem_trials','lidar_n','height_sum','height_sq','contact_n','slip_sum','ratio_sum','speed_sum','good_trials','bad_trials','contact_trials')
OBS=('sem_n','sem_soft','lidar_n','height_sum','height_sq','contact_n','slip_sum','ratio_sum','speed_sum','good_n','bad_n')
Y,X=np.mgrid[:N,:N]; INTERIOR=(abs(X*RES-HALF)<=36)&(abs(Y*RES-HALF)<=36)
def empty(keys=KEYS):return {k:np.zeros((N,N),np.float64) for k in keys}
def digest(m):
    h=hashlib.sha256()
    for k in sorted(m):h.update(k.encode());h.update(np.ascontiguousarray(m[k],dtype='<f8').tobytes())
    return h.hexdigest()
def save(path,m):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp.npz');np.savez_compressed(tmp,**m);tmp.replace(p)
def load(path,keys=KEYS):
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!=set(keys):raise ValueError('wrong memory schema')
        m={k:z[k].astype(np.float64) for k in keys}
    if any(v.shape!=(N,N) or not np.isfinite(v).all() for v in m.values()):raise ValueError('invalid map')
    return m
def ij(xy):
    a=np.asarray(xy);q=np.rint((a+HALF)/RES).astype(int);return np.clip(q[...,1],0,N-1),np.clip(q[...,0],0,N-1)
def xy(indices):return np.asarray(indices)[:,::-1]*RES-HALF
def merge(m,o):
    # One encounter is one vote; cap correlated within-trial counts. Height stats
    # and semantic fractions remain based only on real sensor calls.
    a={k:v.copy() for k,v in m.items()}
    for n,others,cap in [('sem_n',['sem_soft'],10),('lidar_n',['height_sum','height_sq'],12),('contact_n',['slip_sum','ratio_sum','speed_sum'],12)]:
        w=np.minimum(1,cap/np.maximum(o[n],1));a[n]+=o[n]*w
        for k in others:a[k]+=o[k]*w
    a['sem_trials']+=(o['sem_n']>=1);a['contact_trials']+=(o['contact_n']>=2)
    # Strong negative evidence is local and deliberately conservative. A generic
    # timeout or missing anchor is not a sand label. Do not unlearn bad votes.
    a['good_trials']+=(o['good_n']>=3)&(o['bad_n']==0)
    a['bad_trials']+=o['bad_n']>=3
    return a

def fields(m, *, strict=False):
    if strict:
        return direct_fields(m)

    # Neighbourhood inference is explicitly distinguished from directly observed cells.
    g=lambda a:gaussian_filter(a,2.,mode='constant')
    den=g(m['sem_n']);p=np.divide(g(m['sem_soft']),den,out=np.full_like(den,.5),where=den>1e-9)
    near_sem=distance_transform_edt(m['sem_n']<2)*RES if (m['sem_n']>=2).any() else np.full((N,N),1e6)
    sem_known=(near_sem<=1.5)&(g(m['sem_trials'])>=.12)&(den>=.18)
    near_contact=distance_transform_edt(m['contact_n']<2)*RES if (m['contact_n']>=2).any() else np.full((N,N),1e6)
    cn=g(m['contact_n']);slip=np.divide(g(m['slip_sum']),cn,out=np.full_like(cn,.5),where=cn>1e-9)
    ratio=np.divide(g(m['ratio_sum']),cn,out=np.zeros_like(cn),where=cn>1e-9)
    speed=np.divide(g(m['speed_sum']),cn,out=np.zeros_like(cn),where=cn>1e-9)
    contact=(near_contact<=1.)&(cn>=.15)
    # Repeated stable contacts required to certify soft sand. Two distinct trials
    # in the local neighbourhood, not two consecutive control ticks.
    good=(maximum_filter(m['good_trials'],size=5)>=2)&contact&(slip<=.52)&(ratio>=.48)
    raw_bad=m['bad_trials']>=1
    bad=(distance_transform_edt(~raw_bad)*RES<=1.5) if raw_bad.any() else raw_bad.copy()
    firm=sem_known&(p<=.27)&~(contact&(slip>.40))
    known=sem_known|contact
    supported=(firm|good)&~bad
    # High-risk evidence is sticky; uncertain soft ground remains unknown for
    # exploitation rather than being called impassable ground truth.
    stress=np.where(contact,np.maximum(slip,1-ratio),np.where(sem_known,.25+.6*p,.8));stress=np.clip(stress,0,1)
    # Never allow use of map boundaries, unknown or unverified soft terrain in final.
    raw_forbidden=~supported|(~INTERIOR)
    margin=distance_transform_edt(~raw_forbidden)*RES
    allowed=margin>1.0
    cost=(1.+1.8*stress+1.4*np.where(good,slip,0.))
    cost=np.where(allowed,cost,np.inf)
    return dict(p=p,known=known,contact=contact,good=good,bad=bad,firm=firm,supported=supported,raw_forbidden=raw_forbidden,allowed=allowed,cost=cost,stress=stress,contact_speed=speed)

def direct_fields(m):
    # No spatial interpolation or inferred terrain labels. Safety margin is
    # applied to planning eligibility only, not the evidence map.
    den=m['sem_n'];p=np.divide(m['sem_soft'],den,out=np.full_like(den,.5),where=den>0)
    sem_known=den>=1; cn=m['contact_n'];contact=cn>=2
    slip=np.divide(m['slip_sum'],cn,out=np.full_like(cn,.5),where=cn>0)
    ratio=np.divide(m['ratio_sum'],cn,out=np.zeros_like(cn),where=cn>0)
    speed=np.divide(m['speed_sum'],cn,out=np.zeros_like(cn),where=cn>0)
    good=(m['good_trials']>=2)&contact&(slip<=.52)&(ratio>=.48)
    bad=m['bad_trials']>=1
    firm=sem_known&(p<=.27)&~(contact&(slip>.40))
    known=sem_known|contact|(m['lidar_n']>0)
    supported=(firm|good)&~bad
    stress=np.clip(np.where(contact,np.maximum(slip,1-ratio),np.where(sem_known,.25+.6*p,.8)),0,1)
    raw_forbidden=~supported|~INTERIOR
    allowed=distance_transform_edt(~raw_forbidden)*RES>1.0
    cost=np.where(allowed,1.+1.8*stress+1.4*np.where(good,slip,0.),np.inf)
    return dict(p=p,known=known,contact=contact,good=good,bad=bad,firm=firm,supported=supported,raw_forbidden=raw_forbidden,allowed=allowed,cost=cost,stress=stress,contact_speed=speed)

def coverage(m, *, strict=False):
    f=fields(m, strict=strict);d=INTERIOR;n=d.sum();frac=lambda mask:float((mask&d).sum()/n)
    soft=f['known']&(f['p']>.35)&d
    coverage_key = 'direct_evidence' if strict else 'observed_or_local_inference'
    contact_key = 'direct_contact' if strict else 'contact_neighbourhood'
    return dict(semantic_direct=frac(m['sem_n']>0),lidar_direct=frac(m['lidar_n']>0),supported_traversability=frac(f['supported']),blocked_from_bad_contact=frac(f['bad']),final_route_eligible=frac(f['allowed']),suspected_soft_contact=float((soft&f['contact']).sum()/max(soft.sum(),1)),suspected_soft_cells=int(soft.sum()), **{coverage_key: frac(f['known']), contact_key: frac(f['contact'])})

def route(m,start,goal, *, strict=False):
    f=fields(m, strict=strict);a=tuple(int(v) for v in ij(start[:2]));b=tuple(int(v) for v in ij(goal));cost=f['cost']
    if not (np.isfinite(cost[a]) and np.isfinite(cost[b])):return None,'endpoint_not_supported'
    from skimage.graph import MCP_Geometric
    search=MCP_Geometric(cost,fully_connected=True);dist,_=search.find_costs([a],[b]);
    if not np.isfinite(dist[b]):return None,'no_supported_corridor'
    path=xy(search.traceback(b));path[0]=start[:2];path[-1]=goal
    return dict(path=path.tolist(),grid_cost=float(dist[b]*RES),length_m=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),start=list(start),goal=list(goal),memory_sha=digest(m)),None

def observe_trace(o,diag):
    prev=(0.,0.);run=0;bad_run=[]
    for q in diag:
        p=q['proprio'];x,y,yaw=q['pre_pose'];v=float(p['v']);sl=float(p['slip_ema']);vw=float(p['v_wheel']);
        valid=(p.get('slip_valid',False) and 0<=p.get('slip_age_s',9)<=.21 and prev[0]>=.5 and vw>=.35 and abs(prev[1])<=.65 and abs(p['yaw_rate'])<=.5 and max(abs(p['roll']),abs(p['pitch']))<=math.radians(8))
        run=run+1 if valid else 0
        if run>=5:
            cell=ij((x,y));ratio=float(np.clip(v/max(prev[0],.5),0,1.2));o['contact_n'][cell]+=1;o['slip_sum'][cell]+=np.clip(sl,0,1);o['ratio_sum'][cell]+=ratio;o['speed_sum'][cell]+=max(0.,v)
            good=(v>=.45 and ratio>=.50 and sl<=.52 and p['slip']<=.65)
            bad=(sl>=.62 and ratio<=.42 and v<=.55)
            if good:o['good_n'][cell]+=1
            if bad:bad_run.append(cell)
            else:bad_run=[]
            if len(bad_run)==5:
                # five consecutive bad measured samples, assign three evidence
                # units at each actually occupied cell, not future or truth cells.
                for c in set(bad_run):o['bad_n'][c]+=3
                bad_run=[]
        else:bad_run=[]
        prev=q['final_command']

def install(profile,audit,cfg):
    """Runs inside native worker after Combined Escape installation."""
    mode=os.environ.get('ROAM_MODE');
    if not mode:return None
    from omr import mapping,strategies,mobility,planner
    memory=load(os.environ['ROAM_MEMORY']);f=fields(memory, strict=os.environ.get('ROAM_EVIDENCE')=='direct');o=empty(OBS);sha=digest(memory);frames=[]
    audit['roaming']=dict(mode=mode,memory_sha=sha,route=None,abort=None,negative_commands_blocked=0)
    if mode=='explore':
        sem=mapping.BeliefMap.update_semantic; lidar=mapping.BeliefMap.update_lidar
        def semantic(self,iy,ix,label_soft,weight):
            iy=np.asarray(iy);ix=np.asarray(ix);label=np.asarray(label_soft);weight=np.asarray(weight);mask=weight>=.99 # near, reliable camera labels only
            np.add.at(o['sem_n'],(iy[mask],ix[mask]),weight[mask]);np.add.at(o['sem_soft'],(iy[mask],ix[mask]),weight[mask]*label[mask]);return sem(self,iy,ix,label_soft,weight if isinstance(weight,np.ndarray) else np.asarray(weight))
        def li(self,pts,origin):
            pts=np.asarray(pts);r=np.linalg.norm(pts-origin,axis=1);keep=(r<=12)&(np.abs(pts[:,0])<=HALF)&(np.abs(pts[:,1])<=HALF);p=pts[keep];cell=ij(p[:,:2]);np.add.at(o['lidar_n'],cell,1);np.add.at(o['height_sum'],cell,p[:,2]);np.add.at(o['height_sq'],cell,p[:,2]**2);return lidar(self,pts,origin)
        mapping.BeliefMap.update_semantic=semantic;mapping.BeliefMap.update_lidar=li
    if mode in ('explore','final'):
        original_init=mapping.BeliefMap.__init__
        def init(self,*args,**kw):
            original_init(self,*args,**kw)
            # Bounded remembered semantic observations, not inferred truth, and
            # measured height statistics. Do not reuse monitor-propagated evidence.
            den=memory['sem_n'];w=np.minimum(den,12.);p=np.divide(memory['sem_soft'],den,out=np.zeros_like(den),where=den>0);self.a_soft+=w*p;self.a_firm+=w*(1-p)
            hn=memory['lidar_n'];hweight=np.minimum(hn,12)*50;self.w_sum+=hweight;self.wh_sum+=hweight*np.divide(memory['height_sum'],hn,out=np.zeros_like(hn),where=hn>0);self.wh2_sum+=hweight*np.divide(memory['height_sq'],hn,out=np.zeros_like(hn),where=hn>0);self.n_obs+=np.minimum(hn,12).astype(np.int32)
            self.mobility_exclusion|=f['bad'] if mode=='explore' else f['raw_forbidden'];self._dirty=True;self.invalidate_reads()
        mapping.BeliefMap.__init__=init
    if mode=='explore':
        native_cost=mapping.BeliefMap.cost_maps
        def cost_maps(self,*args,**kwargs):
            mean,std,lethal,risk=native_cost(self,*args,**kwargs)
            # Stable repeated contact supplies a local mobility estimate. Never
            # lower geometric hazard penalties or erase live exclusions; keep
            # uncertainty and half of the native stuck-risk charge.
            eligible=f['good']&~f['bad']&~lethal&~self.mobility_exclusion&(f['contact_speed']>=.45)&(self.p_lethal_slope()<.1)
            if not eligible.any():return mean,std,lethal,risk
            mean=mean.copy();risk=risk.copy();estimate=RES/np.maximum(f['contact_speed'],.45)
            mean[eligible]=np.minimum(mean[eligible],.5*mean[eligible]+.5*estimate[eligible]);risk[eligible]*=.5
            return mean,std,lethal,risk
        mapping.BeliefMap.cost_maps=cost_maps
    if mode=='final':
        import json
        spec=json.loads(Path(os.environ['ROAM_ROUTE']).read_text());planned=spec['route'];audit['roaming']['route']=spec
        if planned is not None and planned['memory_sha']!=sha:raise RuntimeError('route/map mismatch')
        state={'s':None};base_commit=strategies.Strategy._commit;orig_command=strategies.Strategy.command
        def stop(s,reason):
            if audit['roaming']['abort'] is None:audit['roaming']['abort']=reason
            s.navigation_failure='frozen_route:'+reason;s.hold=True
        def reset(self,pose,t):
            state['s']=self
            if planned is None:stop(self,spec['reason']);return False
            if np.linalg.norm(np.asarray(pose[:2])-planned['start'][:2])>1.0 or not np.allclose(self.goal,planned['goal']):stop(self,'endpoint_mismatch');return False
            path=np.asarray(planned['path'],float);inds=[tuple(map(int,v)) for v in zip(*ij(path))];c=np.array([f['cost'][v]*RES for v in inds]);plan=planner.Plan(inds,path,planned['grid_cost'],0.,c,np.zeros(len(path)),t_commit=t)
            # Preserve native checked pursuit, but bypass hybrid arc search in
            # this strict execution-only arm. No local recovery search either.
            native=next((cls for cls in type(self.tracker).__mro__ if cls.__name__=='PurePursuit'),None)
            if native is None:raise RuntimeError('Native pursuit interface missing')
            self.tracker.step=native.step.__get__(self.tracker,type(self.tracker))
            audit['roaming']['tracker']='native_checked_pursuit_no_arc_rescue'
            # Base commit only: no decision-point search or alternative routes.
            return base_commit(self,plan,t,'frozen_memory_route')
        def step(self,t,pose,p,map_updated,traversed_xy):
            if self.navigation_failure:return 'frozen_stop'
            if self.plan is None:stop(self,'no_plan');return 'frozen_stop'
            if self.controller_stop_reason:stop(self,'controller_veto:'+str(self.controller_stop_reason));return 'frozen_stop'
            if self.blocked(self.tracker.idx):stop(self,'live_path_safety_veto');return 'frozen_stop'
            # A frozen route is not allowed to make a new plan if tracking fails.
            if np.min(np.linalg.norm(self.plan.path_xy-np.asarray(pose[:2]),axis=1))>2.0:stop(self,'off_frozen_route');return 'frozen_stop'
            return None
        def command(self,pose):
            if self.navigation_failure:return 0.,0.,self.tracker.idx
            v,w,idx=orig_command(self,pose)
            if not np.isfinite([v,w]).all() or v< -1e-8:
                audit['roaming']['negative_commands_blocked']+=int(v< -1e-8);stop(self,'reverse_or_invalid_command');return 0.,0.,idx
            c=ij(pose[:2]);cap=1.0 if f['good'][c] and not f['firm'][c] else 1.6
            return max(0.,min(float(v),cap)),w,idx
        def forbidden_replan(self,*args,**kw):stop(self,'unexpected_replan');return False
        strategies.OMR.reset=reset;strategies.OMR.step=step;strategies.OMR.replan=forbidden_replan;strategies.Strategy.command=command
        # Native measured mobility guard may veto; never let it execute a return,
        # forward recovery search, or reserve lookahead during exploitation.
        def start(self,t,pose):
            if state['s'] is not None:stop(state['s'],'mobility_veto')
            return self.abort(t,'frozen_route_mobility_veto')
        mobility.MobilityRecovery.start=start
        if hasattr(mobility.MobilityRecovery,'escape_reserve_check'):delattr(mobility.MobilityRecovery,'escape_reserve_check')
        original_update=mobility.MobilityRecovery.update
        def update(self,t,pose,p,cmd):
            if state['s'] is not None and state['s'].navigation_failure:return 0.,0.
            v=original_update(self,t,pose,p,cmd)
            if v is not None or self.state!='driving':
                if state['s'] is not None:stop(state['s'],'mobility_veto')
                return 0.,0.
            return None
        mobility.MobilityRecovery.update=update
    def snapshot(t):
        if mode=='explore' and os.environ.get('ROAM_LIVE'):
            frames.append((t,*(o[k].astype(np.float32).copy() for k in ('sem_n','sem_soft','lidar_n'))))
    def finish(log):
        if mode=='explore':
            observe_trace(o,log['diagnostics']);save(os.environ['ROAM_OBSERVATIONS'],o)
            if os.environ.get('ROAM_LIVE'):
                snapshot(float(log['diagnostics'][-1]['post_t']))
                path=Path(os.environ['ROAM_LIVE']);tmp=path.with_name(path.name+'.tmp.npz')
                np.savez_compressed(tmp,t=np.array([v[0] for v in frames]),**{k:np.stack([v[i+1] for v in frames]) for i,k in enumerate(('sem_n','sem_soft','lidar_n'))});tmp.replace(path)
    finish.snapshot=snapshot
    return finish
