"""Executable equal-observation *mechanism baselines*, not author implementations.
No simulator, terrain truth, OMR map, or OMR supervisor is imported here.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt, maximum_filter
from scipy.stats import norm
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric

METHODS=('travsuite_inspired','evora_inspired','wayfast_inspired','salon_inspired','step_inspired')
PROFILES={f'{name}_{variant}':dict(method=name,risk=risk,tail=tail) for name in METHODS for variant,risk,tail in [('balanced',.65,.30),('cautious',1.25,.15)]}
COLLECTOR=dict(method='collector',risk=.3,tail=.3)

def feature_map(grid):
    """Common semantic/geometry features; contact labels intentionally absent."""
    p=np.divide(grid.soft,grid.weight,out=np.full_like(grid.soft,.15),where=grid.weight>0)
    known=grid.weight>0
    weight=gaussian_filter(known.astype(float),1.5)
    pfilled=np.divide(gaussian_filter(p*known,1.5),weight,out=np.full_like(p,.15),where=weight>.025)
    smooth=np.where(known,p,pfilled)
    slope=np.clip(grid.slope/32,0,2)
    rough=np.clip(np.sqrt(np.maximum(0,gaussian_filter(slope*slope,1)-gaussian_filter(slope,1)**2)),0,1)
    support=np.minimum(1,grid.weight/5)
    return np.stack([smooth,slope,rough,support],axis=-1)

def basis(x):
    x=np.asarray(x,float);p,s,r,k=np.moveaxis(x,-1,0)
    return np.stack([np.ones_like(p),p,s,r,k,p*p,s*s,p*s],axis=-1)

def fit_ridge(x,y,reg=3.):
    z=basis(x); y=np.asarray(y,float); a=z.T@z+reg*np.eye(z.shape[1]); a[0,0]-=reg*.99
    return np.linalg.solve(a,z.T@y)

def bin_ids(x):
    x=np.asarray(x);return np.clip((x[...,0]*5).astype(int),0,4)*3+np.clip((x[...,1]*3).astype(int),0,2)

CENTERS=np.linspace(.05,.95,10)

def fit_model(samples):
    """Supervision exclusively from measured motion in the collection bank."""
    x=np.asarray([s['x'] for s in samples],float)
    y=np.asarray([[s['traction'],s['yaw_gain'],s['roughness'],s['speed']] for s in samples],float)
    if len(x)<100 or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Insufficient or invalid measured training samples')
    ids=bin_ids(x);bins=np.clip((y[:,0]*10).astype(int),0,9)
    # Dirichlet-smoothed empirical categorical traction distribution, not a DNN.
    hist=np.zeros((15,10));np.add.at(hist,(ids,bins),1)
    counts=hist.sum(1);global_prior=(hist.sum(0)+1)/(hist.sum()+10)
    dist=(hist+8*global_prior)/(counts[:,None]+8)
    coeff=fit_ridge(x,y)
    pred=np.clip(basis(x)@coeff,0,2)
    rmse=np.sqrt(np.mean((y-pred)**2,axis=0))
    return dict(coeff=coeff.tolist(),dist=dist.tolist(),counts=counts.tolist(),rmse=rmse.tolist(),n=len(x),soft_samples=int((x[:,0]>=.5).sum()),firm_samples=int((x[:,0]<.2).sum()),feature_min=x.min(0).tolist(),feature_max=x.max(0).tolist())

def lower_cvar(prob,alpha):
    p=np.asarray(prob,float);before=np.cumsum(p,axis=-1)-p;mass=np.clip(alpha-before,0,p)
    return np.sum(mass*CENTERS,axis=-1)/alpha

def sample_grid(a,xy,res):
    n=a.shape[0]; ij=np.rint(np.asarray(xy)/res+(n-1)/2).astype(int);ok=(ij[...,0]>=0)&(ij[...,0]<n)&(ij[...,1]>=0)&(ij[...,1]<n)
    ij=np.clip(ij,0,n-1);return a[ij[...,1],ij[...,0]],ok

def wrap(a):return (a+np.pi)%(2*np.pi)-np.pi

class Policy:
    def __init__(self,profile,model,seed,goal,res):
        self.p=profile;self.method=profile['method'];self.goal=np.asarray(goal[:2],float);self.res=res;self.rng=np.random.default_rng(seed)
        self.model=model;self.coeff=np.asarray(model['coeff']).copy() if model else None
        self.dist=np.asarray(model['dist']) if model else None;self.counts=np.asarray(model['counts']) if model else None
        self.map=None;self.path=[];self.last=np.zeros(2);self.warm=None;self.blocked=0;self.stalled=0;self.reverse_left=0;self.recovery_count=0;self.last_pose=None;self.online_updates=0;self.replans=0;self.samples=0;self.recovery_events=[]
        self.geometry_tree=None;self.geometry_mask=None;self.geometry_n=0;self.geometry_updates=0;self.guard_rejections=0;self.detail={};self.risk=profile['risk'];self.tail=profile['tail']
    def update_online(self,x,target):
        # SALON-inspired per-episode normalized LMS on proprioceptive labels.
        if self.method!='salon_inspired':return
        z=basis(np.asarray(x));err=np.asarray(target)-z@self.coeff
        self.coeff+=.12*np.outer(z,np.clip(err,-1,1))/(.1+z@z);self.online_updates+=1
    def maps(self,grid):
        f=feature_map(grid);p,s,rough,support=np.moveaxis(f,-1,0);contact=np.asarray(grid.contact);count=np.asarray(grid.contact_count)
        observed=np.divide(grid.contact_sum,count,out=np.zeros_like(contact),where=count>0)
        if self.model:
            pred=np.clip(basis(f)@self.coeff,0,2);traction=np.clip(pred[...,0],.12,1);yaw=np.clip(pred[...,1],.35,1.2)
            ids=bin_ids(f);uncertainty=1/np.sqrt(1+self.counts[ids])+(.25*(1-support));rough_hat=np.clip(pred[...,2],0,1);speed=np.clip(pred[...,3],.4,2)
        else:
            traction=np.clip(1-.5*p-.15*s,.15,1);yaw=np.ones_like(p);uncertainty=.35*(1-support);rough_hat=rough;speed=np.full_like(p,2.)
        if self.method=='evora_inspired':
            traction=np.clip(lower_cvar(self.dist[ids],self.tail),.12,1)
            risk=(1-traction)+uncertainty
        elif self.method=='wayfast_inspired':
            risk=1-traction # predicted traction dynamics, not a hard semantic obstacle
        elif self.method=='salon_inspired':
            # OOD proxy in common feature space, not visual foundation-model distance.
            lo=np.asarray(self.model['feature_min']);hi=np.asarray(self.model['feature_max'])
            ood=np.linalg.norm(np.maximum(lo-f,0)+np.maximum(f-hi,0),axis=-1)+uncertainty
            risk=np.clip(rough_hat+.65*(1-traction)+ood,0,2)
            speed=np.minimum(2.,np.maximum(.4,speed+.25))*np.clip(1-.35*ood,.45,1)
        elif self.method=='travsuite_inspired':
            # Joint measured mobility/roughness regressors and local inpainting; not IRL.
            risk=np.clip(.8*(1-traction)+.5*rough_hat+.4*uncertainty,0,2)
            speed=np.clip(speed+.25,.5,2)
        elif self.method=='step_inspired':
            # Upper-tail Gaussian slope-risk CVaR on observed/inpainted slope estimate.
            sigma=.10+.30*(1-support)+rough*.35
            tail_s=s+sigma*norm.pdf(norm.ppf(1-self.tail))/self.tail
            risk=np.clip(tail_s+.55*(1-traction),0,3)
        else:risk=.4*p+.35*s;traction=np.clip(1-.15*p-.10*s,.35,1)
        # Same contact feedback and physical obstacle screening for all adapted policies.
        traction=np.minimum(traction,np.where(count>=2,np.clip(1-observed,.12,1),1.))
        risk=np.maximum(risk,maximum_filter(np.where(count>=2,observed,0.),size=3))
        hard=self.refresh_geometry(grid)
        cost=(1+self.risk*risk)/np.maximum(traction,.22)
        if self.method=='collector':cost=1+.12*risk
        cost=np.where(hard,np.inf,cost)
        return dict(traction=traction,yaw=yaw,risk=risk,speed=speed,hard=hard,cost=cost,uncertainty=uncertainty)
    def refresh_geometry(self,grid):
        # Circumscribed chassis radius 0.60 m (URDF box 1.0074 x 0.5709),
        # plus cell half diagonal and 0.10 m for sample spacing/model margin.
        # This is a conservative 2-D approximation, not a 3-D collision guarantee.
        raw=np.asarray(grid.obstacles,bool)|(grid.slope>32.)
        self.geometry_n=grid.n
        if self.geometry_mask is None or not np.array_equal(raw,self.geometry_mask):
            self.geometry_mask=raw.copy();self.geometry_updates+=1
            iy,ix=np.where(raw);half=(grid.n-1)*self.res/2
            self.geometry_tree=cKDTree(np.c_[ix*self.res-half,iy*self.res-half]) if len(ix) else None
            clearance=distance_transform_edt(~raw)*self.res if raw.any() else np.full(raw.shape,1e3)
            self.geometry_hard=clearance<=self.clearance_radius
        return self.geometry_hard
    @property
    def clearance_radius(self):return .60+self.res/np.sqrt(2)+.10
    def clearance(self,xy):
        xy=np.asarray(xy,float);half=(self.geometry_n-1)*self.res/2
        edge=half-np.max(np.abs(xy),axis=-1)
        d=self.geometry_tree.query(xy)[0] if self.geometry_tree is not None else np.full(xy.shape[:-1],1e3)
        return np.minimum(d-self.clearance_radius,edge-.60)
    def segment_clear(self,start,end):
        # Maximum segment length is 0.4 m for the nominal rollout; sample <=0.1 m.
        start,end=np.asarray(start),np.asarray(end)
        n=max(1,int(np.ceil(np.max(np.linalg.norm(end-start,axis=-1))/.1)))
        return np.logical_and.reduce([self.clearance(start+(end-start)*f)>0 for f in np.linspace(0,1,n+1)])
    def immediate_clear(self,pose,controls):
        # Check the first 0.4 s at full commanded speed, not optimistic low traction.
        # Include straight and both nominal/perturbed yaw responses.
        c=np.asarray(controls,float);v,w=c[:,0],c[:,1];ok=np.ones(len(c),bool)
        for gain in (0.,.65,1.,1.25):
            xy=np.repeat(np.asarray(pose[:2])[None,:],len(c),0);yaw=np.full(len(c),pose[2])
            for _ in range(4):
                yaw=wrap(yaw+w*gain*.1);end=xy+np.c_[np.cos(yaw),np.sin(yaw)]*(v*.1)[:,None]
                ok &= self.segment_clear(xy,end);xy=end
        return ok
    def replan(self,pose,grid):
        self.map=self.maps(grid);a=self.map;cost=a['cost'];n=grid.n;half=(n-1)*self.res/2
        # Allow any observed admissible cell inside the common 1.5 m goal region.
        axis=np.arange(n)*self.res-half;xx,yy=np.meshgrid(axis,axis)
        targets=np.argwhere(((xx-self.goal[0])**2+(yy-self.goal[1])**2<=1.25**2)&np.isfinite(cost))
        self.path=[];self.replans+=1
        if not len(targets):self.D=np.full_like(cost,np.inf);return
        mcp=MCP_Geometric(cost,fully_connected=True,sampling=(self.res,self.res));self.D,_=mcp.find_costs([tuple(q) for q in targets])
        ix,iy=grid.indices(pose[:2]);ix=int(np.clip(ix,0,n-1));iy=int(np.clip(iy,0,n-1))
        if np.isfinite(self.D[iy,ix]):
            route=np.asarray(mcp.traceback((iy,ix)))[::-1];self.path=np.c_[route[:,1]*self.res-half,route[:,0]*self.res-half].tolist()
    def rollout(self,pose,controls):
        a=self.map;K,H,_=controls.shape;xy=np.repeat(np.asarray(pose[:2])[None,:],K,0);yaw=np.full(K,pose[2]);score=np.zeros(K);valid=np.ones(K,bool);dt=.2
        for h in range(H):
            v,w=controls[:,h,:].T;tr,_=sample_grid(a['traction'],xy,self.res);yg,_=sample_grid(a['yaw'],xy,self.res)
            speed,_=sample_grid(a['speed'],xy,self.res)
            # Speed maps are used as costs, not hidden actuator limits.
            score+=.8*np.maximum(np.abs(v)-speed,0)**2*dt
            yaw=wrap(yaw+w*yg*dt);end=xy+np.c_[np.cos(yaw),np.sin(yaw)]*(v*tr*dt)[:,None]
            valid &= self.segment_clear(xy,end);xy=end
            risk,_=sample_grid(a['risk'],xy,self.res);score+=dt*(.7*self.risk*risk*np.abs(v)+.04*w*w+.03*v*v+.12*(v<0))
        dist,ok=sample_grid(self.D,xy,self.res);valid &= ok & np.isfinite(dist)
        score+=dist+ .15*np.linalg.norm(xy-self.goal,axis=1)
        direction=self.aim-xy
        direction=np.where((np.linalg.norm(direction,axis=1)<.5)[:,None],self.goal-xy,direction)
        score+=.55*np.abs(wrap(np.arctan2(direction[:,1],direction[:,0])-yaw))
        score+=.12*np.sum((controls[:,0,:]-self.last)**2,axis=1)
        return np.where(valid,score,np.inf)
    def command(self,pose,prop,grid,k):
        old_updates=self.geometry_updates
        self.refresh_geometry(grid)
        if self.map is None or k%10==0 or self.geometry_updates!=old_updates:self.replan(pose,grid)
        self.map['hard']=self.geometry_hard
        if self.last[0]>.4 and abs(self.last[1])<.7 and prop['v']<.20:self.stalled+=1
        else:self.stalled=max(0,self.stalled-2)
        if self.reverse_left>0:
            # Generic, explicitly non-native recovery: observed-map checked short reverse.
            self.reverse_left-=1;v=self.checked_reverse(pose)
            if v==0:self.reverse_left=0
            self.last=np.array([v,0.]);self.detail={'mode':'bounded_reverse','valid':int(v!=0)};return tuple(self.last)
        if (self.stalled>=18 or self.blocked>=18) and self.recovery_count<5:
            self.recovery_count+=1;self.reverse_left=14;self.blocked=self.stalled=0;self.recovery_events.append(dict(tick=k,pose=list(pose),type='bounded_reverse'))
            v=self.checked_reverse(pose);self.last=np.array([v,0.]);self.detail={'mode':'bounded_reverse','valid':int(v!=0)};return tuple(self.last)
        aim=self.goal
        if self.path:
            q=np.asarray(self.path);idx=int(np.argmin(np.linalg.norm(q-pose[:2],axis=1)));ds=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q[idx:],axis=0),axis=1))];aim=q[min(len(q)-1,idx+int(np.searchsorted(ds,2.8)))]
        self.aim=np.asarray(aim);error=float(wrap(np.arctan2(*(aim-np.asarray(pose[:2]))[::-1])-pose[2]));wref=np.clip(1.2*error,-1.3,1.3)
        vref=2.*max(.1,np.cos(error));H=12
        # Dense deterministic arcs + warm-start/noisy sequences. Same rollout budget.
        arcs=np.array([(v,w) for v in (0.,.4,.8,1.2,1.6,2.) for w in (-1.3,-.8,-.4,0.,.4,.8,1.3)]+[(vref,wref)])
        controls=np.repeat(arcs[:,None,:],H,axis=1)
        warm=np.tile([vref,wref],(H,1)) if self.warm is None else np.vstack([self.warm[1:],self.warm[-1:]])
        noise=self.rng.normal(0,[.45,.55],size=(53,H,2));noise=gaussian_filter(noise,sigma=(0,1,0));cand=warm[None,:,:]+noise
        controls=np.concatenate([controls,warm[None],cand]);controls[...,0]=np.clip(controls[...,0],0,2);controls[...,1]=np.clip(controls[...,1],-1.3,1.3)
        # 97 sampled trajectories; MPPI weighted candidate is rechecked before use.
        scores=self.rollout(pose,controls);immediate=self.immediate_clear(pose,controls[:,0,:]);self.guard_rejections+=int((np.isfinite(scores)&~immediate).sum());scores[~immediate]=np.inf;self.samples+=len(scores)
        finite=np.flatnonzero(np.isfinite(scores));self.detail={'mode':'mpc','valid':len(finite),'heading_error':error}
        if not len(finite):self.blocked+=1;self.last=np.zeros(2);self.warm=None;return 0.,0.
        self.blocked=0;best=int(np.argmin(scores));chosen=controls[best]
        if self.method in ('evora_inspired','salon_inspired','travsuite_inspired'):
            w=np.exp(-np.clip((scores[finite]-scores[best])/.5,0,70));proposal=np.average(controls[finite],axis=0,weights=w)
            # Weighted trajectory may collide even when each sampled path is admissible.
            check=self.rollout(pose,proposal[None])[0];self.samples+=1
            if np.isfinite(check) and check<=scores[best]+.5 and self.immediate_clear(pose,proposal[:1])[0]:chosen=proposal
            self.detail['mode']='mppi_like'
        self.warm=chosen.copy();self.last=chosen[0].copy();self.detail['score']=float(scores[best]);return tuple(self.last)
    def checked_reverse(self,pose):
        # Geometry-only reverse guard; no guarantee of traction.
        end=np.asarray(pose[:2])-1.2*np.array([np.cos(pose[2]),np.sin(pose[2])])
        return -.6 if self.segment_clear(np.asarray(pose[:2]),end) else 0.
